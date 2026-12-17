package llm

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"strconv"
	"strings"
	"time"
)

// This file holds the structured-output helpers: JSON Schema from Go types,
// typed chat calls and the prompt used by vendors that only have JSON mode.

// SchemaFor returns a JSON Schema for T, built from its Go type, in the form
// strict structured output accepts: every object lists all its properties as
// required and sets additionalProperties to false.
//
// Field rules:
//   - the name comes from the json tag; json:"-" and unexported fields are skipped;
//     embedded structs are flattened as encoding/json does;
//   - a pointer field is nullable (the model may answer null);
//   - tag desc:"..." sets the description (the model reads it: say what you want);
//   - tag enum:"a,b,c" restricts the values; on a slice it restricts the items.
//     Values are strings, or numbers for numeric fields.
//
// Types: string, bool, integers ("integer"), floats ("number"), slices and
// arrays ("array"), structs ("object"), map[string]V (an object with
// additionalProperties V; strict mode on OpenAI rejects maps), time.Time
// (string, date-time) and any (no constraint). Recursive types and other
// kinds (channels, functions, complex numbers) are an error.
func SchemaFor[T any]() (map[string]any, error) {
	return schemaOf(reflect.TypeFor[T](), map[reflect.Type]bool{})
}

// MustSchemaFor is SchemaFor that panics on an unsupported type. Use it in
// package-level variables, where the type is fixed at compile time.
func MustSchemaFor[T any]() map[string]any {
	s, err := SchemaFor[T]()
	if err != nil {
		panic(err)
	}
	return s
}

// JSONSchemaFor is JSONSchema(name, MustSchemaFor[T]()).
func JSONSchemaFor[T any](name string) *ResponseFormat {
	return JSONSchema(name, MustSchemaFor[T]())
}

// ChatJSON calls c.Chat and decodes the answer into a new T. When
// req.ResponseFormat is nil it asks for JSON matching SchemaFor[T] under the
// name "response"; set ResponseFormat yourself to change the schema (for
// example with SchemaSetEnum) or to use JSONObject. A decode error is
// returned together with the response, so the raw text can be logged.
func ChatJSON[T any](ctx context.Context, c Client, req ChatReq) (*T, *ChatResp, error) {
	if req.ResponseFormat == nil {
		s, err := SchemaFor[T]()
		if err != nil {
			return nil, nil, err
		}
		req.ResponseFormat = JSONSchema("response", s)
	}
	resp, err := c.Chat(ctx, req)
	if err != nil {
		return nil, nil, err
	}
	if resp.FinishReason == FinishLength {
		return nil, resp, fmt.Errorf("llm: JSON answer cut off at MaxTokens: %w", ErrContextTooLong)
	}
	var out T
	if err := resp.DecodeJSON(&out); err != nil {
		return nil, resp, err
	}
	return &out, resp, nil
}

// SchemaSetEnum restricts the values of the property at path, a dot-separated
// list of property names ("tags", "items.category"). Arrays on the way and
// at the end are entered through their items, so "tags" on a []string field
// restricts each tag. Use it for values known only at run time, such as tag
// lists loaded from a database. The schema is changed in place.
func SchemaSetEnum(schema map[string]any, path string, values []string) error {
	node := schema
	for _, name := range strings.Split(path, ".") {
		node = itemsOf(node)
		props, _ := node["properties"].(map[string]any)
		next, ok := props[name].(map[string]any)
		if !ok {
			return fmt.Errorf("llm: schema has no property %q in path %q", name, path)
		}
		node = next
	}
	node = itemsOf(node)
	vals := make([]any, len(values))
	for i, v := range values {
		vals[i] = v
	}
	node["enum"] = vals
	return nil
}

func itemsOf(node map[string]any) map[string]any {
	for {
		items, ok := node["items"].(map[string]any)
		if !ok {
			return node
		}
		node = items
	}
}

// SchemaInstruction returns the system-prompt text that asks for JSON
// matching rf's schema. Providers send it when the vendor offers JSON mode
// but not JSON Schema; it is exported for custom providers.
func SchemaInstruction(rf *ResponseFormat) (string, error) {
	if rf == nil || rf.Type != "json_schema" {
		return "Reply with a single JSON object and nothing else.", nil
	}
	m, err := SchemaMap(rf.Schema)
	if err != nil {
		return "", err
	}
	b, err := json.Marshal(m)
	if err != nil {
		return "", fmt.Errorf("llm: encode schema: %w", err)
	}
	return "Reply with a single JSON object and nothing else. It must match this JSON Schema " +
		"(all listed properties present, no other properties):\n" + string(b), nil
}

var timeType = reflect.TypeFor[time.Time]()

func schemaOf(t reflect.Type, seen map[reflect.Type]bool) (map[string]any, error) {
	if t == timeType {
		return map[string]any{"type": "string", "format": "date-time"}, nil
	}
	switch t.Kind() {
	case reflect.String:
		return map[string]any{"type": "string"}, nil
	case reflect.Bool:
		return map[string]any{"type": "boolean"}, nil
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64,
		reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
		return map[string]any{"type": "integer"}, nil
	case reflect.Float32, reflect.Float64:
		return map[string]any{"type": "number"}, nil
	case reflect.Interface:
		return map[string]any{}, nil
	case reflect.Pointer:
		inner, err := schemaOf(t.Elem(), seen)
		if err != nil {
			return nil, err
		}
		return nullable(inner), nil
	case reflect.Slice, reflect.Array:
		if t.Elem().Kind() == reflect.Uint8 {
			return map[string]any{"type": "string", "contentEncoding": "base64"}, nil
		}
		items, err := schemaOf(t.Elem(), seen)
		if err != nil {
			return nil, err
		}
		return map[string]any{"type": "array", "items": items}, nil
	case reflect.Map:
		if t.Key().Kind() != reflect.String {
			return nil, fmt.Errorf("llm: schema: map key %s is not a string", t.Key())
		}
		v, err := schemaOf(t.Elem(), seen)
		if err != nil {
			return nil, err
		}
		return map[string]any{"type": "object", "additionalProperties": v}, nil
	case reflect.Struct:
		if seen[t] {
			return nil, fmt.Errorf("llm: schema: recursive type %s", t)
		}
		seen[t] = true
		defer delete(seen, t)
		props := map[string]any{}
		required := []string{}
		if err := structFields(t, seen, props, &required); err != nil {
			return nil, err
		}
		return map[string]any{"type": "object", "properties": props, "required": required, "additionalProperties": false}, nil
	}
	return nil, fmt.Errorf("llm: schema: unsupported type %s", t)
}

func structFields(t reflect.Type, seen map[reflect.Type]bool, props map[string]any, required *[]string) error {
	for i := range t.NumField() {
		f := t.Field(i)
		tag := f.Tag.Get("json")
		name, _, _ := strings.Cut(tag, ",")
		if name == "-" {
			continue
		}
		if f.Anonymous && name == "" {
			et := f.Type
			if et.Kind() == reflect.Pointer {
				et = et.Elem()
			}
			if et.Kind() == reflect.Struct && et != timeType {
				if err := structFields(et, seen, props, required); err != nil {
					return err
				}
				continue
			}
		}
		if !f.IsExported() {
			continue
		}
		if name == "" {
			name = f.Name
		}
		s, err := schemaOf(f.Type, seen)
		if err != nil {
			return fmt.Errorf("%w (field %s.%s)", err, t.Name(), f.Name)
		}
		if d := f.Tag.Get("desc"); d != "" {
			s["description"] = d
		}
		if e := f.Tag.Get("enum"); e != "" {
			if err := applyEnum(s, f.Type, strings.Split(e, ",")); err != nil {
				return fmt.Errorf("%w (field %s.%s)", err, t.Name(), f.Name)
			}
		}
		if _, dup := props[name]; !dup {
			*required = append(*required, name)
		}
		props[name] = s
	}
	return nil
}

func nullable(s map[string]any) map[string]any {
	if typ, ok := s["type"].(string); ok {
		out := make(map[string]any, len(s))
		for k, v := range s {
			out[k] = v
		}
		out["type"] = []any{typ, "null"}
		return out
	}
	return map[string]any{"anyOf": []any{s, map[string]any{"type": "null"}}}
}

func applyEnum(s map[string]any, t reflect.Type, values []string) error {
	optional := t.Kind() == reflect.Pointer
	for t.Kind() == reflect.Pointer || t.Kind() == reflect.Slice || t.Kind() == reflect.Array {
		t = t.Elem()
	}
	target := itemsOf(s)
	if alts, ok := target["anyOf"].([]any); ok && len(alts) > 0 {
		target, _ = alts[0].(map[string]any)
	}
	vals := make([]any, 0, len(values))
	for _, v := range values {
		v = strings.TrimSpace(v)
		switch t.Kind() {
		case reflect.String:
			vals = append(vals, v)
		case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64,
			reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
			n, err := strconv.ParseInt(v, 10, 64)
			if err != nil {
				return fmt.Errorf("llm: schema: enum value %q is not an integer", v)
			}
			vals = append(vals, n)
		case reflect.Float32, reflect.Float64:
			n, err := strconv.ParseFloat(v, 64)
			if err != nil {
				return fmt.Errorf("llm: schema: enum value %q is not a number", v)
			}
			vals = append(vals, n)
		default:
			return errors.New("llm: schema: enum needs a string or number field")
		}
	}
	if optional {
		vals = append(vals, nil) // a nullable field may still be null
	}
	if target != nil {
		target["enum"] = vals
	}
	return nil
}
