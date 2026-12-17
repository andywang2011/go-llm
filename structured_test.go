package llm_test

import (
	"context"
	"encoding/json"
	"errors"
	"reflect"
	"strings"
	"testing"
	"time"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/llmtest"
)

type base struct {
	ID string `json:"id"`
}

type lineItem struct {
	Name  string  `json:"name"`
	Price float64 `json:"price" desc:"unit price"`
	Qty   int     `json:"qty"`
}

type invoice struct {
	base
	Vendor   string            `json:"vendor" desc:"legal name"`
	Currency string            `json:"currency" enum:"USD,EUR,CNY"`
	Status   *string           `json:"status" enum:"paid,unpaid"`
	Tags     []string          `json:"tags" enum:"travel,office"`
	Items    []lineItem        `json:"items"`
	Due      time.Time         `json:"due"`
	Note     *string           `json:"note"`
	Meta     map[string]string `json:"meta"`
	Skip     string            `json:"-"`
	hidden   string
	Level    int `json:"level" enum:"1,2,3"`
}

func TestSchemaFor(t *testing.T) {
	s, err := llm.SchemaFor[invoice]()
	if err != nil {
		t.Fatal(err)
	}
	props := s["properties"].(map[string]any)
	if s["additionalProperties"] != false || len(s["required"].([]string)) != len(props) || len(props) != 10 {
		t.Fatalf("schema %v", s)
	}
	for _, name := range []string{"id", "vendor", "items", "due", "meta"} {
		if props[name] == nil {
			t.Fatalf("missing %s", name)
		}
	}
	if props["Skip"] != nil || props["hidden"] != nil {
		t.Fatal("skipped fields present")
	}
	check := func(path string, got, want any) {
		t.Helper()
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("%s = %#v, want %#v", path, got, want)
		}
	}
	check("vendor.description", props["vendor"].(map[string]any)["description"], "legal name")
	check("currency.enum", props["currency"].(map[string]any)["enum"], []any{"USD", "EUR", "CNY"})
	check("status.type", props["status"].(map[string]any)["type"], []any{"string", "null"})
	check("status.enum", props["status"].(map[string]any)["enum"], []any{"paid", "unpaid", nil})
	check("tags.items.enum", props["tags"].(map[string]any)["items"].(map[string]any)["enum"], []any{"travel", "office"})
	check("level.enum", props["level"].(map[string]any)["enum"], []any{int64(1), int64(2), int64(3)})
	check("due.format", props["due"].(map[string]any)["format"], "date-time")
	item := props["items"].(map[string]any)["items"].(map[string]any)
	check("items.items.type", item["type"], "object")
	check("items.price.type", item["properties"].(map[string]any)["price"].(map[string]any)["type"], "number")

	if _, err := json.Marshal(s); err != nil {
		t.Fatal(err)
	}
	type node struct{ Next *node }
	if _, err := llm.SchemaFor[node](); err == nil {
		t.Fatal("recursive type must fail")
	}
	if _, err := llm.SchemaFor[struct{ C chan int }](); err == nil {
		t.Fatal("chan must fail")
	}
	defer func() {
		if recover() == nil {
			t.Fatal("MustSchemaFor must panic")
		}
	}()
	llm.MustSchemaFor[struct{ F func() }]()
}

func TestSchemaSetEnum(t *testing.T) {
	s := llm.MustSchemaFor[invoice]()
	if err := llm.SchemaSetEnum(s, "tags", []string{"a", "b"}); err != nil {
		t.Fatal(err)
	}
	if err := llm.SchemaSetEnum(s, "items.name", []string{"pen"}); err != nil {
		t.Fatal(err)
	}
	props := s["properties"].(map[string]any)
	if !reflect.DeepEqual(props["tags"].(map[string]any)["items"].(map[string]any)["enum"], []any{"a", "b"}) {
		t.Fatalf("tags %v", props["tags"])
	}
	name := props["items"].(map[string]any)["items"].(map[string]any)["properties"].(map[string]any)["name"].(map[string]any)
	if !reflect.DeepEqual(name["enum"], []any{"pen"}) {
		t.Fatalf("name %v", name)
	}
	if err := llm.SchemaSetEnum(s, "nope", nil); err == nil {
		t.Fatal("unknown path must fail")
	}
}

func TestChatJSON(t *testing.T) {
	type answer struct {
		City  string `json:"city"`
		Score int    `json:"score"`
	}
	fake := llmtest.New("fake").ReplyText("```json\n{\"city\":\"Paris\",\"score\":9}\n```").ReplyText("not json")
	c, _ := llm.New(llm.Config{Providers: []llm.Provider{fake}})
	got, resp, err := llm.ChatJSON[answer](context.Background(), c, llm.ChatReq{Model: "m", Messages: []llm.Message{llm.User("q")}})
	if err != nil || got.City != "Paris" || got.Score != 9 || resp == nil {
		t.Fatalf("%v %+v", err, got)
	}
	rf := fake.ChatRequests()[0].ResponseFormat
	if rf == nil || rf.Type != "json_schema" || rf.Name != "response" || !rf.Strict {
		t.Fatalf("format %+v", rf)
	}
	_, resp, err = llm.ChatJSON[answer](context.Background(), c, llm.ChatReq{Model: "m", Messages: []llm.Message{llm.User("q")}})
	if err == nil || resp == nil || resp.Text() != "not json" {
		t.Fatalf("decode error must return the response: %v", err)
	}

	cut := llmtest.New("fake").Reply(&llm.ChatResp{Message: llm.Assistant(`{"city":"Par`), FinishReason: llm.FinishLength})
	c2, _ := llm.New(llm.Config{Providers: []llm.Provider{cut}})
	if _, _, err := llm.ChatJSON[answer](context.Background(), c2, llm.ChatReq{Model: "m", Messages: []llm.Message{llm.User("q")}}); !errors.Is(err, llm.ErrContextTooLong) {
		t.Fatalf("truncated: %v", err)
	}
}

func TestSchemaInstruction(t *testing.T) {
	s, err := llm.SchemaInstruction(llm.JSONSchemaFor[lineItem]("item"))
	if err != nil || !strings.Contains(s, `"price"`) || !strings.Contains(s, "JSON Schema") {
		t.Fatalf("%v %s", err, s)
	}
	s, _ = llm.SchemaInstruction(llm.JSONObject())
	if !strings.Contains(s, "JSON object") {
		t.Fatal(s)
	}
}
