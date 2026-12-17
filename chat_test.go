package llm_test

import (
	"encoding/json"
	"errors"
	"net/http"
	"testing"
	"time"

	llm "github.com/andywang2011/go-llm"
)

func TestDecodeJSONStripsFence(t *testing.T) {
	r := &llm.ChatResp{Message: llm.Assistant("```json\n{\"a\": 1}\n```")}
	var v struct{ A int }
	if err := r.DecodeJSON(&v); err != nil || v.A != 1 {
		t.Fatalf("%v %+v", err, v)
	}
	if err := (&llm.ChatResp{}).DecodeJSON(&v); err == nil {
		t.Fatal("empty text must fail")
	}
}

func TestSchemaMap(t *testing.T) {
	type schema struct {
		Type string `json:"type"`
	}
	for _, in := range []any{
		map[string]any{"type": "object"},
		schema{Type: "object"},
		json.RawMessage(`{"type":"object"}`),
		`{"type":"object"}`,
	} {
		m, err := llm.SchemaMap(in)
		if err != nil || m["type"] != "object" {
			t.Errorf("SchemaMap(%T) = %v, %v", in, m, err)
		}
	}
	if m, err := llm.SchemaMap(nil); m != nil || err != nil {
		t.Fatal("nil schema")
	}
	if _, err := llm.SchemaMap("[1]"); err == nil {
		t.Fatal("array schema must fail")
	}
}

func TestErrorClassification(t *testing.T) {
	cases := []struct {
		err    *llm.Error
		target error
	}{
		{&llm.Error{StatusCode: 401}, llm.ErrAuth},
		{&llm.Error{StatusCode: 404}, llm.ErrNotFound},
		{&llm.Error{StatusCode: 429}, llm.ErrRateLimited},
		{&llm.Error{Code: "RESOURCE_EXHAUSTED"}, llm.ErrRateLimited},
		{&llm.Error{StatusCode: 400, Code: "data_inspection_failed"}, llm.ErrContentFiltered},
		{&llm.Error{StatusCode: 500}, llm.ErrServer},
	}
	for _, tc := range cases {
		if !errors.Is(tc.err, tc.target) {
			t.Errorf("%v should match %v", tc.err, tc.target)
		}
	}
	if (&llm.Error{StatusCode: 400}).Retryable() || !(&llm.Error{StatusCode: 503}).Retryable() {
		t.Fatal("Retryable is wrong")
	}
	e := &llm.Error{Provider: "openai", StatusCode: 429, Code: "rate_limit", Message: "slow down", RequestID: "r1"}
	if e.Error() != "llm openai 429 rate_limit: slow down (request r1)" {
		t.Fatalf("Error() = %q", e.Error())
	}
}

func TestRetryAfterHeader(t *testing.T) {
	h := http.Header{}
	h.Set("Retry-After", "3")
	if d := llm.RetryAfterHeader(h); d != 3*time.Second {
		t.Fatalf("got %v", d)
	}
	h.Set("Retry-After-Ms", "150")
	if d := llm.RetryAfterHeader(h); d != 150*time.Millisecond {
		t.Fatalf("got %v", d)
	}
	if llm.RetryAfterHeader(nil) != 0 {
		t.Fatal("nil header")
	}
}

func TestHeaders(t *testing.T) {
	static := http.Header{"X-A": {"1"}}
	per := http.Header{"X-C": {"3"}}
	h := llm.MergeHeaders(static, llm.HigressHeaders("gemini"), "gemini-2.5-pro", per)
	if h.Get("X-A") != "1" || h.Get("X-C") != "3" ||
		h.Get("X-Higress-Llm-Model") != "gemini-2.5-pro" || h.Get("X-Higress-Llm-Provider") != "gemini" {
		t.Fatalf("headers %v", h)
	}
	h.Set("X-A", "changed")
	if static.Get("X-A") != "1" {
		t.Fatal("MergeHeaders must copy")
	}
}

func TestChunkAndCosine(t *testing.T) {
	parts := llm.Chunk([]int{1, 2, 3, 4, 5}, 2)
	if len(parts) != 3 || len(parts[2]) != 1 {
		t.Fatalf("chunks %v", parts)
	}
	parts[0] = append(parts[0], 99) // must not overwrite the next chunk
	if parts[1][0] != 3 {
		t.Fatal("chunks share capacity")
	}
	if llm.Chunk[int](nil, 2) != nil {
		t.Fatal("nil input")
	}
	if s := llm.CosineSimilarity([]float32{1, 0}, []float32{1, 0}); s < 0.999 {
		t.Fatalf("cos %v", s)
	}
	if llm.CosineSimilarity([]float32{1}, []float32{1, 2}) != 0 {
		t.Fatal("length mismatch")
	}
}
