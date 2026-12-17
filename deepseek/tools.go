package deepseek

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"strings"
	"time"

	llm "github.com/andywang2011/go-llm"
)

// SearchReq is a web search tool request.
type SearchReq struct {
	// Query is the search term (1 to 10000 characters); site:, -site: and
	// quoted phrases work. Required.
	Query string
	// Count is the number of results, 1 to 50; zero means 10.
	Count int
	// OriginalQuestion is the user's question that triggered the search; it
	// helps ranking.
	OriginalQuestion string
	// Localization is an IP address that biases results to its region.
	Localization string
	// NeedContent returns the page body in SearchResult.Content.
	NeedContent bool
	Header      http.Header
}

// SearchResult is one hit.
type SearchResult struct {
	// RerankScore is 0 to 3; 1.5 and above is high quality.
	RerankScore float64 `json:"rerank_score"`
	Title       string  `json:"title"`
	URL         string  `json:"url"`
	// Snippet is a short display summary; Summary is a longer one for models.
	Snippet string `json:"snippet"`
	Summary string `json:"summary"`
	// Content is the page body, empty unless NeedContent was set.
	Content  string  `json:"content"`
	SiteName *string `json:"site_name"`
	SiteIcon *string `json:"site_icon"`
	// Date is the publish time (RFC 3339), nil when unknown.
	Date *time.Time `json:"date"`
	// Authority is -1 (unknown) to 4; 3 and above is very authoritative.
	Authority int `json:"authority"`
}

// Search runs the web search tool (POST /v1/tools/search).
//
// API reference: https://api-docs.deepseek.com/zh-cn/api/search/
func (p *Provider) Search(ctx context.Context, req SearchReq) ([]SearchResult, error) {
	if q := strings.TrimSpace(req.Query); q == "" || len([]rune(req.Query)) > 10000 {
		return nil, llm.InvalidRequest("deepseek: SearchReq.Query must be 1 to 10000 characters")
	}
	if req.Count < 0 || req.Count > 50 {
		return nil, llm.InvalidRequest("deepseek: SearchReq.Count must be 1 to 50")
	}
	b := map[string]any{"query": req.Query}
	if req.Count > 0 {
		b["count"] = req.Count
	}
	if req.OriginalQuestion != "" {
		b["ori_question"] = req.OriginalQuestion
	}
	if req.Localization != "" {
		b["localization"] = req.Localization
	}
	if req.NeedContent {
		b["need_content"] = true
	}
	var out struct {
		Results []SearchResult `json:"results"`
	}
	if err := p.doJSON(ctx, http.MethodPost, p.cfg.BaseURL, "/v1/tools/search", "", req.Header, b, &out); err != nil {
		return nil, err
	}
	return out.Results, nil
}

// Page is a fetched web page.
type Page struct {
	Title string `json:"title"`
	// Content is the page body as Markdown.
	Content string `json:"content"`
}

// Fetch reads one web page as Markdown (POST /v1/tools/fetch). The URL must
// be http or https with a host, at most 8192 bytes, without user info.
//
// API reference: https://api-docs.deepseek.com/zh-cn/api/fetch/
func (p *Provider) Fetch(ctx context.Context, pageURL string) (*Page, error) {
	if pageURL == "" || len(pageURL) > 8192 || !(strings.HasPrefix(pageURL, "http://") || strings.HasPrefix(pageURL, "https://")) {
		return nil, llm.InvalidRequest("deepseek: Fetch needs an http(s) URL of at most 8192 bytes")
	}
	var out Page
	if err := p.doJSON(ctx, http.MethodPost, p.cfg.BaseURL, "/v1/tools/fetch", "", nil, map[string]any{"url": pageURL}, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// OCRReq is a document recognition request. The file is not stored.
type OCRReq struct {
	// Filename is required and decides how the file is read.
	Filename string
	// Data is the PDF, Word, PowerPoint or image bytes. Required.
	Data []byte
	// Purpose is PurposeTextRecognition (default; Word and PowerPoint files
	// without images are read directly, the rest page by page) or
	// PurposeRichLayout (every page is recognized).
	Purpose  llm.FilePurpose
	MIMEType string
	Header   http.Header
}

// OCRPage is the recognized text of one page.
type OCRPage struct {
	// Index starts at 0.
	Index int `json:"index"`
	// Text is the model's raw output for the page.
	Text string `json:"text"`
	// FinishReason is "stop", or "length" when the page text is incomplete.
	FinishReason string `json:"finish_reason"`
}

// OCRResult is the recognition result.
type OCRResult struct {
	ID        string    `json:"id"`
	Created   int64     `json:"created"`
	Purpose   string    `json:"purpose"`
	PageCount int       `json:"page_count"`
	Pages     []OCRPage `json:"pages"`
	// Usage is informational, not the bill.
	Usage struct {
		InputTokens  int64 `json:"input_tokens"`
		OutputTokens int64 `json:"output_tokens"`
		TotalTokens  int64 `json:"total_tokens"`
	} `json:"usage"`
}

// Text joins the pages in order.
func (r *OCRResult) Text() string {
	var b strings.Builder
	for i, pg := range r.Pages {
		if i > 0 {
			b.WriteString("\n\n")
		}
		b.WriteString(pg.Text)
	}
	return b.String()
}

// OCR recognizes a document or image (POST /v1/tools/ocr).
//
// API reference: https://api-docs.deepseek.com/zh-cn/api/ocr/
func (p *Provider) OCR(ctx context.Context, req OCRReq) (*OCRResult, error) {
	if len(req.Data) == 0 || req.Filename == "" {
		return nil, llm.InvalidRequest("deepseek: OCRReq.Filename and Data are required")
	}
	if len(req.Data) > 100<<20 {
		return nil, llm.InvalidRequest("deepseek: OCR files are limited to 100 MiB")
	}
	purpose := req.Purpose
	if purpose == "" {
		purpose = PurposeTextRecognition
	}
	if purpose != PurposeTextRecognition && purpose != PurposeRichLayout {
		return nil, llm.InvalidRequest("deepseek: OCR purpose must be %q or %q", PurposeTextRecognition, PurposeRichLayout)
	}
	body, ct := multipartBody(func(w *multipart.Writer) error {
		if err := w.WriteField("purpose", string(purpose)); err != nil {
			return err
		}
		return writeFile(w, "file", req.Filename, req.MIMEType, io.Reader(bytes.NewReader(req.Data)))
	})
	raw, _, err := p.doBytes(ctx, http.MethodPost, p.cfg.BaseURL, "/v1/tools/ocr", "", req.Header, body, ct, maxBody)
	if err != nil {
		return nil, err
	}
	// Once recognition has started the status is already 200, so a failure
	// arrives as an error object in the body (after keep-alive newlines).
	var failed struct {
		Error *struct {
			Message string `json:"message"`
			Type    string `json:"type"`
			Code    any    `json:"code"`
		} `json:"error"`
	}
	if json.Unmarshal(raw, &failed) == nil && failed.Error != nil {
		code := ""
		if failed.Error.Code != nil {
			code = fmt.Sprint(failed.Error.Code)
		}
		return nil, &llm.Error{Provider: p.Name(), StatusCode: statusForType(failed.Error.Type), Code: code,
			Type: failed.Error.Type, Message: failed.Error.Message}
	}
	var out OCRResult
	if err := decode(raw, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// statusForType maps the error type of an in-body error to an HTTP status so
// llm.Error classification (retry, sentinel errors) works.
func statusForType(t string) int {
	switch t {
	case "gateway_timeout_error":
		return http.StatusGatewayTimeout
	case "invalid_request_error":
		return http.StatusBadRequest
	case "rate_limit_error":
		return http.StatusTooManyRequests
	case "authentication_error":
		return http.StatusUnauthorized
	}
	return http.StatusInternalServerError
}
