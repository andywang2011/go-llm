// Nested extraction: an invoice with line items, nullable fields, enums and
// numbers, from a PDF or an image, followed by checks the schema cannot
// express (totals add up). Also shows classification into a fixed set and a
// list of records from free text.
//
//	GEMINI_API_KEY=... go run ./26-extract-nested-json invoice.pdf
package main

import (
	"context"
	"fmt"
	"log"
	"math"
	"os"
	"path/filepath"
	"strings"

	llm "github.com/andywang2011/go-llm"
	"github.com/andywang2011/go-llm/gemini"
)

type Invoice struct {
	Number   string     `json:"number"`
	Date     string     `json:"date" desc:"YYYY-MM-DD"`
	Seller   Party      `json:"seller"`
	Buyer    Party      `json:"buyer"`
	Currency string     `json:"currency" desc:"ISO 4217 code such as USD"`
	Items    []LineItem `json:"items"`
	Tax      *float64   `json:"tax" desc:"total tax; null when not shown"`
	Total    float64    `json:"total"`
	Status   string     `json:"status" enum:"paid,unpaid,unknown"`
}

type Party struct {
	Name    string  `json:"name"`
	TaxID   *string `json:"tax_id" desc:"VAT or tax number; null when absent"`
	Address *string `json:"address"`
}

type LineItem struct {
	Description string  `json:"description"`
	Quantity    float64 `json:"quantity"`
	UnitPrice   float64 `json:"unit_price"`
	Amount      float64 `json:"amount"`
}

// Ticket and Contact show classification and record lists.
type Ticket struct {
	Category string `json:"category" enum:"billing,shipping,technical,account,other"`
	Priority string `json:"priority" enum:"low,normal,urgent"`
	Reason   string `json:"reason" desc:"one sentence"`
}

type Contacts struct {
	People []struct {
		Name  string  `json:"name"`
		Email *string `json:"email"`
		Role  *string `json:"role"`
	} `json:"people"`
}

func main() {
	if len(os.Args) < 2 {
		log.Fatal("usage: 26-extract-nested-json <invoice.pdf|png|jpg>")
	}
	data, err := os.ReadFile(os.Args[1])
	must(err)
	p, err := gemini.New(gemini.Config{APIKey: os.Getenv("GEMINI_API_KEY")})
	must(err)
	c, err := llm.New(llm.Config{Providers: []llm.Provider{p}})
	must(err)
	ctx := context.Background()
	const model = "gemini-2.5-flash"

	var doc llm.Part
	if strings.HasSuffix(strings.ToLower(os.Args[1]), ".pdf") {
		doc = llm.PDF(data, filepath.Base(os.Args[1]))
	} else {
		doc = llm.ImageData(data, "image/"+strings.TrimPrefix(filepath.Ext(os.Args[1]), "."))
	}

	inv, _, err := llm.ChatJSON[Invoice](ctx, c, llm.ChatReq{Model: model, Messages: []llm.Message{
		llm.System("Extract the invoice. Use numbers without currency symbols."),
		llm.UserParts(doc),
	}})
	must(err)
	fmt.Printf("invoice %s from %s: %d items, total %.2f %s\n", inv.Number, inv.Seller.Name, len(inv.Items), inv.Total, inv.Currency)
	sum := 0.0
	for _, it := range inv.Items {
		sum += it.Amount
	}
	if inv.Tax != nil {
		sum += *inv.Tax
	}
	if math.Abs(sum-inv.Total) > 0.01 {
		fmt.Printf("warning: items + tax = %.2f, total says %.2f: send to review\n", sum, inv.Total)
	}

	t, _, err := llm.ChatJSON[Ticket](ctx, c, llm.ChatReq{Model: model, Messages: []llm.Message{
		llm.System("Classify the support message."),
		llm.User("I was charged twice for my subscription this month, please fix it today!"),
	}})
	must(err)
	fmt.Printf("ticket: %+v\n", *t)

	people, _, err := llm.ChatJSON[Contacts](ctx, c, llm.ChatReq{Model: model, Messages: []llm.Message{
		llm.System("List every person mentioned."),
		llm.User("Loop in Dana Kim (dana@example.com, procurement) and our CTO Raj; Lee from legal may join."),
	}})
	must(err)
	for _, p := range people.People {
		fmt.Printf("person: %s email=%v role=%v\n", p.Name, val(p.Email), val(p.Role))
	}
}

func val(s *string) string {
	if s == nil {
		return "-"
	}
	return *s
}

func must(err error) {
	if err != nil {
		log.Fatal(err)
	}
}
