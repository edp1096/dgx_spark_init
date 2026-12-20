package server

import (
	"context"
	"encoding/json"
	"errors"
	"reflect"
	"testing"
)

type quoteLinksWeb struct {
	responses []string
	queries   []string
}

func (w *quoteLinksWeb) Execute(ctx context.Context, name, arguments string) (string, error) {
	w.queries = append(w.queries, arguments)
	i := len(w.queries) - 1
	if i < len(w.responses) {
		return w.responses[i], nil
	}
	return `{"results":[]}`, nil
}

func (w *quoteLinksWeb) Resource(context.Context, string, int) ([]byte, string, string, error) {
	return nil, "", "", errors.New("quoteLinks must not fetch pages")
}

func quoteLinksSearchResults(urls ...string) string {
	results := make([]map[string]string, 0, len(urls))
	for _, u := range urls {
		results = append(results, map[string]string{"url": u, "title": "source", "snippet": "summary"})
	}
	b, _ := json.Marshal(map[string]any{"results": results})
	return string(b)
}

func TestQuoteLinksKeepsMultipleResultsOnOneTrustedDomainAndDeduplicatesURLs(t *testing.T) {
	const (
		first  = "https://www.yna.co.kr/news/one"
		second = "https://yna.co.kr/news/two"
		third  = "https://www.yna.co.kr/news/three"
	)
	w := &quoteLinksWeb{responses: []string{quoteLinksSearchResults(
		first, second, first, third, second, first, "https://yna.co.kr/news/four",
		"http://www.yna.co.kr/news/http",
	)}}
	got := quoteLinks(context.Background(), w, quoteTopic{Topic: "인생"})
	want := []string{first, second, third}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("quoteLinks() = %#v, want %#v", got, want)
	}
	if len(w.queries) != 1 {
		t.Fatalf("search calls = %d, want 1", len(w.queries))
	}
}

func TestQuoteLinksRejectsHTTPAndLookalikeHosts(t *testing.T) {
	const (
		first  = "https://www.yna.co.kr/news/a"
		second = "https://www.kbs.co.kr/news/b"
	)
	w := &quoteLinksWeb{responses: []string{quoteLinksSearchResults(
		first,
		first,
		"http://www.yna.co.kr/news/http",
		"ftp://www.yna.co.kr/news/ftp",
		"https://www.yna.co.kr.attacker.example/news/a",
		"https://notyna.co.kr/news/a",
		"https://yna-co.kr/news/a",
		"https://www.yna.co.kr@attacker.example/news/a",
		"https://user@yna.co.kr/news/a",
		"https://attacker.example/yna.co.kr/news/a",
		"https://evilgo.kr/news/a",
		"https://go.kr.attacker.example/news/a",
		"https://notcatholic.or.kr/news/a",
		"https://catholic.or.kr.attacker.example/news/a",
		second,
		"http://www.kbs.co.kr/news/http",
		second,
	)}}
	got := quoteLinks(context.Background(), w, quoteTopic{Person: "한가람"})
	want := []string{first, second}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("quoteLinks() = %#v, want %#v", got, want)
	}
	if len(w.queries) != 1 {
		t.Fatalf("search calls = %d, want 1", len(w.queries))
	}
}

func TestQuoteInternationalSource(t *testing.T) {
	topic := quoteTopic{Person: "넬슨 만델라", International: "Nelson Mandela"}
	doc := quoteDocument{Host: "un.org", Title: "Nelson Mandela address", Text: "Nelson Mandela: A short sentence for this test.", URL: "https://un.org/test"}
	pick := quoteSelection{Page: 1, Speaker: topic.Person, Text: "A short sentence for this test."}
	if _, ok := acceptedQuote(topic, pick, []quoteDocument{doc}); !ok {
		t.Fatal("original passage rejected")
	}
	pick.Text = "검증되지 않은 한국어 번역입니다."
	if _, ok := acceptedQuote(topic, pick, []quoteDocument{doc}); ok {
		t.Fatal("translation accepted as original")
	}
	if trustedQuoteHost("royal.uk.fake.com") || !trustedQuoteHost("royal.uk") {
		t.Fatal("host mismatch")
	}
}

func TestQuoteReferenceDiscovery(t *testing.T) {
	page := []byte(`<title>Example II - Wikiquote</title><a href="https://royal.uk/speech">source</a><a href="https://royal.uk.fake.org/story">fake</a><a href="http://bbc.com/news">plain</a>`)
	if found := quoteReferenceLinks(page, "Example II"); len(found) != 1 || found[0].URL != "https://royal.uk/speech" {
		t.Fatal(found)
	}
	if len(quoteReferenceLinks(page, "Example III")) != 0 || containsQuoteName("Example III", "Example II") || containsQuoteName("Example", "") {
		t.Fatal("wrong speaker")
	}
}
