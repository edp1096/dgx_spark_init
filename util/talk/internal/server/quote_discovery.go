package server

import (
	"bytes"
	"context"
	"strings"
	"time"

	"golang.org/x/net/html"
	"sparktalk/internal/webtools"
)

// Discovery pages provide links only. No prose from these pages is evidence.
func quoteReferences(ctx context.Context, w quoteWeb, hits []webtools.SearchResult, person string) []webtools.SearchResult {
	for _, hit := range hits {
		if quoteHost(hit.URL) != "en.wikiquote.org" || !strings.HasPrefix(hit.URL, "https://") || !containsQuoteName(hit.Title, person) {
			continue
		}
		timeout, cancel := context.WithTimeout(ctx, 6*time.Second)
		raw, mime, final, err := w.Resource(timeout, hit.URL, 2<<20)
		cancel()
		if err != nil || !strings.HasPrefix(mime, "text/html") || quoteHost(final) != "en.wikiquote.org" || !strings.HasPrefix(final, "https://") {
			continue
		}
		return quoteReferenceLinks(raw, person)
	}
	return nil
}

func quoteReferenceLinks(raw []byte, person string) []webtools.SearchResult {
	z := html.NewTokenizer(bytes.NewReader(raw))
	var links []webtools.SearchResult
	matched := false
	for {
		switch z.Next() {
		case html.ErrorToken:
			if matched {
				return links
			}
			return nil
		case html.StartTagToken:
			tok := z.Token()
			if tok.Data == "title" && z.Next() == html.TextToken {
				matched = containsQuoteName(string(z.Text()), person)
			}
			if tok.Data != "a" {
				continue
			}
			for _, a := range tok.Attr {
				if a.Key != "href" || !strings.HasPrefix(a.Val, "https://") || !trustedQuoteHost(quoteHost(a.Val)) || len(a.Val) > 1400 {
					continue
				}
				links = append(links, webtools.SearchResult{URL: a.Val})
				if len(links) >= 30 && matched {
					return links
				}
			}
		}
	}
}
