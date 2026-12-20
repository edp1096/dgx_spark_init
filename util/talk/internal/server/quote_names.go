package server

import (
	"strings"
	"unicode"
)

func containsQuoteName(text, name string) bool {
	name = quoteSpace(name)
	if name == "" {
		return false
	}
	if hasQuoteHangul(name) {
		return strings.Contains(compactQuote(text), compactQuote(name))
	}
	word := func(r rune) bool { return unicode.IsLetter(r) || unicode.IsNumber(r) || unicode.IsMark(r) }
	a, b := []rune(strings.ToLower(quoteSpace(text))), []rune(strings.ToLower(name))
	for i := 0; i+len(b) <= len(a); i++ {
		if i > 0 && word(a[i-1]) || i+len(b) < len(a) && word(a[i+len(b)]) {
			continue
		}
		if string(a[i:i+len(b)]) == string(b) {
			return true
		}
	}
	return false
}
