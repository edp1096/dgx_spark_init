package server

import (
	_ "embed"
	"encoding/json"
	"fmt"
	"sync"

	"sparktalk/internal/db"
)

//go:embed series_healing.json
var seriesHealing []byte

type healingEntry struct {
	Speaker, Title, Scene, Text, Source, URL, SHA256 string
}

func (h healingEntry) topic() db.Topic {
	return db.Topic{Category: "명사 어록", Title: h.Speaker + " · " + h.Title, Brief: h.Text + "\n영상 구상 · " + h.Scene, Source: h.Speaker + " · " + h.Source + "\n" + h.URL + "\n원문 발췌 · " + h.Text}
}

var healingCatalog = sync.OnceValues(func() ([]healingEntry, error) {
	var entries []healingEntry
	err := json.Unmarshal(seriesHealing, &entries)
	return entries, err
})

// Only a complete match against the embedded catalog can bypass web research.
// User-entered topics and external API requests cannot inject confirmed quotes.
func healingQuote(t db.Topic) []shortsQuote {
	if t.Category != "명사 어록" {
		return nil
	}
	entries, _ := healingCatalog()
	for _, h := range entries {
		expected := h.topic()
		if expected.Title == t.Title && expected.Brief == t.Brief && expected.Source == t.Source {
			return []shortsQuote{{Speaker: h.Speaker, Text: h.Text, Title: h.Source, URL: h.URL, SHA256: h.SHA256}}
		}
	}
	return nil
}

func healingBrief(_ db.Topic, q shortsQuote) string {
	return fmt.Sprintf("인물은 %s. 확인된 어록을 한 번 그대로 소개하고 말의 의미를 차분히 풀어 주세요. 인물의 얼굴이나 목소리 재현, 일화나 대사 창작은 금지합니다.", q.Speaker)
}
