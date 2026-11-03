package server

import (
	"sparktalk/internal/workflows"
	"strings"
	"testing"
)

func TestDocumentWorkBudgetCoversLargePlannedScope(t *testing.T) {
	base := func() *workflows.DocumentTask {
		return &workflows.DocumentTask{MaxCalls: 2048, MaxOutputTokens: 2_000_000, MaxSeconds: 12 * 60 * 60}
	}
	small := base()
	sizeDocumentWorkBudget(small, []workflows.DocumentUnit{{Inputs: []workflows.DocumentInput{{Text: "A small document."}}}})
	if small.MaxCalls != 2048 || small.MaxOutputTokens != 2_000_000 || small.MaxSeconds != 43200 {
		t.Fatal("small task budget changed")
	}
	units := make([]workflows.DocumentUnit, 1500)
	for i := range units {
		units[i].Inputs = []workflows.DocumentInput{{Text: strings.Repeat("가", 2600)}}
	}
	large := base()
	sizeDocumentWorkBudget(large, units)
	if large.MaxCalls < 16*len(units) || large.MaxOutputTokens < 3_900_000*8 || large.MaxSeconds < 180*len(units) {
		t.Fatalf("large document budget too small: %+v", large)
	}
}
