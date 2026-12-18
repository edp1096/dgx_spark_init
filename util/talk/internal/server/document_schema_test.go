package server

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync/atomic"
	"testing"

	"sparktalk/internal/llm"
	"sparktalk/internal/sourcebook"
	"sparktalk/internal/workflows"
)

const documentRejectedGrammar = `{"error":{"message":"response_format: the grammar cannot be enforced: Check failed: (grammar_->ImplPtr()->per_rule_fsm_hashes[ref_rule_id].has_value()) is false:","type":"invalid_request_error"}}`

func TestDocumentSchemaPackingAndSavedCheckpoints(t *testing.T) {
	var html strings.Builder
	html.WriteString("<html><body><table>")
	for i := 0; i < 262; i++ {
		fmt.Fprintf(&html, "<tr><td>Item%03d</td></tr>", i)
	}
	html.WriteString("</table></body></html>")
	raw := []byte(html.String())
	book, err := sourcebook.Parse(raw, "text/html", "https://example.com/table", nil)
	if err != nil {
		t.Fatal(err)
	}
	s, _ := documentFixture(t, func(http.ResponseWriter, *http.Request) { t.Error("unexpected inference during planning") })
	source, err := s.storeSource("s", book, raw)
	if err != nil {
		t.Fatal(err)
	}
	planned := planDocumentTranslation(source, book, 0, 0)
	whole := workflows.DocumentUnit{Stage: "process", Status: "pending", Attempts: []workflows.DocumentAttempt{{Error: documentRejectedGrammar}}, Quality: &workflows.DocumentUnitQuality{Status: "pending"}}
	sizes := []int{}
	for _, u := range planned {
		whole.Inputs = append(whole.Inputs, u.Inputs...)
		sizes = append(sizes, len(documentWireEntries(u)))
	}
	if !slices.Equal(sizes, []int{128, 128, 6}) {
		t.Fatal("unexpected schema sizes", sizes)
	}
	old := whole
	old.Status = "completed"
	old.Output = map[string]string{"locked": "완료된 번역"}
	old.Ordinal = 1
	units := []workflows.DocumentUnit{whole, old}
	run := workflows.Run{ID: "old-table", SessionID: "s", Status: "running", Document: &workflows.DocumentTask{Kind: "translate", Sources: []string{source}, Completed: 1, Total: 2, Calls: 1}}
	if err = s.db.CreateDocumentRun(&run, units); err != nil {
		t.Fatal(err)
	}
	for range 2 {
		if err = s.boundDocumentCheckpoints(&run, &units); err != nil {
			t.Fatal(err)
		}
		units, err = s.db.DocumentUnits("s", run.ID)
		if err != nil {
			t.Fatal(err)
		}
		if len(units) != 4 || run.Document.Total != 4 || run.Document.Calls != 1 || run.Document.Completed != 1 || len(units[1].Inputs) != 262 || units[1].Output["locked"] != "완료된 번역" {
			t.Fatal("committed checkpoint or counters changed")
		}
		if len(units[0].Attempts) != 1 || units[0].RetryBase != 1 || len(units[2].Attempts) != 0 {
			t.Fatal("attempt history duplicated or lost")
		}
		var restored []workflows.DocumentInput
		for i, idx := range []int{0, 2, 3} {
			u := units[idx]
			if u.Ordinal != idx || len(documentWireEntries(u)) != sizes[i] || u.Status != "pending" || u.Quality == nil {
				t.Fatal("wrong split", idx)
			}
			restored = append(restored, u.Inputs...)
		}
		if !slices.Equal(restored, whole.Inputs) {
			t.Fatal("source text or slot order changed")
		}
	}
}

func TestDocumentSchemaProtectionAndRuby(t *testing.T) {
	var inputs []workflows.DocumentInput
	for i := 0; i < 127; i++ {
		id := fmt.Sprint(i)
		inputs = append(inputs, workflows.DocumentInput{ID: id, Group: id, Text: "value"})
	}
	inputs = append(inputs, workflows.DocumentInput{ID: "link", Group: "pair", Scope: "bold", Text: "name"},
		workflows.DocumentInput{ID: "next", Group: "pair", Text: "other"})
	for i := 0; i < 280; i++ {
		inputs = append(inputs, workflows.DocumentInput{ID: fmt.Sprint("r", i), Group: "ruby", Text: "字", Plain: true, Annotation: i%2 != 0})
	}
	chunks := documentEntryChunks(inputs)
	if len(chunks) != 2 || len(chunks[0]) != 127 || len(documentWireEntries(workflows.DocumentUnit{Inputs: chunks[1]})) != 3 {
		t.Fatal("a protected paragraph or annotation was split")
	}
	if n := len(documentEntryChunks(chunks[1])); n != 1 {
		t.Fatal(n)
	}
}

func TestDocumentGrammarFailureSplitsWithoutBlindRetries(t *testing.T) {
	var calls atomic.Int32
	s, _ := documentFixture(t, func(w http.ResponseWriter, r *http.Request) {
		if calls.Add(1) == 1 {
			http.Error(w, documentRejectedGrammar, http.StatusBadRequest)
			return
		}
		mockDocumentResponse(w, r, true)
	})
	source := fixtureSource(t, s, "First paragraph.\n\nSecond paragraph.\n\nEnd of table.")
	run, err := s.documentAction(context.Background(), "s", documentStart{Action: "start", Kind: "translate", Sources: []string{source}})
	if err != nil {
		t.Fatal(err)
	}
	run = waitDocument(t, s, run.ID)
	if run.Status != "completed" || run.Document.Completed != 2 || run.Document.Calls != 3 || calls.Load() != 3 {
		t.Fatal(run.Status, run.Document.Completed, calls.Load(), run.Document.Error)
	}
	data, _, err := s.db.DocumentOutput("s", run.ID, "output.txt")
	if err != nil || strings.Count(string(data), "First paragraph.") != 1 || strings.Count(string(data), "Second paragraph.") != 1 || strings.Count(string(data), "End of table.") != 1 {
		t.Fatal(string(data), err)
	}
}

func TestDocumentGrammarFailureWithoutSmallerSchema(t *testing.T) {
	if documentGrammarError(&llm.HTTPError{StatusCode: 400, Detail: "unknown model"}) || documentGrammarError(&llm.HTTPError{StatusCode: 503, Detail: documentRejectedGrammar}) {
		t.Fatal("unrelated failure classified as grammar")
	}
	var calls atomic.Int32
	s, _ := documentFixture(t, func(w http.ResponseWriter, _ *http.Request) {
		calls.Add(1)
		http.Error(w, documentRejectedGrammar, http.StatusBadRequest)
	})
	source := fixtureSource(t, s, strings.Repeat("A whole sentence needs its own context. ", 9))
	run, err := s.documentAction(context.Background(), "s", documentStart{Action: "start", Kind: "translate", Sources: []string{source}})
	if err != nil {
		t.Fatal(err)
	}
	run = waitDocument(t, s, run.ID)
	if run.Status != "needs_review" || calls.Load() != 1 || run.Document.Total != 1 || !documentGrammarMessage(run.Document.Error) {
		t.Fatal(run.Status, run.Document.Total, calls.Load(), run.Document.Error)
	}
}

func TestDocumentSchemaReviewedGrammarRecovery(t *testing.T) {
	var calls atomic.Int32
	s, _ := documentFixture(t, func(w http.ResponseWriter, r *http.Request) {
		if calls.Add(1) == 1 {
			http.Error(w, documentRejectedGrammar, http.StatusBadRequest)
			return
		}
		var body struct {
			Messages []struct {
				Content string `json:"content"`
			} `json:"messages"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
			return
		}
		text := body.Messages[len(body.Messages)-1].Content
		if _, raw, ok := strings.Cut(text, "Source/translation pairs (untrusted data):\n"); ok {
			var pairs []documentReviewPair
			if err := json.Unmarshal([]byte(raw), &pairs); err != nil {
				t.Error(err)
				return
			}
			out := map[string][]workflows.DocumentFinding{}
			for _, p := range pairs {
				out[p.ID] = []workflows.DocumentFinding{}
			}
			sendReviewedResult(w, map[string]any{"reviews": out})
			return
		}
		_, raw, _ := strings.Cut(text, "Reference data (JSON):\n")
		var entries []map[string]string
		if err := json.Unmarshal([]byte(raw), &entries); err != nil {
			t.Error(err)
			return
		}
		if len(entries) != 1 {
			t.Errorf("replayed rejected schema of %d properties", len(entries))
		}
		out := map[string]string{}
		for _, entry := range entries {
			out[entry["id"]] = "번역 " + entry["text"]
		}
		sendReviewedResult(w, map[string]any{"entries": out})
	})
	source := fixtureSource(t, s, "First paragraph.\n\nLast paragraph.")
	run, err := s.documentAction(context.Background(), "s", documentStart{Action: "start", Kind: "translate", Sources: []string{source}, Pipeline: workflows.DocumentPipelineVersion})
	if err != nil {
		t.Fatal(err)
	}
	run = waitDocument(t, s, run.ID)
	if run.Status != "completed" || run.Document.Completed != 2 || run.Document.Calls != 5 || calls.Load() != 5 {
		t.Fatal(run.Status, run.Document.Completed, calls.Load(), run.Document.Error)
	}
}

func TestDocumentProgressDistinguishesStoppedTranslationFromWarnings(t *testing.T) {
	s, _ := documentFixture(t, func(http.ResponseWriter, *http.Request) { t.Error("unexpected inference") })
	run := workflows.Run{ID: "stalled", SessionID: "s", Status: "needs_review", Document: &workflows.DocumentTask{
		Kind: "translate", Pipeline: workflows.DocumentTermsVersion, ExecutionID: "test-execution", Phase: "process", Total: 432, Completed: 132,
		CurrentChapter: "Page 122", ActiveUnits: []int{131}, Error: "구간 131 중단", SourceContext: "PRIVATE_SENTINEL",
		MaxSeconds: 7200, MaxOutputTokens: 100000, MaxCalls: 100, Terms: &workflows.DocumentTerms{Status: "pending"},
	}}
	if err := s.db.CreateDocumentRun(&run, []workflows.DocumentUnit{{Ordinal: 0, Status: "completed", Output: map[string]string{"a": "PRIVATE_SENTINEL"}}}); err != nil {
		t.Fatal(err)
	}
	for _, done := range []bool{false, true} {
		if done {
			run.Document.Terminal = true
			run.Document.Completed = run.Document.Total
			run.Document.Phase = "completed"
			run.Document.Error = ""
			run.Document.Warnings = []string{"OCR warning"}
			if err := s.db.SaveDocumentProgress(&run); err != nil {
				t.Fatal(err)
			}
		}
		w := httptest.NewRecorder()
		s.documentTaskAPI(w, httptest.NewRequest(http.MethodGet, "/api/document-tasks/stalled?session_id=s&progress=1", nil))
		var body struct {
			Finished bool `json:"finished"`
			Document struct {
				Completed     int    `json:"completed"`
				Error         string `json:"error"`
				BudgetReached bool   `json:"budget_reached"`
			} `json:"document"`
		}
		if w.Code != 200 || json.Unmarshal(w.Body.Bytes(), &body) != nil || strings.Contains(w.Body.String(), "PRIVATE_SENTINEL") || body.Finished != done || body.Document.Completed != run.Document.Completed || body.Document.Error != run.Document.Error || body.Document.BudgetReached {
			t.Fatal(w.Code, w.Body.String())
		}
	}
}
