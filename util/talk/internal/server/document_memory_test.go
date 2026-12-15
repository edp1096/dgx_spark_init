package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"reflect"
	"strings"
	"testing"
	"time"

	"sparktalk/internal/llm"
	"sparktalk/internal/workflows"
)

func memoryRun(t *testing.T, s *Server) (workflows.Run, workflows.DocumentUnit, workflows.DocumentProfile) {
	t.Helper()
	s.cfg.Context.WindowTokens = 65536
	profiles := documentProfiles(s.cfg, "off")
	u := workflows.DocumentUnit{Ordinal: 0, Status: "completed", Inputs: []workflows.DocumentInput{{ID: "source:0", Text: "All source text must stay intact."}}, Output: map[string]string{"source:0": "원문을 모두 보존한다."}}
	run := workflows.Run{ID: "memory", SessionID: "s", Status: "paused", Document: &workflows.DocumentTask{Pipeline: workflows.DocumentTermsVersion, Model: s.cfg.Model.DefaultModel, ModelType: s.cfg.Model.ModelType, Endpoint: s.cfg.Model.Endpoint, Effort: "off", Profiles: profiles, MaxCalls: 100, MaxSeconds: 3600, MaxOutputTokens: 100000, ActiveUnits: []int{1}}}
	if err := s.db.CreateDocumentRun(&run, []workflows.DocumentUnit{u}); err != nil {
		t.Fatal(err)
	}
	claimed, err := s.db.ClaimDocumentRun("s", run.ID)
	if err != nil {
		t.Fatal(err)
	}
	run = claimed
	return run, u, profiles.Translate
}

func noRoom(w http.ResponseWriter) {
	w.Header().Set("Content-Type", "text/event-stream")
	fmt.Fprint(w, "data: {\"error\":{\"message\":\"NoRoom\",\"type\":\"server_error\"}}\n\n")
}

func TestDocumentMemoryBackoffPersistsLimitsAndCountsEveryRequest(t *testing.T) {
	var limits []int
	var bodies []string
	s, _ := documentFixture(t, func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			MaxTokens int             `json:"max_completion_tokens"`
			Messages  json.RawMessage `json:"messages"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		limits = append(limits, body.MaxTokens)
		bodies = append(bodies, string(body.Messages))
		if body.MaxTokens > 1024 {
			noRoom(w)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"{\\\"ok\\\":true}\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
	})
	run, u, p := memoryRun(t, s)
	request := termRequest("Check the complete source.", map[string]string{"source": u.Inputs[0].Text}, termObject(map[string]any{"ok": map[string]any{"type": "boolean"}}))
	result, attempt, err := s.requestReviewedStage(context.Background(), &run, documentProfileRun(run, p), u, p, "terms_extract", time.Now(), 0, request)
	if err != nil || result.Content != `{"ok":true}` {
		t.Fatal(result, err)
	}
	if !reflect.DeepEqual(limits, []int{4096, 2048, 1024}) {
		t.Fatal("output reservations", limits)
	}
	for _, body := range bodies {
		if body != bodies[0] || !strings.Contains(body, u.Inputs[0].Text) {
			t.Fatal("retry changed source or instructions")
		}
	}
	if err = s.db.SaveDocumentReviewProgress(&run, attempt, nil, nil); err != nil {
		t.Fatal(err)
	}
	saved, err := s.db.DocumentRun("s", run.ID)
	if err != nil || saved.Document.Calls != 3 || saved.Document.MemoryOutputLimit != 1024 {
		t.Fatal("accounting/resume", saved.Document, err)
	}
	// Reloading a checkpoint uses the smaller reservation immediately.
	_, attempt, err = s.requestReviewedStage(context.Background(), &saved, documentProfileRun(saved, p), u, p, "terms_extract", time.Now(), 0, request)
	if err != nil || limits[len(limits)-1] != 1024 {
		t.Fatal("learned limit not reused", limits, err)
	}
	if s.cfg.Context.WindowTokens != 65536 || s.cfg.Model.DefaultModel != p.Model {
		t.Fatal("global model configuration changed")
	}
}

func TestDocumentMemoryBackoffNeverReplaysPartialOutputOrCancellation(t *testing.T) {
	for _, reason := range []string{"partial", "cancel"} {
		t.Run(reason, func(t *testing.T) {
			calls := 0
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			s, _ := documentFixture(t, func(w http.ResponseWriter, r *http.Request) {
				calls++
				w.Header().Set("Content-Type", "text/event-stream")
				if reason == "partial" {
					fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"already thinking\"}}]}\n\n")
				} else {
					cancel()
				}
				noRoom(w)
			})
			run, u, p := memoryRun(t, s)
			result, _, err := s.requestReviewedStage(ctx, &run, documentProfileRun(run, p), u, p, "terms_extract", time.Now(), 0, termRequest("check", nil, termObject(nil)))
			if err == nil || calls != 1 {
				t.Fatal("request replayed", calls, err)
			}
			if reason == "partial" && result.Reasoning == "" {
				t.Fatal("partial response lost")
			}
		})
	}
}

func TestDocumentMemoryFailureIsBoundedAndPreservesCheckpoint(t *testing.T) {
	calls := 0
	s, _ := documentFixture(t, func(w http.ResponseWriter, r *http.Request) { calls++; noRoom(w) })
	run, u, p := memoryRun(t, s)
	_, attempt, err := s.requestReviewedStage(context.Background(), &run, documentProfileRun(run, p), u, p, "terms_extract", time.Now(), 0, termRequest("check", nil, termObject(nil)))
	if !errors.Is(err, errDocumentMemory) || calls != 3 || attempt.FailureKind != "memory_capacity" {
		t.Fatal(calls, attempt, err)
	}
	if e := s.db.SaveDocumentReviewProgress(&run, attempt, nil, nil); e != nil {
		t.Fatal(e)
	}
	units, e := s.db.DocumentUnits("s", run.ID)
	if e != nil || !reflect.DeepEqual(units[0].Output, u.Output) || units[0].Status != "completed" {
		t.Fatal("completed checkpoint changed", units, e)
	}
	if run.Document.Calls != 3 {
		t.Fatal("incorrect request count", run.Document.Calls)
	}
}

func TestDocumentMemoryRetryHonorsExistingBudget(t *testing.T) {
	calls := 0
	s, _ := documentFixture(t, func(w http.ResponseWriter, r *http.Request) { calls++; noRoom(w) })
	run, u, p := memoryRun(t, s)
	run.Document.MaxCalls = 1
	_, _, err := s.requestReviewedStage(context.Background(), &run, documentProfileRun(run, p), u, p, "terms_extract", time.Now(), 0, termRequest("check", nil, termObject(nil)))
	if err == nil || !strings.Contains(err.Error(), "budget") || calls != 1 || run.Document.MaxCalls != 1 {
		t.Fatal(calls, err)
	}
	if documentMemoryError(fmt.Errorf("connection reset")) {
		t.Fatal("unrelated transport failure treated as memory admission")
	}
	if !documentMemoryError(fmt.Errorf("wrapped: %w", errDocumentMemory)) {
		t.Fatal("memory failure classification lost")
	}
	// The original model error remains available to diagnostics.
	if !documentMemoryError(&llm.HTTPError{StatusCode: 500, Detail: `{"message":"NoRoom"}`}) {
		t.Fatal("HTTP memory error not detected")
	}
}

func TestDocumentMemorySplitsTermBatchWithoutDroppingReferences(t *testing.T) {
	var batches []int
	s, _ := documentFixture(t, func(w http.ResponseWriter, r *http.Request) {
		var request struct {
			Messages []struct {
				Content string `json:"content"`
			} `json:"messages"`
		}
		if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
			t.Error(err)
			return
		}
		content := request.Messages[len(request.Messages)-1].Content
		_, raw, ok := strings.Cut(content, "Document evidence (JSON):\n")
		if !ok {
			t.Error("missing term evidence")
			noRoom(w)
			return
		}
		var evidence struct {
			Paragraphs []struct {
				ID       string   `json:"id"`
				Evidence []string `json:"evidence_options"`
			} `json:"paragraphs"`
		}
		if err := json.Unmarshal([]byte(raw), &evidence); err != nil {
			t.Error(err)
			return
		}
		batches = append(batches, len(evidence.Paragraphs))
		if len(evidence.Paragraphs) > 1 {
			noRoom(w)
			return
		}
		row := evidence.Paragraphs[0]
		sendReviewedResult(w, map[string]any{"checks": map[string]any{row.ID: map[string]any{"status": "ordinary", "forms": []string{}, "evidence": row.Evidence[0], "referent": "", "reason": "일반 표현"}}})
	})
	run, u, p := memoryRun(t, s)
	u.Inputs[0].Text = "A person arrived."
	u.Output[u.Inputs[0].ID] = "사람이 도착했다."
	v := u
	v.Ordinal = 1
	v.Inputs = []workflows.DocumentInput{{ID: "source:1", Text: "A person left."}}
	v.Output = map[string]string{"source:1": "사람이 떠났다."}
	units := []workflows.DocumentUnit{u, v}
	run.Document.Profiles.Review = p
	run.Document.Terms = &workflows.DocumentTerms{Status: "running", Cases: []workflows.DocumentTermCase{{Source: "person", Status: "pending", References: []workflows.DocumentTermReference{
		{ID: "r1", Ordinal: 0, InputIDs: []string{"source:0"}, Source: u.Inputs[0].Text, Status: "pending"},
		{ID: "r2", Ordinal: 1, InputIDs: []string{"source:1"}, Source: v.Inputs[0].Text, Status: "pending"},
	}}}}
	if err := s.db.SaveDocumentProgress(&run, units...); err != nil {
		t.Fatal(err)
	}
	if err := s.processDocumentTerms(context.Background(), &run, units, time.Now(), 0); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(batches, []int{2, 2, 2, 1, 1}) {
		t.Fatal("unexpected adaptive batches", batches)
	}
	for _, r := range run.Document.Terms.Cases[0].References {
		if r.Status != "ordinary" {
			t.Fatal("reference not processed", r)
		}
	}
	if run.Document.MemoryTermBatchLimit != 1 || run.Document.Terms.Status != "complete" || run.Document.Calls != 5 {
		t.Fatal("incomplete accounting/progress", run.Document)
	}
	saved, err := s.db.DocumentUnits("s", run.ID)
	if err != nil || !reflect.DeepEqual(saved[0].Output, u.Output) || !reflect.DeepEqual(saved[1].Output, v.Output) {
		t.Fatal("translated text changed", saved, err)
	}
}

func TestDocumentMemoryLearnedCapCanGrowForLongerTermDecision(t *testing.T) {
	var limits []int
	s, _ := documentFixture(t, func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Limit int `json:"max_completion_tokens"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		limits = append(limits, body.Limit)
		w.Header().Set("Content-Type", "text/event-stream")
		if body.Limit < 4096 {
			fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"decision requires more capacity\"},\"finish_reason\":\"length\"}],\"usage\":{\"completion_tokens\":10}}\n\ndata: [DONE]\n\n")
			return
		}
		sendReviewedResult(w, map[string]bool{"ok": true})
	})
	run, u, p := memoryRun(t, s)
	run.Document.MemoryOutputLimit = 1024
	result, attempt, err := s.requestReviewedStage(context.Background(), &run, documentProfileRun(run, p), u, p, "terms_decide", time.Now(), 0, termRequest("check", nil, termObject(nil)))
	if err != nil || result.Content != `{"ok":true}` || !reflect.DeepEqual(limits, []int{1024, 2048, 4096}) {
		t.Fatal(limits, result, err)
	}
	if err = s.db.SaveDocumentReviewProgress(&run, attempt, nil, nil); err != nil {
		t.Fatal(err)
	}
	saved, err := s.db.DocumentRun("s", run.ID)
	if err != nil || saved.Document.MemoryOutputLimit != 4096 || saved.Document.Calls != 3 || saved.Document.OutputTokens < 20 {
		t.Fatal("growth accounting", saved.Document, err)
	}
}

func TestDocumentMemoryBackoffDoesNotOscillateOrExceedOriginalCeiling(t *testing.T) {
	for _, oscillate := range []bool{false, true} {
		t.Run(fmt.Sprint(oscillate), func(t *testing.T) {
			var limits []int
			s, _ := documentFixture(t, func(w http.ResponseWriter, r *http.Request) {
				var body struct {
					Limit int `json:"max_completion_tokens"`
				}
				json.NewDecoder(r.Body).Decode(&body)
				limits = append(limits, body.Limit)
				if oscillate && body.Limit > 1024 {
					noRoom(w)
					return
				}
				w.Header().Set("Content-Type", "text/event-stream")
				fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"incomplete\"},\"finish_reason\":\"length\"}]}\n\ndata: [DONE]\n\n")
			})
			run, u, p := memoryRun(t, s)
			run.Document.MemoryOutputLimit = 1024
			_, _, err := s.requestReviewedStage(context.Background(), &run, documentProfileRun(run, p), u, p, "terms_decide", time.Now(), 0, termRequest("check", nil, termObject(nil)))
			if err == nil {
				t.Fatal("unfinished response accepted")
			}
			seen := map[int]bool{}
			for _, limit := range limits {
				if limit > 4096 || seen[limit] {
					t.Fatal("repeated/excessive reservation", limits)
				}
				seen[limit] = true
			}
			if oscillate && !reflect.DeepEqual(limits, []int{1024, 2048}) {
				t.Fatal("oscillation", limits)
			}
			if !oscillate && !reflect.DeepEqual(limits, []int{1024, 2048, 4096}) {
				t.Fatal("original ceiling not honored", limits)
			}
		})
	}
}

func TestDocumentMemoryCannotGrowReservationOnAdmissionFailure(t *testing.T) {
	calls := 0
	s, _ := documentFixture(t, func(w http.ResponseWriter, r *http.Request) { calls++; noRoom(w) })
	run, u, p := memoryRun(t, s)
	request := func(ctx context.Context, client *llm.Client, r workflows.Run, _ workflows.DocumentUnit, _ int, emit func(string, string) error) (llm.StreamResult, error) {
		return streamDocumentUnit(ctx, client, r, nil, 512, emit)
	}
	_, _, err := s.requestReviewedStage(context.Background(), &run, documentProfileRun(run, p), u, p, "terms_extract", time.Now(), 0, request)
	if !errors.Is(err, errDocumentMemory) || calls != 1 {
		t.Fatal("grew an already rejected request", calls, err)
	}
}
