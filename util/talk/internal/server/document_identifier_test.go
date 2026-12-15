package server

import (
	"context"
	"fmt"
	"net/http"
	"sparktalk/internal/workflows"
	"testing"
	"time"
)

func TestPreservedIdentifierFastPathHasConservativeBoundaries(t *testing.T) {
	for _, tc := range []struct {
		name, source, target, pinned string
		want                         bool
	}{
		{"SPICE", "Use SPICE.", "SPICE 사용.", "", true},
		{"ITL1", "ITL1 = 100", "ITL1 = 100", "", true},
		{"GMIN", "GMIN GMIN", "GMIN 및 GMIN", "GMIN", true},
		{"SPICE", "Use SPICE.", "스파이스 사용.", "", false},
		{"SPICE", "Use SPICE.", "SPICE 사용.", "스파이스", false},
		{"SPICE", "SPICE SPICE", "SPICE 및 스파이스", "", false},
		{"SPICE", "SPICE", "SPICER", "", false},
		{"SPICE", "SPICE", "SPICE SPICE", "", false},
		{"Gear", "Gear method", "Gear 방법", "", false},
		{"analysis", "analysis", "analysis", "", false},
		{"X", "X", "X", "", false},
	} {
		c := workflows.DocumentTermCase{Source: tc.name, Pinned: tc.pinned}
		r := workflows.DocumentTermReference{Source: tc.source, Target: tc.target}
		if got := termIdentifierPreserved(c, r); got != tc.want {
			t.Errorf("%+v: %v", tc, got)
		}
	}
}

func TestHundredsOfPreservedIdentifiersDoNotTriggerModelCalls(t *testing.T) {
	s, _ := documentFixture(t, func(http.ResponseWriter, *http.Request) {
		t.Error("unchanged identifier should not need model inference")
	})
	run, _, p := memoryRun(t, s)
	run.Document.Profiles.Review = p
	var units []workflows.DocumentUnit
	term := workflows.DocumentTermCase{Source: "SPICE", Status: "pending"}
	for i := 0; i < 414; i++ {
		id := fmt.Sprintf("b%d", i)
		source := "Use SPICE."
		target := "SPICE 사용."
		units = append(units, workflows.DocumentUnit{Ordinal: i, Status: "completed", Inputs: []workflows.DocumentInput{{ID: id, Text: source}}, Output: map[string]string{id: target}})
		term.References = append(term.References, workflows.DocumentTermReference{ID: fmt.Sprintf("r%d", i), Ordinal: i, InputIDs: []string{id}, Source: source, Target: target, Status: "pending"})
	}
	run.Document.Terms = &workflows.DocumentTerms{Status: "running", Cases: []workflows.DocumentTermCase{term}}
	if err := s.db.SaveDocumentProgress(&run, units...); err != nil {
		t.Fatal(err)
	}
	if err := s.processDocumentTerms(context.Background(), &run, units, time.Now(), 0); err != nil {
		t.Fatal(err)
	}
	if run.Document.Calls != 0 || run.Document.Terms.Checked != 1 || run.Document.Terms.Status != "complete" {
		t.Fatal("unexpected inference/accounting", run.Document)
	}
	for _, r := range run.Document.Terms.Cases[0].References {
		if r.Status != "kept" {
			t.Fatal("reference not checked", r.ID)
		}
	}
	saved, err := s.db.DocumentUnits("s", run.ID)
	if err != nil || len(saved) != 414 {
		t.Fatal(len(saved), err)
	}
	for _, u := range saved {
		for _, value := range u.Output {
			if value != "SPICE 사용." {
				t.Fatal("translated content changed")
			}
		}
	}
}

func TestIdentifierMentionedInUserInstructionsStillUsesReview(t *testing.T) {
	calls := 0
	s, _ := documentFixture(t, func(w http.ResponseWriter, r *http.Request) { calls++; noRoom(w) })
	run, u, p := memoryRun(t, s)
	run.Document.Profiles.Review = p
	run.Document.Instructions = "SPICE는 스파이스로 표기한다."
	u.Inputs[0].Text = "Use SPICE."
	u.Output[u.Inputs[0].ID] = "SPICE 사용."
	run.Document.Terms = &workflows.DocumentTerms{Status: "running", Cases: []workflows.DocumentTermCase{{Source: "SPICE", Status: "pending", References: []workflows.DocumentTermReference{{ID: "r1", Ordinal: 0, InputIDs: []string{u.Inputs[0].ID}, Source: u.Inputs[0].Text, Status: "pending"}}}}}
	if err := s.db.SaveDocumentProgress(&run, u); err != nil {
		t.Fatal(err)
	}
	if err := s.processDocumentTerms(context.Background(), &run, []workflows.DocumentUnit{u}, time.Now(), 0); err == nil || calls == 0 {
		t.Fatal("explicit instruction skipped", calls, err)
	}
	if run.Document.Terms.Cases[0].References[0].Status == "kept" {
		t.Fatal("explicit instruction silently accepted unchanged spelling")
	}
}
