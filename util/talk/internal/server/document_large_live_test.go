package server

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"testing"
	"time"

	"sparktalk/internal/config"
	"sparktalk/internal/db"
	"sparktalk/internal/llm"
	"sparktalk/internal/sourcebook"
	"sparktalk/internal/workflows"
)

// Explicit opt-in: uses the configured real model and a private database.
func TestLargeDocumentRealModelCompletion(t *testing.T) {
	dir := os.Getenv("SPARKTALK_LARGE_LIVE")
	input := os.Getenv("SPARKTALK_LARGE_SOURCE_ZIP")
	if dir == "" || input == "" {
		t.Skip("opt-in long real-model translation")
	}
	if err := os.MkdirAll(dir, 0700); err != nil {
		t.Fatal(err)
	}
	var cfg config.Config
	var configReader *os.File
	var err error
	if configPath := os.Getenv("SPARKTALK_LARGE_CONFIG"); configPath != "" {
		configReader, err = os.Open(configPath)
		if err != nil {
			t.Fatal(err)
		}
		err = json.NewDecoder(configReader).Decode(&cfg)
		configReader.Close()
	} else {
		r, requestErr := http.Get("http://127.0.0.1:8585/api/config")
		if requestErr != nil {
			t.Fatal(requestErr)
		}
		err = json.NewDecoder(r.Body).Decode(&cfg)
		r.Body.Close()
	}
	if err != nil {
		t.Fatal(err)
	}
	cfg.Runtime.Mode = "external" // No model/service lifecycle changes from the test.
	database, err := db.Open(filepath.Join(dir, "translation.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer database.Close()
	makeServer := func() *Server {
		return &Server{db: database, cfg: cfg, llm: llm.New(cfg.Model.Endpoint, cfg.Model.DefaultModel, cfg.Model.APIKey, cfg.Model.ModelType)}
	}
	s := makeServer()
	defer func() {
		s.tasks.Stop()
		ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer cancel()
		s.tasks.Wait(ctx)
	}()
	if _, err = database.Session("qualification"); err != nil {
		if _, err = database.CreateSession("qualification", "Large document qualification", cfg.Model.DefaultModel, "medium"); err != nil {
			t.Fatal(err)
		}
	}
	const sourceID = "full-book"
	book, err := database.Source("qualification", sourceID, true)
	if err != nil {
		f, e := os.Open(input)
		if e != nil {
			t.Fatal(e)
		}
		info, e := f.Stat()
		if e != nil {
			t.Fatal(e)
		}
		book, e = sourcebook.ParseDigitizedReader(f, info.Size())
		f.Close()
		if e != nil {
			t.Fatal(e)
		}
		if e = database.SaveSource(sourceID, "qualification", book, nil); e != nil {
			t.Fatal(e)
		}
	}
	var run workflows.Run
	statePath := filepath.Join(dir, "run-id.json")
	if raw, e := os.ReadFile(statePath); e == nil {
		var id string
		json.Unmarshal(raw, &id)
		run, err = database.DocumentRun("qualification", id)
		if err != nil {
			t.Fatal(err)
		}
		if run.Status == "running" {
			run.Status = "paused"
			if err = database.SaveDocumentProgress(&run); err != nil {
				t.Fatal(err)
			}
		}
		// The private qualification runner receives an explicitly authorized,
		// absolute ceiling. Repeating a recovery invocation cannot renew it.
		if raw := os.Getenv("SPARKTALK_LARGE_BUDGET_SECONDS"); raw != "" {
			ceiling, parseErr := strconv.Atoi(raw)
			if parseErr != nil || ceiling <= 0 {
				t.Fatal("SPARKTALK_LARGE_BUDGET_SECONDS must be a positive integer")
			}
			if ceiling > run.Document.MaxSeconds {
				run.Document.MaxSeconds = ceiling
				run.Document.MaxCalls = max(run.Document.MaxCalls, run.Document.Calls+2048)
				run.Document.MaxOutputTokens = max(run.Document.MaxOutputTokens, run.Document.OutputTokens+2_000_000)
				if err = database.SaveDocumentProgress(&run); err != nil {
					t.Fatal(err)
				}
			}
		}
		if !run.DocumentFinished() {
			run, err = s.documentAction(context.Background(), "qualification", documentStart{Action: "resume", RunID: id, ExtendBudget: os.Getenv("SPARKTALK_LARGE_EXTEND_BUDGET") == "1"})
		}
	} else {
		run, err = s.documentAction(context.Background(), "qualification", documentStart{Action: "start", Kind: "translate", Sources: []string{sourceID}, Instructions: "이 문서 전체를 한국어로 빠짐없이 번역한다. 기술 용어, 숫자, 부정문, 표, 수식, 이미지와 문단 순서를 보존한다. 요약하거나 생략하지 않는다.", Effort: "medium", Pipeline: workflows.DocumentTermsVersion, Format: "docx"})
		if err == nil {
			raw, _ := json.Marshal(run.ID)
			os.WriteFile(statePath, raw, 0600)
		}
	}
	if err != nil {
		t.Fatal(err)
	}
	started := time.Now()
	deadline := started.Add(time.Duration(max(0, run.Document.MaxSeconds-run.Document.ElapsedSeconds))*time.Second + time.Hour)
	last := ""
	paused := false
	for time.Now().Before(deadline) {
		run, err = database.DocumentRun("qualification", run.ID)
		if err != nil {
			t.Fatal(err)
		}
		state := fmt.Sprintf("%s/%s/%d/%d/%d", run.Status, run.Document.Phase, run.Document.Completed, run.Document.Total, run.Document.Calls)
		if state != last {
			raw, _ := json.Marshal(map[string]any{"status": run.Status, "phase": run.Document.Phase, "completed": run.Document.Completed, "total": run.Document.Total, "calls": run.Document.Calls, "tokens": run.Document.OutputTokens, "seconds": time.Since(started).Seconds()})
			fmt.Println(string(raw))
			os.WriteFile(filepath.Join(dir, "progress.json"), raw, 0600)
			last = state
		}
		if run.Status == "failed" || run.Status == "canceled" || run.Status == "paused" {
			raw, _ := json.MarshalIndent(run, "", "  ")
			os.WriteFile(filepath.Join(dir, "stopped.json"), raw, 0600)
			t.Fatalf("translation stopped: %s; inspect saved state", run.Status)
		}
		if run.DocumentFinished() {
			break
		}
		if !paused && run.Document.Completed >= 1 {
			if _, err = s.documentAction(context.Background(), "qualification", documentStart{Action: "pause", RunID: run.ID}); err != nil {
				t.Fatal(err)
			}
			until := time.Now().Add(45 * time.Second)
			for time.Now().Before(until) {
				saved, _ := database.DocumentRun("qualification", run.ID)
				if saved.Status == "paused" {
					break
				}
				time.Sleep(200 * time.Millisecond)
			}
			ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
			s.tasks.Stop()
			err = s.tasks.Wait(ctx)
			cancel()
			if err != nil {
				t.Fatal(err)
			}
			s = makeServer()
			if _, err = s.documentAction(context.Background(), "qualification", documentStart{Action: "resume", RunID: run.ID}); err != nil {
				t.Fatal(err)
			}
			paused = true
			fmt.Println(`{"checkpoint_restart":"resumed"}`)
		}
		time.Sleep(2 * time.Second)
	}
	if !run.DocumentFinished() {
		t.Fatal("long translation deadline exceeded")
	}
	for _, format := range []string{"txt", "html", "zip", "docx"} {
		data, mime, e := database.DocumentOutput("qualification", run.ID, "output."+format)
		if e != nil || len(data) == 0 {
			t.Fatalf("missing %s output: %v", format, e)
		}
		os.WriteFile(filepath.Join(dir, "output."+format), data, 0600)
		t.Logf("%s: %d bytes %s", format, len(data), mime)
	}
	report := map[string]any{"status": run.Status, "source_characters": len([]rune(book.Text)), "source_blocks": len(book.TranslationSlots()), "source_assets": len(book.Assets), "completed_units": run.Document.Completed, "total_units": run.Document.Total, "calls": run.Document.Calls, "output_tokens": run.Document.OutputTokens, "elapsed_seconds": time.Since(started).Seconds(), "warnings": run.Document.Warnings, "checkpoint_restart": paused, "model": cfg.Model.DefaultModel, "pipeline": run.Document.Pipeline}
	raw, _ := json.MarshalIndent(report, "", "  ")
	os.WriteFile(filepath.Join(dir, "result.json"), raw, 0600)
}
