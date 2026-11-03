package server

import (
	"context"
	"crypto/rand"
	"database/sql"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"strings"
	"time"

	"sparktalk/internal/db"
	"sparktalk/internal/llm"
	"sparktalk/internal/sourcebook"
	"sparktalk/internal/workflows"
)

type extractionStart struct {
	Linked     *db.Attachment `json:"-"`
	Action     string         `json:"action"`
	Attachment string         `json:"attachment_id"`
	ID         string         `json:"run_id"`
	Language   string         `json:"language"`
	NextKind   string         `json:"next_kind,omitempty"`
	Format     string         `json:"format,omitempty"`
}

func routedExtractionID(ctx context.Context, session, identity, language, next, format, request string) string {
	if turn := turnFrom(ctx); turn != nil && turn.anchor > 0 {
		return documentTextHash(fmt.Sprintf("%s/%d/%s/%s/%s/%s/%s", session, turn.anchor, identity, language, next, format, documentTextHash(request)))[:32]
	}
	return ""
}

func extractionView(j db.ExtractionJob) map[string]any {
	base := "/document-extractions/" + url.PathEscape(j.ID) + "?session_id=" + url.QueryEscape(j.Session)
	result := map[string]any{"run_id": j.ID, "status": j.Status, "completed_pages": j.Completed, "total_pages": j.Total, "source_id": j.Source, "document_run_id": j.DocumentRun, "error": j.Error, "progress_url": base, "quality": "needs_review"}
	if j.ArtifactsReady {
		result["zip_url"] = "/api/document-extractions/" + url.PathEscape(j.ID) + "/document.zip?session_id=" + url.QueryEscape(j.Session)
	}
	return result
}

func (s *Server) registerDocumentExtraction(r *completionToolRegistry, session string) {
	r.register(llm.Tool{Type: "function", Function: llm.ToolFunction{Name: "document_extract", Description: "Start durable PDF digitization preserving original page/figure/formula images, LaTeX and structured tables. Returns a background run, not completed text. Source OCR quality requires review. Use status to obtain source_id after completion, then document_task for translation. pause/resume/cancel control extraction. Uploaded attachment_id must belong to this conversation. Whole-document translation can set next_kind=translate or summarize to continue automatically after extraction. Never reproduce the book in chat or code_project.", Parameters: json.RawMessage(`{"type":"object","properties":{"action":{"type":"string","enum":["start","status","pause","resume","cancel"]},"attachment_id":{"type":"string"},"run_id":{"type":"string"},"language":{"type":"string","description":"OCR language code, default en; use the source language, not the translation language."},"next_kind":{"type":"string","enum":["translate","summarize"]},"format":{"type":"string","enum":["docx","pdf","hwp","hwpx"]}},"required":["action"],"additionalProperties":false}`)}}, func(ctx context.Context, call llm.ToolCall, _ []llm.Message, _ eventEmitter) (registeredToolResult, error) {
		var a extractionStart
		decoder := json.NewDecoder(strings.NewReader(call.Function.Arguments))
		decoder.DisallowUnknownFields()
		if !json.Valid([]byte(call.Function.Arguments)) {
			return registeredToolResult{}, fmt.Errorf("document_extract requires one JSON object")
		}
		if err := decoder.Decode(&a); err != nil {
			return registeredToolResult{}, err
		}
		job, err := s.extractionAction(ctx, session, a)
		if err != nil {
			return registeredToolResult{}, err
		}
		raw, _ := json.Marshal(extractionView(job))
		result := registeredToolResult{Result: string(raw)}
		if a.Action == "start" || a.Action == "resume" {
			result.FinalContent = fmt.Sprintf("문서 추출 작업을 저장했습니다. [진행 상태](%s)에서 확인할 수 있습니다. OCR 결과는 원본 대조가 필요합니다.", extractionView(job)["progress_url"])
		}
		return result, nil
	})
}

func (s *Server) extractionAction(ctx context.Context, session string, a extractionStart) (db.ExtractionJob, error) {
	if _, err := s.db.Session(session); err != nil {
		return db.ExtractionJob{}, err
	}
	s.extractionMu.Lock()
	defer s.extractionMu.Unlock()
	if a.Action == "start" {
		if a.NextKind != "" && a.NextKind != "translate" && a.NextKind != "summarize" {
			return db.ExtractionJob{}, fmt.Errorf("invalid continuation kind")
		}
		switch a.Format {
		case "", "docx", "pdf", "hwp", "hwpx":
		default:
			return db.ExtractionJob{}, fmt.Errorf("invalid output format")
		}
		request, _ := ctx.Value(sessionTitleRequestKey{}).(string)
		if strings.TrimSpace(request) == "" || len(request) > 16000 {
			return db.ExtractionJob{}, fmt.Errorf("extraction requires the actual user request (at most 16000 bytes)")
		}
		attachments, err := s.conversationAttachments(ctx, session)
		if err != nil {
			return db.ExtractionJob{}, err
		}
		found := a.Linked != nil && a.Linked.ID == a.Attachment && a.Linked.MIME == "application/pdf"
		for _, item := range attachments {
			if item.Attachment.ID == a.Attachment && (item.Attachment.MIME == "application/pdf" || strings.HasSuffix(strings.ToLower(item.Attachment.Name), ".pdf")) {
				found = true
			}
		}
		if !found {
			return db.ExtractionJob{}, fmt.Errorf("PDF attachment is not available in this request")
		}
		if a.Language == "" {
			a.Language = "en"
		}
		if len(a.Language) > 32 || strings.ContainsAny(a.Language, " /\\\n\r") {
			return db.ExtractionJob{}, fmt.Errorf("invalid OCR language")
		}
		cfg, _ := s.snapshot()
		endpoint := cfg.Extra.DigitizerEndpoint
		if endpoint == "" {
			endpoint = "http://127.0.0.1:8697"
		}
		parsed, err := url.Parse(endpoint)
		if err != nil || parsed.Host == "" || (parsed.Scheme != "http" && parsed.Scheme != "https") {
			return db.ExtractionJob{}, fmt.Errorf("invalid digitizer endpoint")
		}
		effort, _ := ctx.Value(documentTurnEffortKey{}).(string)
		identity := a.Attachment
		if a.Linked != nil {
			identity = "url:" + a.Linked.SourceURL
		}
		id := newID()
		if stable := routedExtractionID(ctx, session, identity, a.Language, a.NextKind, a.Format, request); stable != "" {
			id = stable
		}
		if existing, e := s.db.Extraction(session, id); e == nil {
			return existing, nil
		} else if !errors.Is(e, sql.ErrNoRows) {
			return db.ExtractionJob{}, e
		}
		var token [32]byte
		if _, err := rand.Read(token[:]); err != nil {
			return db.ExtractionJob{}, err
		}
		job := db.ExtractionJob{LinkedAttachment: a.Linked, ID: id, Session: session, Attachment: a.Attachment, Owner: hex.EncodeToString(token[:]), Endpoint: strings.TrimRight(endpoint, "/"), Status: "uploading", Language: a.Language, NextKind: a.NextKind, Instructions: request, Effort: effort, Format: a.Format}
		if err := s.db.CreateExtraction(&job); err != nil {
			return job, err
		}
		s.scheduleExtractionLocked(job)
		return job, nil
	}
	job, err := s.db.Extraction(session, a.ID)
	if err != nil {
		return job, err
	}
	if a.Action == "status" {
		return job, nil
	}
	if job.Status == "completed" || job.Status == "canceled" {
		return job, fmt.Errorf("completed or canceled extraction is immutable")
	}
	if a.Action != "pause" && a.Action != "resume" && a.Action != "cancel" {
		return job, fmt.Errorf("unknown extraction action")
	}
	// Persist a stop before contacting the service; the worker cannot publish or
	// start translation after this point, even if transport is interrupted.
	if a.Action != "resume" {
		job.Status = "paused"
		if a.Action == "cancel" {
			job.Status = "canceled"
		}
		if err = s.db.SaveExtraction(&job); err != nil {
			return job, err
		}
		if cancel := s.extractionCancels[job.ID]; cancel != nil {
			cancel()
		}
	}
	response, err := s.extractionRequest(ctx, job, http.MethodPost, "/"+a.Action, nil)
	var remoteError *extractionHTTPError
	missing := errors.As(err, &remoteError) && remoteError.Status == http.StatusNotFound
	if err == nil {
		response.Body.Close()
	} else if a.Action == "resume" && !missing {
		return job, err
	}
	if a.Action == "resume" {
		job.Status = "running"
		if err != nil {
			job.Status = "uploading"
			err = nil
		}
		job.Error = ""
		if err = s.db.SaveExtraction(&job); err != nil {
			return job, err
		}
		s.scheduleExtractionLocked(job)
	}
	if missing && a.Action != "resume" {
		err = nil
	}
	if err != nil {
		job.Error = "Remote control pending: " + err.Error()
		_ = s.db.SaveExtraction(&job)
	}
	return job, nil
}

func (s *Server) extractionRequest(ctx context.Context, j db.ExtractionJob, method, suffix string, body io.Reader) (*http.Response, error) {
	ctx, cancel := context.WithTimeout(ctx, 2*time.Minute)
	request, err := http.NewRequestWithContext(ctx, method, j.Endpoint+"/v1/jobs/"+url.PathEscape(j.ID)+suffix, body)
	if err != nil {
		cancel()
		return nil, err
	}
	request.Header.Set("X-Document-Owner", j.Owner)
	if body != nil {
		request.Header.Set("Content-Type", "application/pdf")
	}
	response, err := http.DefaultClient.Do(request)
	if err != nil {
		cancel()
		return nil, err
	}
	if response.StatusCode != 200 {
		raw, _ := io.ReadAll(io.LimitReader(response.Body, 1024))
		response.Body.Close()
		cancel()
		return nil, &extractionHTTPError{Status: response.StatusCode, Detail: string(raw)}
	}
	response.Body = &extractionResponseBody{ReadCloser: response.Body, cancel: cancel}
	return response, nil
}

type extractionHTTPError struct {
	Status int
	Detail string
}

func (e *extractionHTTPError) Error() string {
	return fmt.Sprintf("digitizer HTTP %d: %s", e.Status, e.Detail)
}

type extractionResponseBody struct {
	io.ReadCloser
	cancel context.CancelFunc
}

func (r *extractionResponseBody) Close() error { defer r.cancel(); return r.ReadCloser.Close() }

func (s *Server) scheduleExtractionLocked(job db.ExtractionJob) {
	if s.extractionWorkers == nil {
		s.extractionWorkers = map[string]bool{}
	}
	if s.extractionWorkers[job.ID] {
		return
	}
	taskCtx, finish, err := s.tasks.Track(context.Background())
	if err != nil {
		return
	}
	ctx, cancel := context.WithCancel(taskCtx)
	if s.extractionCancels == nil {
		s.extractionCancels = map[string]context.CancelFunc{}
	}
	s.extractionCancels[job.ID] = cancel
	s.extractionWorkers[job.ID] = true
	go func() {
		defer cancel()
		defer finish()
		defer func() {
			s.extractionMu.Lock()
			defer s.extractionMu.Unlock()
			delete(s.extractionWorkers, job.ID)
			delete(s.extractionCancels, job.ID)
			current, e := s.db.Extraction(job.Session, job.ID)
			if e == nil && taskCtx.Err() == nil && (current.Status == "running" || current.Status == "uploading" || current.Status == "importing") {
				s.scheduleExtractionLocked(current)
			}
		}()
		s.runExtraction(ctx, job)
	}()
}
func (s *Server) recoverExtractions() {
	jobs, err := s.db.Extractions("", true)
	if err != nil {
		return
	}
	s.extractionMu.Lock()
	defer s.extractionMu.Unlock()
	for _, job := range jobs {
		s.scheduleExtractionLocked(job)
	}
}

func (s *Server) runExtraction(ctx context.Context, job db.ExtractionJob) {
	release, err := s.acquireWorkload(ctx, "extra-digitizer")
	if err != nil {
		s.extractionFailed(job, err)
		return
	}
	defer release()
	transportRetries := 0
	for {
		if ctx.Err() != nil {
			return
		}
		current, err := s.db.Extraction(job.Session, job.ID)
		if err != nil {
			return
		}
		job = current
		if job.Status == "paused" || job.Status == "canceled" || job.Status == "completed" {
			return
		}
		if job.Status == "uploading" {
			err = s.uploadExtraction(ctx, job)
			if err != nil {
				s.extractionFailed(job, err)
				return
			}
			s.extractionMu.Lock()
			current, e := s.db.Extraction(job.Session, job.ID)
			if e == nil && current.Status == "uploading" {
				current.Status = "running"
				e = s.db.SaveExtraction(&current)
			}
			s.extractionMu.Unlock()
			if e != nil {
				return
			}
			if current.Status == "paused" || current.Status == "canceled" {
				action := "pause"
				if current.Status == "canceled" {
					action = "cancel"
				}
				response, stopErr := s.extractionRequest(ctx, current, http.MethodPost, "/"+action, nil)
				if stopErr == nil {
					response.Body.Close()
				}
				return
			}
			continue
		}
		response, err := s.extractionRequest(ctx, job, http.MethodGet, "", nil)
		if err != nil {
			if ctx.Err() != nil {
				return
			}
			var networkError net.Error
			if errors.As(err, &networkError) && transportRetries < 10 {
				transportRetries++
				select {
				case <-ctx.Done():
					return
				case <-time.After(time.Second):
				}
				continue
			}
			s.extractionFailed(job, err)
			return
		}
		transportRetries = 0
		var status struct {
			RestartPending bool   `json:"restart_pending"`
			Status         string `json:"status"`
			Completed      int    `json:"completed_pages"`
			Total          int    `json:"total_pages"`
			Error          string `json:"error"`
		}
		err = json.NewDecoder(io.LimitReader(response.Body, 64<<10)).Decode(&status)
		response.Body.Close()
		if err != nil {
			s.extractionFailed(job, err)
			return
		}
		s.extractionMu.Lock()
		current, err = s.db.Extraction(job.Session, job.ID)
		if err != nil || current.Status == "paused" || current.Status == "canceled" {
			s.extractionMu.Unlock()
			return
		}
		current.Completed, current.Total = status.Completed, status.Total
		if status.Status == "paused" && status.RestartPending {
			response, resumeErr := s.extractionRequest(ctx, current, http.MethodPost, "/resume", nil)
			if resumeErr == nil {
				response.Body.Close()
				current.Status = "running"
				current.Error = ""
			} else {
				current.Status = "failed"
				current.Error = resumeErr.Error()
			}
			saveErr := s.db.SaveExtraction(&current)
			s.extractionMu.Unlock()
			if resumeErr != nil || saveErr != nil {
				return
			}
			continue
		}
		switch status.Status {
		case "completed":
			current.Status = "importing"
			current.ArtifactsReady = true
			err = s.db.SaveExtraction(&current)
			s.extractionMu.Unlock()
			if err == nil {
				err = s.importExtraction(ctx, current)
			}
			if err != nil && ctx.Err() == nil {
				s.extractionFailed(current, err)
			}
			return
		case "failed", "paused", "canceled":
			current.Status = status.Status
			current.Error = status.Error
		}
		err = s.db.SaveExtraction(&current)
		s.extractionMu.Unlock()
		if err != nil || status.Status == "failed" || status.Status == "paused" || status.Status == "canceled" {
			return
		}
		select {
		case <-ctx.Done():
			return
		case <-time.After(time.Second):
		}
	}
}

func (s *Server) extractionFailed(j db.ExtractionJob, cause error) {
	s.extractionMu.Lock()
	defer s.extractionMu.Unlock()
	saved, err := s.db.Extraction(j.Session, j.ID)
	if err != nil || saved.Status == "paused" || saved.Status == "canceled" || saved.Status == "completed" {
		return
	}
	saved.Status = "failed"
	saved.Error = cause.Error()
	_ = s.db.SaveExtraction(&saved)
}
func (s *Server) uploadExtraction(ctx context.Context, j db.ExtractionJob) error {
	attachments, err := s.conversationAttachments(ctx, j.Session)
	if err != nil {
		return err
	}
	if j.LinkedAttachment != nil {
		attachments = append(attachments, conversationAttachment{Attachment: *j.LinkedAttachment})
	}
	for _, item := range attachments {
		if item.Attachment.ID == j.Attachment {
			file, err := s.media.Open(item.Attachment)
			if err != nil {
				return err
			}
			defer file.Close()
			stat, err := file.Stat()
			if err != nil {
				return err
			}
			target := j.Endpoint + "/v1/jobs/" + url.PathEscape(j.ID) + "?language=" + url.QueryEscape(j.Language) + "&filename=" + url.QueryEscape(item.Attachment.Name)
			request, err := http.NewRequestWithContext(ctx, http.MethodPost, target, file)
			if err != nil {
				return err
			}
			request.ContentLength = stat.Size()
			request.Header.Set("X-Document-Owner", j.Owner)
			request.Header.Set("Content-Type", "application/pdf")
			client := &http.Client{Timeout: 2 * time.Minute}
			response, err := client.Do(request)
			if err != nil {
				return err
			}
			defer response.Body.Close()
			if response.StatusCode != 200 {
				raw, _ := io.ReadAll(io.LimitReader(response.Body, 1024))
				return fmt.Errorf("digitizer upload HTTP %d: %s", response.StatusCode, raw)
			}
			return nil
		}
	}
	return fmt.Errorf("extraction attachment is no longer available")
}

func (s *Server) importExtraction(ctx context.Context, j db.ExtractionJob) error {
	id := documentTextHash(j.Session + "/digitized/" + j.ID)[:32]
	if _, err := s.db.Source(j.Session, id, true); errors.Is(err, sql.ErrNoRows) {
		response, err := s.extractionRequest(ctx, j, http.MethodGet, "/document.zip", nil)
		if err != nil {
			return err
		}
		file, err := os.CreateTemp("", "sparktalk-digitized-*.zip")
		if err != nil {
			response.Body.Close()
			return err
		}
		defer os.Remove(file.Name())
		defer file.Close()
		size, err := io.Copy(file, io.LimitReader(response.Body, (2<<30)+1))
		response.Body.Close()
		if err != nil {
			return err
		}
		if size > 2<<30 {
			return fmt.Errorf("digitized bundle exceeds 2 GiB")
		}
		book, err := sourcebook.ParseDigitizedReader(file, size)
		if err != nil {
			return err
		}
		if book.Metadata["source_format"] != "digitized" {
			return fmt.Errorf("service returned an unrecognized digitized archive")
		}
		if book.Incomplete {
			return fmt.Errorf("extraction did not cover the complete source")
		}
		s.extractionMu.Lock()
		saved, e := s.db.Extraction(j.Session, j.ID)
		if e == nil && saved.Status == "importing" {
			e = s.db.SaveSource(id, j.Session, book, nil)
		}
		s.extractionMu.Unlock()
		if e != nil {
			return e
		}
	} else if err != nil {
		return err
	}
	s.extractionMu.Lock()
	defer s.extractionMu.Unlock()
	saved, err := s.db.Extraction(j.Session, j.ID)
	if err != nil {
		return err
	}
	if saved.Status != "importing" {
		return nil
	}
	saved.Source = id
	if saved.NextKind != "" {
		pipeline := ""
		if saved.NextKind == "translate" {
			pipeline = workflows.DocumentTermsVersion
		}
		run, err := s.startDocument(ctx, saved.Session, documentStart{Action: "start", Kind: saved.NextKind, Sources: []string{id}, Key: "extraction/" + saved.ID, Instructions: saved.Instructions, Effort: saved.Effort, Format: saved.Format, Pipeline: pipeline, RequestSpec: &workflows.DocumentRequestSpec{Origin: "user_turn", UserText: saved.Instructions, Hash: documentTextHash(saved.Instructions)}})
		if err != nil {
			return err
		}
		saved.DocumentRun = run.ID
	}
	saved.Status = "completed"
	saved.Error = ""
	return s.db.SaveExtraction(&saved)
}
