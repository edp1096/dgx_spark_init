package server

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"sync"
	"time"
)

// Public API jobs have no chat history. Random IDs are capabilities, so there
// is deliberately no endpoint listing other clients' jobs.
type externalQueue struct {
	callbacks sync.Map
	mu        sync.Mutex
	jobs      map[string]*externalJob
	pending   []*externalJob
	running   bool
}
type externalStatus struct {
	ID       string  `json:"id"`
	Kind     string  `json:"kind"`
	Status   string  `json:"status"`
	Stage    string  `json:"stage"`
	Progress int     `json:"progress"`
	Created  int64   `json:"created_at"`
	Elapsed  float64 `json:"elapsed_seconds"`
	ETA      *int    `json:"eta_seconds"`
	Result   string  `json:"result_url,omitempty"`
	Error    string  `json:"error,omitempty"`
}
type externalJob struct {
	externalStatus
	start, end   time.Time
	ctx          context.Context
	cancel       context.CancelFunc
	finish       func()
	input        json.RawMessage
	result, mime string
	run          externalRunner
	direct       chan directResult
}
type directResult struct {
	data []byte
	mime string
	err  error
}
type externalRunner func(context.Context, json.RawMessage, func(string, int)) ([]byte, string, error)

func apiError(w http.ResponseWriter, status int, message string) { modelAPIError(w, status, message) }

func (s *Server) registerExternal(mux *http.ServeMux) {
	post := func(path string, handler http.HandlerFunc) {
		mux.HandleFunc("/v1/"+path, func(w http.ResponseWriter, r *http.Request) {
			if r.Method != http.MethodPost {
				apiError(w, 405, "POST required")
				return
			}
			if r.Header.Get("X-SparkTalk-Proxy") != "" {
				apiError(w, 508, "proxy loop")
				return
			}
			w.Header().Set("Cache-Control", "no-store")
			handler(w, r)
		})
	}
	post("images/generations", s.v1Images)
	post("images/edits", s.v1Images)
	post("audio/speech", s.v1Speech)
	post("audio/transcriptions", s.v1Transcribe)
	for path, run := range map[string]externalRunner{"music/generations": s.apiMusic, "sfx/generations": s.apiSFX, "music/loops": s.apiLoop, "videos": s.apiVideo, "documents/translations": s.apiTranslate, "shorts/generations": s.apiShorts} {
		post(path, func(w http.ResponseWriter, r *http.Request) {
			limit := int64(128 << 10)
			if path == "music/loops" {
				limit = 48 << 20
			}
			if path == "documents/translations" {
				limit = 32 << 20
			}
			raw, err := io.ReadAll(http.MaxBytesReader(w, r.Body, limit))
			if err != nil {
				apiError(w, 413, "request too large")
				return
			}
			raw = bytes.TrimSpace(raw)
			if !json.Valid(raw) || raw[0] != '{' {
				apiError(w, 400, "JSON object required")
				return
			}
			if err := validateExternalInput(path, raw); err != nil {
				apiError(w, 400, err.Error())
				return
			}
			var opts struct {
				Stream json.RawMessage `json:"stream"`
			}
			if err := json.Unmarshal(raw, &opts); err != nil {
				apiError(w, 400, err.Error())
				return
			}
			var wait context.Context
			if opts.Stream != nil {
				if string(opts.Stream) != "false" {
					apiError(w, 400, "Only stream:false is supported. Omit stream for an asynchronous job.")
					return
				}
				var fields map[string]json.RawMessage
				if err := json.Unmarshal(raw, &fields); err != nil || fields["stream"] == nil {
					apiError(w, 400, "invalid stream field")
					return
				}
				delete(fields, "stream")
				raw, err = json.Marshal(fields)
				if err != nil {
					apiError(w, 400, err.Error())
					return
				}
				wait = r.Context()
			}
			s.enqueueExternal(w, path, raw, run, wait)
		})
	}
	mux.HandleFunc("/v1/jobs/", s.externalJobAPI)
}
func validateExternalInput(kind string, raw []byte) error {
	if kind == "sfx/generations" {
		_, err := parseSFXRequest(raw)
		return err
	}
	var in struct {
		Prompt, Brief, Audio, Text, File string
		Target                           string `json:"target_language"`
		Duration                         int    `json:"duration_seconds"`
	}
	if err := json.Unmarshal(raw, &in); err != nil {
		return err
	}
	switch kind {
	case "shorts/generations":
		if strings.TrimSpace(in.Brief) == "" || in.Duration != 0 && (in.Duration < 15 || in.Duration > 120) {
			return errors.New("brief required, duration_seconds must be 15–120")
		}
	case "music/loops":
		if in.Audio == "" {
			return errors.New("base64 audio required")
		}
	case "documents/translations":
		if strings.TrimSpace(in.Target) == "" || (strings.TrimSpace(in.Text) == "") == (in.File == "") {
			return errors.New("target_language and exactly one of text or file required")
		}
	default:
		if strings.TrimSpace(in.Prompt) == "" {
			return errors.New("prompt required")
		}
	}
	return nil
}

func (s *Server) enqueueExternal(w http.ResponseWriter, kind string, raw json.RawMessage, run externalRunner, wait context.Context) {
	q := &s.external
	q.mu.Lock()
	if q.jobs == nil {
		q.jobs = make(map[string]*externalJob)
	}
	// Keep a small retry window and cap queued uploads, including retained failures.
	retained := len(raw)
	for _, j := range q.jobs {
		retained += len(j.input)
	}
	if len(q.pending) >= 8 || retained > 128<<20 || len(q.jobs) >= 128 {
		q.mu.Unlock()
		apiError(w, 429, "작업 대기열이 가득 찼습니다")
		return
	}
	ctx, finish, err := s.tasks.Track(context.Background())
	if err != nil {
		q.mu.Unlock()
		apiError(w, 503, err.Error())
		return
	}
	ctx, cancel := context.WithCancel(ctx)
	var id [16]byte
	rand.Read(id[:])
	j := &externalJob{externalStatus: externalStatus{ID: hex.EncodeToString(id[:]), Kind: kind, Status: "queued", Stage: "대기 중", Created: time.Now().Unix()}, ctx: ctx, cancel: cancel, finish: finish, input: raw, run: run}
	if wait != nil {
		j.direct = make(chan directResult, 1)
	}
	q.jobs[j.ID] = j
	q.pending = append(q.pending, j)
	if !q.running {
		q.running = true
		go q.drain()
	}
	status := j.externalStatus
	q.mu.Unlock()
	if wait != nil {
		select {
		case <-wait.Done():
			q.mu.Lock()
			if j.end.IsZero() {
				q.cancelLocked(j)
			}
			q.mu.Unlock()
		case result := <-j.direct:
			if result.err != nil {
				apiError(w, 502, result.err.Error())
				return
			}
			setExternalFileHeaders(w, j.ID, result.mime)
			w.Header().Set("Content-Length", fmt.Sprint(len(result.data)))
			_, _ = w.Write(result.data)
		}
		return
	}
	w.Header().Set("Location", "/v1/jobs/"+j.ID)
	writeJSON(w, 202, status)
}

func (q *externalQueue) drain() {
	for {
		q.mu.Lock()
		if len(q.pending) == 0 {
			q.running = false
			q.mu.Unlock()
			return
		}
		j := q.pending[0]
		q.pending[0] = nil
		q.pending = q.pending[1:]
		j.start = time.Now()
		j.Status = "running"
		j.Stage = "준비 중"
		q.mu.Unlock()
		q.execute(j)
	}
}

func (q *externalQueue) execute(j *externalJob) {
	defer j.finish()
	defer j.cancel()
	progress := func(stage string, pct int) {
		q.mu.Lock()
		defer q.mu.Unlock()
		if j.Status != "running" {
			return
		}
		j.Stage = stage
		j.Progress = max(j.Progress, min(99, pct))
	}
	var b []byte
	var path, mime string
	var err error
	if j.ctx.Err() == nil {
		func() {
			defer func() {
				if recover() != nil {
					err = errors.New("작업 처리 중 내부 오류가 발생했습니다")
				}
			}()
			b, mime, err = j.run(j.ctx, j.input, progress)
		}()
		if err == nil && len(b) == 0 {
			err = errors.New("empty output")
		}
		if j.direct == nil && err == nil && j.ctx.Err() == nil {
			var f *os.File
			f, err = os.CreateTemp("", "sparktalk-result-*")
			if err == nil {
				path = f.Name()
				_, err = f.Write(b)
				if e := f.Close(); err == nil {
					err = e
				}
			}
		}
	}
	q.mu.Lock()
	defer q.mu.Unlock()
	j.end = time.Now()
	if j.direct != nil {
		delete(q.jobs, j.ID)
		if j.ctx.Err() != nil {
			err = j.ctx.Err()
		}
		j.direct <- directResult{b, mime, err}
		return
	}
	if j.ctx.Err() != nil || q.jobs[j.ID] != j {
		j.Status = "cancelled"
		j.Stage = "취소됨"
	} else if err != nil {
		j.Status = "failed"
		j.Stage = "실패"
		j.Error = string([]rune(err.Error())[:min(800, len([]rune(err.Error())))])
	} else {
		j.input = nil
		j.Status = "completed"
		j.Stage = "완료"
		j.Progress = 100
		j.result, j.mime = path, mime
		j.Result = "/v1/jobs/" + j.ID + "/content"
	}
	if j.result == "" && path != "" {
		os.Remove(path)
	}
	time.AfterFunc(time.Hour, func() { q.expire(j) })
}
func (q *externalQueue) expire(j *externalJob) {
	q.mu.Lock()
	defer q.mu.Unlock()
	if q.jobs[j.ID] != j {
		return
	}
	delete(q.jobs, j.ID)
	if j.result != "" {
		os.Remove(j.result)
	}
}
func (s *Server) externalJobAPI(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Cache-Control", "no-store")
	id, op, _ := strings.Cut(strings.TrimPrefix(r.URL.Path, "/v1/jobs/"), "/")
	q := &s.external
	q.mu.Lock()
	j := q.jobs[id]
	if j == nil || j.direct != nil {
		q.mu.Unlock()
		apiError(w, 404, "job not found")
		return
	}
	status := j.externalStatus
	if !j.start.IsZero() {
		end := j.end
		if end.IsZero() {
			end = time.Now()
		}
		status.Elapsed = end.Sub(j.start).Seconds()
		if status.Status == "running" && status.Progress >= 5 {
			eta := int(status.Elapsed * float64(100-status.Progress) / float64(status.Progress))
			if eta > 0 {
				status.ETA = &eta
			}
		}
	}
	switch {
	case op == "" && r.Method == "GET":
		q.mu.Unlock()
		writeJSON(w, 200, status)
	case (op == "cancel" && r.Method == "POST") || (op == "" && r.Method == "DELETE"):
		if !j.end.IsZero() {
			q.mu.Unlock()
			apiError(w, 409, "job already finished")
			return
		}
		q.cancelLocked(j)
		status = j.externalStatus
		q.mu.Unlock()
		writeJSON(w, 200, status)
	case op == "retry" && r.Method == "POST":
		input := j.input
		run := j.run
		q.mu.Unlock()
		if status.Status != "failed" && status.Status != "cancelled" {
			apiError(w, 409, "retry requires failed or cancelled job")
			return
		}
		s.enqueueExternal(w, status.Kind, input, run, nil)
	case op == "content" && (r.Method == "GET" || r.Method == "HEAD"):
		if status.Status != "completed" {
			q.mu.Unlock()
			apiError(w, 409, "result not ready")
			return
		}
		f, err := os.Open(j.result)
		mime := j.mime
		q.mu.Unlock()
		if err != nil {
			apiError(w, 410, "result expired")
			return
		}
		defer f.Close()
		setExternalFileHeaders(w, id, mime)
		http.ServeContent(w, r, id, j.end, f)
	default:
		q.mu.Unlock()
		apiError(w, 405, "unsupported job action")
	}
}

func (q *externalQueue) cleanup() {
	q.mu.Lock()
	defer q.mu.Unlock()
	for id, j := range q.jobs {
		if j.result != "" {
			os.Remove(j.result)
		}
		delete(q.jobs, id)
	}
}

func setExternalFileHeaders(w http.ResponseWriter, id, mime string) {
	ext := map[string]string{"audio/wav": "wav", "video/mp4": "mp4", "text/plain": "txt", "application/hwp+zip": "hwpx", "application/x-hwp": "hwp", "application/vnd.hancom.hwpx": "hwpx"}[strings.Split(mime, ";")[0]]
	if ext == "" {
		ext = "bin"
	}
	w.Header().Set("Content-Type", mime)
	w.Header().Set("Content-Disposition", fmt.Sprintf("attachment; filename=%q", id+"."+ext))
}
func (q *externalQueue) cancelLocked(j *externalJob) {
	j.cancel()
	j.Status = "cancelling"
	j.Stage = "취소 중"
	if j.start.IsZero() {
		for i, p := range q.pending {
			if p == j {
				q.pending = append(q.pending[:i], q.pending[i+1:]...)
				break
			}
		}
		j.Status = "cancelled"
		j.Stage = "취소됨"
		j.end = time.Now()
		j.finish()
		if j.direct != nil {
			delete(q.jobs, j.ID)
		} else {
			time.AfterFunc(time.Hour, func() { q.expire(j) })
		}
	}
}
