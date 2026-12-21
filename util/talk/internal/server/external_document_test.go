package server

import (
	"archive/zip"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"unicode/utf8"

	"sparktalk/internal/config"
	"sparktalk/internal/llm"
)

func externalStreamContent(w http.ResponseWriter, content string) {
	chunk, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{"delta": map[string]string{"content": content}, "finish_reason": "stop"}}})
	w.Header().Set("Content-Type", "text/event-stream")
	fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n\n", chunk)
}

func externalModelRequest(t *testing.T, r *http.Request) (string, string) {
	t.Helper()
	var body struct {
		Messages []struct {
			Role    string `json:"role"`
			Content string `json:"content"`
		} `json:"messages"`
	}
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		t.Error(err)
		return "", ""
	}
	if len(body.Messages) != 2 || body.Messages[1].Role != "user" {
		t.Errorf("unexpected model messages: %+v", body.Messages)
		return "", ""
	}
	var payload struct {
		Target string `json:"target_language"`
		Text   string `json:"text"`
	}
	if err := json.Unmarshal([]byte(body.Messages[1].Content), &payload); err != nil {
		t.Error(err)
		return "", ""
	}
	return payload.Target, payload.Text
}

func TestExternalTranslateTextAndFile(t *testing.T) {
	var targets, texts []string
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		target, text := externalModelRequest(t, r)
		targets = append(targets, target)
		texts = append(texts, text)
		externalStreamContent(w, "번역:"+text)
	}))
	defer backend.Close()
	s := &Server{cfg: config.Config{Model: config.ModelConfig{Endpoint: backend.URL, DefaultModel: "test-model"}}, llm: llm.New(backend.URL, "test-model", "")}
	raw := json.RawMessage(`{"text":"Hello world","target_language":"한국어"}`)
	var stages []string
	var percent []int
	out, mime, err := s.apiTranslate(context.Background(), raw, func(stage string, value int) {
		stages = append(stages, stage)
		percent = append(percent, value)
	})
	if err != nil || string(out) != "번역:Hello world" || mime != externalTextMIME {
		t.Fatalf("text translation: %q %q %v", out, mime, err)
	}
	if len(stages) == 0 || stages[len(stages)-1] != "done" || percent[len(percent)-1] != 100 {
		t.Fatalf("progress not completed: %v %v", stages, percent)
	}
	for i := 1; i < len(percent); i++ {
		if percent[i] < percent[i-1] {
			t.Fatalf("progress went backwards: %v", percent)
		}
	}

	raw, _ = json.Marshal(map[string]string{"file": base64.StdEncoding.EncodeToString([]byte("File body")), "filename": "note.txt"})
	out, mime, err = s.apiTranslate(context.Background(), raw, nil)
	if err != nil || string(out) != "번역:File body" || mime != externalTextMIME {
		t.Fatalf("file translation: %q %q %v", out, mime, err)
	}
	if len(targets) != 2 || targets[0] != "한국어" || targets[1] != "한국어" || texts[1] != "File body" {
		t.Fatalf("unexpected model payloads: targets=%v texts=%v", targets, texts)
	}
	if s.db != nil || s.media != nil {
		t.Fatal("sessionless translation must not require database or media storage")
	}
}

func TestExternalTranslateLongTextChunking(t *testing.T) {
	var calls int
	var chunks []string
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		target, text := externalModelRequest(t, r)
		if target != "English" {
			t.Errorf("target lost: %q", target)
		}
		calls++
		chunks = append(chunks, text)
		externalStreamContent(w, "["+text+"]")
	}))
	defer backend.Close()
	s := &Server{cfg: config.Config{Model: config.ModelConfig{Endpoint: backend.URL, DefaultModel: "test-model"}}, llm: llm.New(backend.URL, "test-model", "")}

	var source strings.Builder
	for i := 0; i < 120; i++ {
		fmt.Fprintf(&source, "MARKER_%03d This is a complete sentence for translation.\n\n", i)
	}
	body := source.String()
	if utf8.RuneCountInString(body) <= externalTranslateChunkRunes {
		t.Fatal("fixture is not long enough")
	}
	raw, _ := json.Marshal(map[string]string{"text": "  " + body + "\n", "target_language": "English"})
	var progress []int
	out, mime, err := s.apiTranslate(context.Background(), raw, func(stage string, value int) {
		if stage == "translate" {
			progress = append(progress, value)
		}
	})
	if err != nil || mime != externalTextMIME {
		t.Fatalf("long translation failed: %q %v", mime, err)
	}
	if calls < 2 || len(chunks) != calls {
		t.Fatalf("text was not chunked: calls=%d", calls)
	}
	for i, chunk := range chunks {
		if count := utf8.RuneCountInString(chunk); count > externalTranslateChunkRunes {
			t.Fatalf("chunk %d has %d runes", i, count)
		}
		if strings.TrimSpace(chunk) == "" {
			t.Fatalf("empty chunk %d", i)
		}
	}
	text := string(out)
	if !strings.HasPrefix(text, "  ") || !strings.HasSuffix(text, "\n") {
		t.Fatalf("outer whitespace lost: %q ... %q", text[:4], text[len(text)-4:])
	}
	for i := 0; i < 120; i++ {
		marker := fmt.Sprintf("MARKER_%03d", i)
		if !strings.Contains(text, marker) {
			t.Fatalf("missing %s", marker)
		}
	}
	if strings.Count(text, "\n") != strings.Count("  "+body+"\n", "\n") {
		t.Fatalf("newlines changed: got %d want %d", strings.Count(text, "\n"), strings.Count("  "+body+"\n", "\n"))
	}
	if len(progress) != calls+1 || progress[0] != 0 || progress[len(progress)-1] != 100 {
		t.Fatalf("unexpected progress: %v calls=%d", progress, calls)
	}

	// Cancellation is checked before any model call.
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, _, err = s.apiTranslate(ctx, raw, nil); err == nil {
		t.Fatal("cancelled translation accepted")
	}
}

func TestExternalTranslateRejectsInvalidInput(t *testing.T) {
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		t.Error("invalid input reached model")
	}))
	defer backend.Close()
	s := &Server{cfg: config.Config{Model: config.ModelConfig{Endpoint: backend.URL, DefaultModel: "test-model"}}, llm: llm.New(backend.URL, "test-model", "")}
	hwp := append([]byte{0xd0, 0xcf, 0x11, 0xe0, 0xa1, 0xb1, 0x1a, 0xe1}, []byte("not a real hwp")...)
	checks := []string{
		``, `{`, `{}`, `[]`, `{"text":""}`, `{"text":"   "}`,
		`{"text":"a","file":"YQ==","filename":"x.txt"}`,
		`{"text":"a","unknown":1}`, `{"text":"a","text":"b"}`, `{"text":5}`, `{"text":"a","target_language":"bad\nlang"}`,
		`{"file":"","filename":"x.txt"}`, `{"file":"%%%","filename":"x.txt"}`,
		`{"file":"YQ==","filename":"x.pdf"}`,
		`{"file":"` + base64.StdEncoding.EncodeToString([]byte{0xff, 0xfe}) + `","filename":"x.txt"}`,
		`{"file":"` + base64.StdEncoding.EncodeToString(hwp) + `","filename":"x.hwp"}`,
	}
	for _, raw := range checks {
		if out, mime, err := s.apiTranslate(context.Background(), json.RawMessage(raw), nil); err == nil || out != nil || mime != "" {
			t.Errorf("invalid input accepted %q: %q %q %v", raw, out, mime, err)
		}
	}

	// A valid HWP requires the document service.
	validHWP := append([]byte{0xd0, 0xcf, 0x11, 0xe0, 0xa1, 0xb1, 0x1a, 0xe1}, []byte("HWP Document File\x00payload")...)
	raw, _ := json.Marshal(map[string]string{"file": base64.StdEncoding.EncodeToString(validHWP), "filename": "x.hwp"})
	if _, _, err := s.apiTranslate(context.Background(), raw, nil); err == nil {
		t.Fatal("disabled Hancom service accepted")
	}
}

func externalHWPXFixture(t *testing.T) []byte {
	t.Helper()
	var archive bytes.Buffer
	zw := zip.NewWriter(&archive)
	part, err := zw.Create("Contents/section0.xml")
	if err != nil {
		t.Fatal(err)
	}
	if _, err = part.Write([]byte("<p>Hello world</p>")); err != nil {
		t.Fatal(err)
	}
	if err = zw.Close(); err != nil {
		t.Fatal(err)
	}
	return archive.Bytes()
}

func TestExternalTranslateHancomDocuments(t *testing.T) {
	hwp := append([]byte{0xd0, 0xcf, 0x11, 0xe0, 0xa1, 0xb1, 0x1a, 0xe1}, []byte("HWP Document File\x00payload")...)
	for _, tc := range []struct {
		format, filename, mime string
		data                   []byte
	}{
		{"hwp", "sample.hwp", "application/x-hwp", hwp},
		{"hwpx", "sample.hwpx", "application/vnd.hancom.hwpx", externalHWPXFixture(t)},
	} {
		t.Run(tc.format, func(t *testing.T) {
			var actions []string
			doc := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path != "/v1/documents/edit" || r.Method != http.MethodPost {
					t.Errorf("unexpected document route: %s %s", r.Method, r.URL.Path)
				}
				var request struct {
					Format, Action, Revision, Data string
					Edits                          []hancomEdit
				}
				if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
					t.Error(err)
					return
				}
				actions = append(actions, request.Action)
				if request.Format != tc.format {
					t.Errorf("format=%q", request.Format)
				}
				incoming, err := base64.StdEncoding.DecodeString(request.Data)
				if err != nil || !bytes.Equal(incoming, tc.data) {
					t.Error("document bytes changed")
				}
				switch request.Action {
				case "inspect":
					if request.Revision != "" || len(request.Edits) != 0 {
						t.Error("inspect carried edit fields")
					}
					json.NewEncoder(w).Encode(map[string]any{
						"revision": "rev-1",
						"segments": []map[string]any{
							{"id": "s1", "text": "Hello world"},
							{"id": "s2", "text": "123"},
							{"id": "s3", "text": "   "},
							{"id": "s4", "text": "Locked", "locked": true},
						},
					})
				case "translate":
					if request.Revision != "rev-1" {
						t.Errorf("revision=%q", request.Revision)
					}
					if len(request.Edits) != 2 {
						t.Fatalf("edits=%+v", request.Edits)
					}
					byID := map[string]hancomEdit{}
					for _, edit := range request.Edits {
						byID[edit.ID] = edit
					}
					if byID["s1"].Expected != "Hello world" || byID["s1"].Text != "번역:Hello world" || byID["s2"].Expected != "123" || byID["s2"].Text != "123" {
						t.Errorf("wrong edits: %+v", request.Edits)
					}
					json.NewEncoder(w).Encode(map[string]any{
						"revision": "rev-2", "changed": 1, "locked": 1, "page_count": 1, "text": "번역:Hello world 123",
						"files": []map[string]string{{"name": "document." + tc.format, "mime": tc.mime, "data": base64.StdEncoding.EncodeToString(tc.data)}},
					})
				default:
					t.Errorf("unexpected action %q", request.Action)
				}
			}))
			defer doc.Close()
			model := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var body struct {
					Messages []struct {
						Content string `json:"content"`
					} `json:"messages"`
				}
				if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
					t.Error(err)
					return
				}
				user := body.Messages[len(body.Messages)-1].Content
				if !strings.Contains(user, "Translate every supplied document segment into 한국어") || !strings.Contains(user, "Hello world") {
					t.Errorf("Hancom request lost target or segments: %s", user)
				}
				externalStreamContent(w, `[{"id":"s1","text":"번역:Hello world"}]`)
			}))
			defer model.Close()
			s := &Server{
				cfg: config.Config{
					Model: config.ModelConfig{Endpoint: model.URL, DefaultModel: "test-model"},
					Extra: config.ExtraConfig{DocumentsEnabled: true, DocumentsEndpoint: doc.URL},
				},
				llm: llm.New(model.URL, "test-model", ""),
			}
			raw, _ := json.Marshal(map[string]string{
				"file": base64.StdEncoding.EncodeToString(tc.data), "filename": tc.filename, "target_language": "한국어",
			})
			var progress []int
			out, mime, err := s.apiTranslate(context.Background(), raw, func(stage string, value int) {
				if stage == "translate" {
					progress = append(progress, value)
				}
			})
			if err != nil || mime != tc.mime || !bytes.Equal(out, tc.data) {
				t.Fatalf("Hancom translation: mime=%q err=%v bytes=%d", mime, err, len(out))
			}
			if len(actions) != 2 || actions[0] != "inspect" || actions[1] != "translate" {
				t.Fatalf("actions=%v", actions)
			}
			if len(progress) != 2 || progress[0] != 0 || progress[1] != 100 {
				t.Fatalf("progress=%v", progress)
			}
		})
	}
}
