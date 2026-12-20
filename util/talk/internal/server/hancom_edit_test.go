package server

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
	"time"

	"sparktalk/internal/config"
	"sparktalk/internal/db"
	"sparktalk/internal/llm"
)

func TestHancomRoutes(t *testing.T) {
	for q, want := range map[string]string{
		"원본 서식 그대로 한국어로 번역해":     "translate",
		"양식을 유지해서 영어로 번역해 줘":     "translate",
		"원본 서식 그대로 번역하는 방법 알려줘":  "",
		"전체 번역해 줘":               "",
		"신청서의 빈칸을 채워 줘. 성명은 홍길동": "fill",
		"양식 채우지 마":               "",
		"누름틀 채우는 방법을 알려줘":        "",
	} {
		if got := hancomAction(q); got != want {
			t.Errorf("%q got %s want %s", q, got, want)
		}
	}
	items := []conversationAttachment{{Attachment: db.Attachment{ID: "x", Name: "a.hwp", MIME: "application/x-hwp"}, MessageID: 1, Origin: "user"}, {Attachment: db.Attachment{ID: "y", Name: "b.hwpx", MIME: "application/vnd.hancom.hwpx"}, MessageID: 1, Origin: "user"}}
	if _, err := hancomTarget(items, "둘 중 하나"); err == nil {
		t.Fatal("ambiguous file")
	}
	if a, err := hancomTarget(items, "b.hwpx만"); err != nil || a.ID != "y" {
		t.Fatal(a, err)
	}
}

func TestHancomModelGuard(t *testing.T) {
	for _, raw := range []string{`[{"id":"s1","text":"임의의값"}]`, `[{"id":"s2","text":"홍길동"}]`, `[{"id":"s1","text":"홍길동"},{"id":"s1","text":"홍길동"}]`, `[]`} {
		t.Run(raw, func(t *testing.T) {
			backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				b, _ := json.Marshal(raw)
				fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"content\":%s}}]}\n\ndata: [DONE]\n\n", b)
			}))
			defer backend.Close()
			op := "fill"
			if raw == "[]" {
				op = "translate"
			}
			if _, err := hancomBatch(context.Background(), llm.New(backend.URL, "model", ""), "model", "성명 홍길동", op, []hancomSegment{{ID: "s1", Name: "성명"}}); err == nil {
				t.Fatal("invalid response accepted")
			}
		})
	}
}

func TestLiveHancomEdit(t *testing.T) {
	url, endpoint, model := os.Getenv("SPARKTALK_DOCMS_TEST_URL"), os.Getenv("HANCOM_LLM_URL"), os.Getenv("HANCOM_MODEL")
	if url == "" || endpoint == "" || model == "" {
		t.Skip("requires DocMS and a local model")
	}
	for _, format := range []string{"hwp", "hwpx"} {
		for _, op := range []string{"fill", "translate"} {
			t.Run(format+"-"+op, func(t *testing.T) {
				s, _ := testImageServer(t)
				s.cfg.Extra.DocumentsEnabled = true
				s.cfg.Extra.DocumentsEndpoint = url
				q := "이 신청서의 빈칸을 채워줘. 성명은 홍길동, 부서는 연구소."
				table := `[["성명",""],["부서",""]]`
				if op == "translate" {
					q = "원본 서식을 유지해서 한국어로 번역해 줘."
					table = `[["Name","Price"],["Pencil","100"]]`
				}
				ctx, cancel := context.WithTimeout(context.Background(), 90*time.Second)
				defer cancel()
				result, err := s.executeDocumentGenerate(ctx, llm.ToolCall{Function: llm.FunctionCall{Arguments: fmt.Sprintf(`{"format":"%s","title":"Test","sections":[{"paragraphs":["Welcome to our office."],"table":%s}]}`, format, table)}})
				if err != nil {
					t.Fatal(err)
				}
				a := result.Attachments[0]
				items := []db.Message{{ID: 1, SessionID: "session", Role: "user", Content: q, Attachments: []db.Attachment{a}}}
				ctx = withRequestAttachments(ctx, "session", items)
				msgs, err := s.llmMessages(ctx, items, s.cfg)
				if err != nil {
					t.Fatal(err)
				}
				out, err := runCompletionLoopForSession(s, "session", ctx, llm.New(endpoint, model, ""), msgs, model, "none", "", config.ToolsConfig{Enabled: true, Selection: "adaptive", MaxRounds: 2}, true, func(string, any) error { return nil })
				if err != nil || len(out.Attachments) != 1 || out.Attachments[0].ID == a.ID {
					t.Fatal(err, out.Content)
				}
				doc, err := s.hancomRequest(ctx, out.Attachments[0], "inspect", "", nil)
				if err != nil {
					t.Fatal(err)
				}
				var values []string
				for _, v := range doc.Segments {
					values = append(values, v.Text)
				}
				text := strings.Join(values, " ")
				t.Log(text)
				if op == "fill" && (!strings.Contains(text, "홍길동") || !strings.Contains(text, "연구소")) || op == "translate" && (!strings.Contains(text, "100") || strings.Contains(text, "Welcome") || !strings.ContainsAny(text, "환영사무실연필가격")) {
					t.Fatal("wrong output")
				}
			})
		}
	}
}
