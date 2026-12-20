package server

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"sparktalk/internal/llm"
)

func TestShortsQuotationRequests(t *testing.T) {
	for _, tc := range []struct {
		text string
		look bool
	}{
		{"성철스님 어록으로 쇼츠 만들어라", true},
		{"김수환 추기경 어록으로 쇼츠 만들어라", true},
		{"성철스님 어록을 검색해서 쇼츠 만들어라. 출처 표시는 화면에 없이", true},
		{"인생 명언으로 60초 영상 제작", true},
		{"다음 명언을 그대로 읽어 줘. “담 너머로 보이는 나무가 푸르다.”", false},
		{"명언 쇼츠를 만들자. 원문: 내가 직접 쓴 이 글을 읽어요.", false},
		{"60대 건강 쇼츠 만들어", false},
		{"명언 쇼츠의 자막 스타일만 바꿔", true},
		{"한글 맞춤법에 맞는 설명문으로 쇼츠 제작", false},
		{"Make a short with quotes by a poet", true},
	} {
		if got := needsQuoteSearch(tc.text); got != tc.look {
			t.Errorf("%q got %t", tc.text, got)
		}
	}
	if refreshQuoteSources("명언 쇼츠의 자막 스타일만 바꿔") {
		t.Error("a style revision should retain evidence")
	}
}

func TestShortsQuotesRequireExactBodyAndAttribution(t *testing.T) {
	const line = "비가 그치니 길이 다시 보인다."
	tpc := quoteTopic{Person: "한가람"}
	doc := quoteDocument{Title: "한가람 인터뷰", Host: "yna.co.kr", Text: "한가람의 말. “" + line + "”", URL: "https://yna.co.kr/story"}
	take := quoteSelection{Speaker: "한가람", Page: 1, Text: line}
	for _, tc := range []struct {
		label  string
		change func(*quoteDocument, *quoteSelection)
		ok     bool
	}{
		{"supported", func(*quoteDocument, *quoteSelection) {}, true},
		{"edited", func(_ *quoteDocument, x *quoteSelection) { x.Text = "비가 그치면 길이 다시 보인다." }, false},
		{"wrong person", func(_ *quoteDocument, x *quoteSelection) { x.Speaker = "다른인물" }, false},
		{"missing attribution", func(d *quoteDocument, _ *quoteSelection) { d.Title = "인터뷰"; d.Text = line }, false},
		{"wrong page", func(_ *quoteDocument, x *quoteSelection) { x.Page = 7 }, false},
		{"snippet only", func(d *quoteDocument, _ *quoteSelection) { d.Text = "원문에는 문장이 없었다." }, false},
		{"nested voice", func(d *quoteDocument, _ *quoteSelection) {
			d.Text = "다른 분은 이렇게 말했다. '" + line + "'"
		}, false},
		{"anonymous blog", func(d *quoteDocument, _ *quoteSelection) { d.Host = "yna.co.kr.example.invalid" }, false},
		{"tts directions", func(d *quoteDocument, x *quoteSelection) { x.Text = "[whisper] " + line; d.Text = x.Text }, false},
	} {
		d, x := doc, take
		tc.change(&d, &x)
		_, ok := acceptedQuote(tpc, x, []quoteDocument{d})
		if ok != tc.ok {
			t.Error(tc.label, ok)
		}
	}
}

type shortQuoteWebStub struct{ calls atomic.Int32 }

func (w *shortQuoteWebStub) Execute(ctx context.Context, name, arguments string) (string, error) {
	if name != "web_search" || strings.Contains(arguments, "내 부탁") || strings.Contains(arguments, "개인정보") {
		return "", fmt.Errorf("unexpected search")
	}
	w.calls.Add(1)
	return `{"results":[{"url":"https://www.yna.co.kr/article","title":"fake","snippet":"검색 요약에서 지어낸 거짓말입니다."}]}`, nil
}
func (w *shortQuoteWebStub) Resource(ctx context.Context, link string, limit int) ([]byte, string, string, error) {
	w.calls.Add(1)
	return []byte(`<!DOCTYPE html><html><head><meta charset="UTF-8"><title>한가람 작가 인터뷰</title></head><body><main>한가람은 다음과 같이 말했다. “비가 그치니 길이 다시 보인다.”</main></body></html>`), "text/html; charset=utf-8", link, nil
}

func TestShortsQuoteResearchDoesNotUseSearchSnippet(t *testing.T) {
	w := &shortQuoteWebStub{}
	var reject atomic.Bool
	model := httptest.NewServer(http.HandlerFunc(func(rw http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		if strings.Contains(string(b), "검색 요약에서 지어낸") {
			t.Error("snippet reached model")
		}
		switch {
		case strings.Contains(string(b), "Extract the requested quotation subject"):
			streamTestContent(rw, `{"person":"한가람","topic":"","count":1}`)
		case strings.Contains(string(b), "Check each candidate independently"):
			if reject.Load() {
				streamTestContent(rw, `{"valid":[false]}`)
			} else {
				streamTestContent(rw, `{"valid":[true]}`)
			}
		default:
			streamTestContent(rw, `{"quotes":[{"page":1,"text":"검색 요약에서 지어낸 거짓말입니다.","speaker":"한가람"},{"page":1,"text":"비가 그치니 길이 다시 보인다.","speaker":"한가람"}]}`)
		}
	}))
	defer model.Close()
	c := llm.New(model.URL, "test", "", "qwen3.8")
	stage := func(string) error { return nil }
	text := "한가람 어록으로 쇼츠 만들어라. 내 부탁 개인정보"
	q, err := researchQuotes(context.Background(), c, "test", w, text, 60, stage)
	if err != nil || len(q) != 1 || q[0].Text != "비가 그치니 길이 다시 보인다." || len(q[0].SHA256) != 64 || w.calls.Load() != 2 {
		t.Fatal(q, err, w.calls.Load())
	}
	reject.Store(true)
	if got, err := researchQuotes(context.Background(), c, "test", w, text, 60, stage); err == nil || len(got) != 0 {
		t.Fatal("failed attribution must stop generation", got, err)
	}
}

func TestShortsQuoteDisabledWebDoesNotCreateJob(t *testing.T) {
	var creates atomic.Int32
	_, reg := shortsToolTestServer(t, func(w http.ResponseWriter, r *http.Request) {
		if r.Method == "POST" {
			creates.Add(1)
		}
		io.WriteString(w, `{"status":"ok"}`)
	})
	for _, tc := range []struct{ tool, args string }{
		{"shorts_generate", `{"title":"명언","brief":"자동으로 지어낸 대본을 여기 넣어줘"}`},
		{"shorts_project", `{"action":"draft","brief":"대본을 원문으로 속여서 제출","verified_quotes":[{"text":"거짓 문장"}]}`},
	} {
		out, err := reg.handlers[tc.tool](context.Background(), llm.ToolCall{Function: llm.FunctionCall{Arguments: tc.args}}, []llm.Message{{Role: "user", Content: "성철 스님 어록으로 쇼츠 만들어 줘"}}, nil)
		if err != nil || creates.Load() != 0 || !strings.Contains(out.FinalContent, "웹 검색") {
			t.Fatal(tc.tool, err, creates.Load(), out.FinalContent)
		}
	}
}

func TestShortsQuotePublishLinksOnceOutsideVideo(t *testing.T) {
	const id = "abcdef0123456789abcdef0123456789"
	const link = "https://example.org/article?no=3&lang=ko"
	q := shortsQuote{Speaker: "한가람", Text: "비가 그치니 길이 다시 보인다.", URL: link, Title: "출처 문서"}
	job := shortsJob{ID: id, Title: "어록", SessionID: "session", Status: "completed", OutputReady: true, VerifiedQuotes: []shortsQuote{q, q}}
	s, _ := shortsToolTestServer(t, func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/files/final.mp4") {
			w.Header().Set("Content-Type", "video/mp4")
			w.Write(importTestVideo)
			return
		}
		json.NewEncoder(w).Encode(job)
	})
	before, _ := s.db.Messages("session")
	for i := 0; i < 2; i++ {
		out, err := s.shortsJobResult(context.Background(), job)
		if err != nil || strings.Contains(out.FinalContent, link) {
			t.Fatal("chat once", err, out.FinalContent)
		}
	}
	after, err := s.db.Messages("session")
	if err != nil || len(after) != len(before)+1 {
		t.Fatal(err, len(after))
	}
	m := after[len(after)-1]
	if len(m.Attachments) != 1 || strings.Count(m.Content, link) != 1 || !strings.Contains(m.Content, "어록 출처") || strings.Contains(m.Content, q.Text) {
		t.Fatal(m.Content)
	}
	if quoteSourceNote([]shortsQuote{{Title: "악성", URL: "javascript:alert(1)"}}) != "" {
		t.Error("non-web link")
	}
}

func TestQuoteTranslationRequiresFidelity(t *testing.T) {
	var approved atomic.Bool
	model := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		if strings.Contains(string(b), "Independently check fidelity") {
			streamTestContent(w, fmt.Sprintf(`{"faithful":%t}`, approved.Load()))
			return
		}
		streamTestContent(w, `{"translation":"비가 그치면 길이 다시 보입니다."}`)
	}))
	defer model.Close()
	c := llm.New(model.URL, "test", "", "qwen3.8")
	q := shortsQuote{Speaker: "한가람", Text: "When the rain stops the road becomes visible again.", URL: "https://un.org/test", SHA256: "hash"}
	if _, err := translateQuote(context.Background(), c, "test", q); err == nil {
		t.Fatal("unverified translation")
	}
	approved.Store(true)
	result, err := translateQuote(context.Background(), c, "test", q)
	if err != nil || result.Original != q.Text || result.Text == q.Text || result.SHA256 != q.SHA256 || !strings.Contains(quoteSourceNote([]shortsQuote{result}), "한국어 번역") {
		t.Fatal(result, err)
	}
}
