package server

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"sync/atomic"
	"testing"
	"time"

	"sparktalk/internal/embedding"
	"sparktalk/internal/llm"
)

func TestRouteCacheAndFallback(t *testing.T) {
	var docs, queries atomic.Int32
	mock := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Task   string
			Inputs []embedding.Input
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
			return
		}
		if len(body.Inputs) > 2 {
			t.Error("batch exceeds local server limit")
			http.Error(w, "invalid", 400)
			return
		}
		if body.Task == "query" {
			queries.Add(1)
		} else {
			docs.Add(1)
		}
		out := embedding.Response{Profile: embedding.Profile, Dimensions: embedding.Dimensions}
		for i, x := range body.Inputs {
			v := make([]float32, embedding.Dimensions)
			if body.Task == "query" || x.Text == routeDescriptions["web"] {
				v[0] = 1
			} else {
				v[1] = 1
			}
			out.Data = append(out.Data, embedding.Segment{InputIndex: i, Vector: v, Text: x.Text})
		}
		json.NewEncoder(w).Encode(out)
	}))
	defer mock.Close()
	s := &Server{}
	s.cfg.Embedding.Enabled = true
	s.cfg.Embedding.Endpoint = mock.URL
	query := "어제 우승한 팀이 어디야?"
	v := make([]float32, embedding.Dimensions)
	v[0] = 1
	key := sha256.Sum256([]byte(mock.URL + "\x00" + query))
	s.retrieval.cache = map[[32]byte]queryEmbedding{key: {vector: v, expires: time.Now().Add(time.Minute)}}
	ctx := context.Background()
	for i := 0; i < 2; i++ {
		scores, err := s.routeScores(ctx, query, routeDescriptions)
		if err != nil || scores["web"] != 1 || scores["document"] != 0 {
			t.Fatal(err, scores)
		}
	}
	if queries.Load() != 0 || int(docs.Load()) != (len(routeDescriptions)+1)/2 {
		t.Fatal("cache miss", queries.Load(), docs.Load())
	}
	r := completionToolRegistry{definitions: []llm.Tool{testToolDefinition("web_search"), testToolDefinition("document_generate")}}
	m := []llm.Message{{Role: "user", Content: query}}
	if p := s.planTools(ctx, "adaptive", m, r, false); p.Reason != "semantic" || !p.keep["web_search"] || p.keep["document_generate"] {
		t.Fatal(p)
	}
	s.cfg.Embedding.Enabled = false
	if p := s.planTools(ctx, "adaptive", m, r, false); p.keep != nil {
		t.Fatal("disabled embedding must fall back")
	}
}

func TestRouteLiveLocal(t *testing.T) {
	if os.Getenv("SPARKTALK_ROUTE_LOCAL") != "1" {
		t.Skip("local embedding service required")
	}
	s := &Server{}
	s.cfg.Embedding.Enabled = true
	s.cfg.Embedding.Endpoint = "http://127.0.0.1:8701"
	r := completionToolRegistry{}
	for _, group := range routeFamilies {
		for _, name := range group {
			r.definitions = append(r.definitions, testToolDefinition(name))
		}
	}
	// Prime once without concurrent chat traffic. The online selector itself
	// must fall back rather than waiting when the service is busy.
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if _, err := s.routeScores(ctx, "선별 기능 검사", routeDescriptions); err != nil {
		t.Fatal(err)
	}
	for i, q := range []string{"옛날에 내가 말한 내용 찾아줘", "옛날에 내가 말한 내용 찾아줘", "내가 무엇을 좋아하는지 저장해 줘", "하늘은 왜 파란 거야?"} {
		p := s.planTools(context.Background(), "adaptive", []llm.Message{{Role: "user", Content: q}}, r, false)
		t.Log(i, p.Reason, p.Selected, p.ElapsedMS)
		if i == 1 && ((p.Reason != "semantic" && p.Reason != "hybrid") || !p.keep["conversation_search"]) {
			t.Fatal("no history route")
		}
		if i == 2 && ((p.Reason != "semantic" && p.Reason != "hybrid") || !p.keep["memory_manage"]) {
			t.Fatal("no memory route")
		}
		if i == 3 && p.Reason != "hybrid" && p.keep != nil {
			t.Fatal("low confidence must keep original tools")
		}
	}
}

func TestHybridRoute(t *testing.T) {
	var calls atomic.Int32
	var reply atomic.Value
	reply.Store(`{"scores":[10,0,-10,0,0,0,0,0,0,0]}`)
	mock := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/encode":
			var req struct {
				Task   string
				Inputs []embedding.Input
			}
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				t.Error(err)
				return
			}
			resp := embedding.Response{Profile: embedding.Profile, Dimensions: embedding.Dimensions}
			for i, in := range req.Inputs {
				v := make([]float32, embedding.Dimensions)
				if req.Task == "query" || in.Text == routeDescriptions["web"] || in.Text == routeDescriptions["media"] {
					v[0] = 1
				} else {
					v[1] = 1
				}
				resp.Data = append(resp.Data, embedding.Segment{InputIndex: i, Text: in.Text, Vector: v})
			}
			json.NewEncoder(w).Encode(resp)
		case "/rerank":
			calls.Add(1)
			var req struct {
				Query      string
				Candidates []string
			}
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil || req.Query == "" || len(req.Candidates) != len(routeDescriptions) {
				t.Errorf("bad rerank request: %v", err)
				return
			}
			for i, id := range routeScoreOrder {
				if req.Candidates[i] != routeDescriptions[id] {
					t.Errorf("candidate %s", id)
				}
			}
			w.Write([]byte(reply.Load().(string)))
		default:
			t.Error(r.URL.Path)
		}
	}))
	defer mock.Close()
	s := &Server{}
	s.cfg.Embedding.Enabled = true
	s.cfg.Embedding.Endpoint = mock.URL
	r := completionToolRegistry{definitions: []llm.Tool{testToolDefinition("web_search"), testToolDefinition("image_generate"), testToolDefinition("code_project")}}
	plan := func(mode, q string, preview bool) *routePlan {
		return s.planTools(context.Background(), mode, []llm.Message{{Role: "user", Content: q}}, r, preview)
	}
	const q = "파이썬 프로젝트 만들어 줘"
	// Equal cosine scores for media/web, opposing reranker logits. Explicit
	// code selection must survive even though both models rank it low.
	if p := plan("adaptive", q, false); p.Reason != "hybrid" || !p.keep["code_project"] || !p.keep["web_search"] || p.keep["image_generate"] {
		t.Fatal(p)
	}
	if p := plan("adaptive", "웹 검색 없이 파이썬 프로젝트 만들어 줘", false); p.keep["web_search"] || !p.keep["code_project"] {
		t.Fatal(p)
	}
	if p := plan("shadow", q, false); p.Reason != "hybrid" || p.apply(&r) {
		t.Fatal(p)
	}
	before := calls.Load()
	plan("rules", q, false)
	plan("full", q, false)
	plan("adaptive", q, true)
	s.cfg.Embedding.Enabled = false
	plan("adaptive", q, false)
	if calls.Load() != before {
		t.Fatal("unexpected rerank")
	}
	s.cfg.Embedding.Enabled = true
	for _, bad := range []string{`{"scores":[1]}`, `{"scores":[null,0,0,0,0,0,0,0,0,0]}`, `{"scores":[0,0,0,0,0,0,0,0,0,0]}`} {
		reply.Store(bad)
		if p := plan("adaptive", q, false); p.Reason != "rule" || !p.keep["code_project"] || p.keep["web_search"] {
			t.Fatal(p)
		}
		if p := plan("adaptive", "어제 우승한 팀이 어디야?", false); p.Reason != "ambiguous" || p.keep != nil {
			t.Fatal(p)
		}
	}
}

func TestHybridPreservesExplicitSources(t *testing.T) {
	for _, tc := range []struct {
		query, group string
		want         bool
	}{
		{"원격 장비에 접속해서 용량을 확인해 줘", "ssh", true},
		{"내 리눅스 머신 build03에 로그인해서 nvidia-smi 출력 좀 보여 줘.", "ssh", true},
		{"리눅스 머신의 로그인 절차를 설명해 줘", "ssh", false},
		{"내 자료실의 계약서와 지난 대화에서 말한 조건을 대조해 줘", "knowledge", true},
		{"내 자료실의 계약서와 지난 대화에서 말한 조건을 대조해 줘", "history", true},
		{"웹사이트 자료실을 만드는 법", "knowledge", false},
	} {
		groups, _ := routeRules(tc.query)
		got := false
		for _, key := range groups {
			if key == tc.group {
				got = true
			}
		}
		if got != tc.want {
			t.Errorf("%s: %v", tc.query, groups)
		}
	}
}
