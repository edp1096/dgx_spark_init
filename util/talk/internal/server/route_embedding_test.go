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
		if i == 1 && (p.Reason != "semantic" || !p.keep["conversation_search"]) {
			t.Fatal("no history route")
		}
		if i == 2 && (p.Reason != "semantic" || !p.keep["memory_manage"]) {
			t.Fatal("no memory route")
		}
		if i == 3 && p.keep != nil {
			t.Fatal("low confidence must keep original tools")
		}
	}
}
