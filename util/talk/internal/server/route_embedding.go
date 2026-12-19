package server

import (
	"context"
	"crypto/sha256"
	"errors"
	"math"
	"strings"
	"sync"
	"time"

	"sparktalk/internal/embedding"
)

// One immutable description set per server. Rebuild when endpoint, profile
// or descriptions change. Never start a service or evict another workload.
type routeEmbeddingCache struct {
	mu                sync.Mutex
	endpoint, profile string
	vectors           map[string][]float32
	warming           chan struct{}
}

func (c *routeEmbeddingCache) descriptions(ctx context.Context, endpoint string, texts []string) (map[string][]float32, error) {
	for {
		c.mu.Lock()
		vectors := make(map[string][]float32, len(texts))
		var missing []string
		for _, text := range texts {
			if c.endpoint == endpoint && c.profile == embedding.Profile && c.vectors[text] != nil {
				vectors[text] = c.vectors[text]
			} else {
				missing = append(missing, text)
			}
		}
		if len(missing) == 0 {
			c.mu.Unlock()
			return vectors, nil
		}
		if wait := c.warming; wait != nil {
			c.mu.Unlock()
			select {
			case <-wait:
				continue
			case <-ctx.Done():
				return nil, ctx.Err()
			}
		}
		c.warming = make(chan struct{})
		c.mu.Unlock()
		inputs := make([]embedding.Input, len(missing))
		for i, text := range missing {
			inputs[i].Text = text
		}
		// The local embedding service accepts at most two inputs per request.
		var err error
		for offset := 0; offset < len(inputs); offset += 2 {
			var resp embedding.Response
			resp, err = embedding.Encode(ctx, endpoint, "document", inputs[offset:min(offset+2, len(inputs))])
			if err != nil {
				break
			}
			for _, segment := range resp.Data {
				if segment.Segment == 0 {
					vectors[missing[offset+segment.InputIndex]] = segment.Vector
				}
			}
		}
		if err == nil && len(vectors) != len(texts) {
			err = errors.New("incomplete tool description embeddings")
		}
		c.mu.Lock()
		// Keep completed batches even when the first turn runs out of time.
		if len(vectors) > 0 {
			c.endpoint, c.profile, c.vectors = endpoint, embedding.Profile, vectors
		}
		close(c.warming)
		c.warming = nil
		c.mu.Unlock()
		return vectors, err
	}
}

func (s *Server) routeQueryVector(ctx context.Context, endpoint, query string) ([]float32, error) {
	key := sha256.Sum256([]byte(endpoint + "\x00" + query))
	s.retrievalMu.Lock()
	entry, ok := s.retrieval.cache[key]
	s.retrievalMu.Unlock()
	if ok && time.Now().Before(entry.expires) {
		return entry.vector, nil
	}
	resp, err := embedding.Encode(ctx, endpoint, "query", []embedding.Input{{Text: query}})
	if err != nil {
		return nil, err
	}
	return resp.Data[0].Vector, nil
}

func rawCosine(a, b []float32) float64 {
	if len(a) == 0 || len(a) != len(b) {
		return 0
	}
	var dot, normA, normB float64
	for i := range a {
		x, y := float64(a[i]), float64(b[i])
		dot += x * y
		normA += x * x
		normB += y * y
	}
	denom := math.Sqrt(normA * normB)
	if denom == 0 || math.IsNaN(denom) || math.IsInf(denom, 0) {
		return 0
	}
	return dot / denom
}

func (s *Server) routeScores(ctx context.Context, query string, descriptions map[string]string) (map[string]float64, error) {
	scores := make(map[string]float64, len(descriptions))
	if len(descriptions) == 0 {
		return scores, nil
	}
	cfg, _ := s.snapshot()
	endpoint := cfg.Embedding.Endpoint
	if !cfg.Embedding.Enabled || strings.TrimSpace(endpoint) == "" || !cfg.SemanticSearchEnabled() {
		return nil, errors.New("embedding endpoint is unavailable")
	}
	if strings.TrimSpace(query) == "" {
		for id := range descriptions {
			scores[id] = 0
		}
		return scores, nil
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	queryVector, err := s.routeQueryVector(ctx, endpoint, semanticQueryExcerpt(query))
	if err != nil {
		return nil, err
	}

	texts := make([]string, 0, len(descriptions))
	for _, text := range descriptions {
		texts = append(texts, text)
	}
	vectors, err := s.retrieval.routeEmbedding.descriptions(ctx, endpoint, texts)
	if err != nil {
		return nil, err
	}
	for group, text := range descriptions {
		scores[group] = rawCosine(queryVector, vectors[text])
	}
	return scores, nil
}
