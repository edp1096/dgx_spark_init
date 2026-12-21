package server

import (
	"context"
	"fmt"
	"sort"
	"sparktalk/internal/db"
	"sparktalk/internal/embedding"
	"time"
)

func (s *Server) seriesDuplicate(ctx context.Context, t db.Topic, others []db.Topic) error {
	if len(others) == 0 {
		return nil
	}
	query := t.Title + " " + t.Brief
	texts := []string{query}
	for _, x := range others {
		if seriesKey(t.Title) == seriesKey(x.Title) || seriesKey(t.Brief) == seriesKey(x.Brief) {
			return fmt.Errorf("이미 등록된 소재 · %s", x.Title)
		}
		texts = append(texts, x.Title+" "+x.Brief)
	}
	cfg, _ := s.snapshot()
	if !cfg.Embedding.Enabled || cfg.Embedding.Endpoint == "" {
		return nil
	}
	ctx, cancel := context.WithTimeout(ctx, 90*time.Second)
	defer cancel()
	vectors, e := s.series.vectors.descriptions(ctx, cfg.Embedding.Endpoint, texts)
	if e != nil {
		return fmt.Errorf("소재 유사도 검사 실패 · 임베딩 연결 확인: %w", e)
	}
	candidates := texts[1:]
	score := func(x string) float64 { return rawCosine(vectors[query], vectors[x]) }
	sort.Slice(candidates, func(i, j int) bool { return score(candidates[i]) > score(candidates[j]) })
	candidates = candidates[:min(4, len(candidates))]
	logits, e := embedding.Rerank(ctx, cfg.Embedding.Endpoint, query, candidates)
	if e != nil {
		return fmt.Errorf("소재 재검토 실패: %w", e)
	}
	for i, x := range candidates {
		if score(x) > .95 || (score(x) > .86 && logits[i] > 3) {
			return fmt.Errorf("유사 소재 확인 필요 · %s", quoteMax(x, 60))
		}
	}
	return nil
}
