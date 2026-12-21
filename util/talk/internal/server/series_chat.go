package server

import (
	"context"
	"fmt"
	"net/http"
	"regexp"
	"sparktalk/internal/db"
	"strconv"
	"strings"
)

var seriesClock = regexp.MustCompile(`(오전|오후)?\s*([0-9]{1,2})(?:시|:)(?:\s*([0-9]{1,2})분?)?`)
var seriesCount = regexp.MustCompile(`([0-9]+)\s*(?:편|개(?:[^월]|$))`)

var seriesSequential = regexp.MustCompile(`순차|순서대로|등록\s*순|앞에서부터|차례대로|랜덤\s*말고`)
var seriesMonth = regexp.MustCompile(`(?:한\s*달|1\s*달|1\s*개월|30\s*일)\s*치`)
var seriesWeek = regexp.MustCompile(`(?:일주일|한\s*주|1\s*주|7\s*일)\s*치`)

func seriesIntent(q string) bool {
	if strings.Contains(q, "쇼츠") && (seriesMonth.MatchString(q) || seriesWeek.MatchString(q)) {
		return true
	}
	return strings.Contains(q, "쇼츠 프로젝트") || strings.Contains(q, "쇼츠 시리즈") || strings.Contains(q, "마음, 좋은 생각") || (strings.Contains(q, "마지막 예약") && (strings.Contains(q, "쇼츠") || strings.Contains(q, "유튜브"))) || (strings.Contains(q, "쇼츠") && (strings.Contains(q, "연속 예약") || strings.Contains(q, "미사용") || strings.Contains(q, "남은 소재") || strings.Contains(q, "사용하지 않은")))
}
func (s *Server) seriesChat(q string, emit eventEmitter) (completionResult, error) {
	if err := s.seriesInit(); err != nil {
		return completionResult{}, err
	}
	projects, e := s.db.SeriesList()
	if e != nil {
		return completionResult{}, e
	}
	p := projects[0]
	for _, v := range projects {
		if strings.Contains(q, v.Name) {
			p = v
			break
		}
	}
	ts, e := s.db.SeriesTopics(p.ID)
	if e != nil {
		return completionResult{}, e
	}
	counts := map[string]int{}
	for _, t := range ts {
		counts[t.Status]++
	}
	clock := "09:00"
	if c := seriesClock.FindStringSubmatch(q); c != nil {
		h, _ := strconv.Atoi(c[2])
		m, _ := strconv.Atoi(c[3])
		if c[1] != "" {
			h %= 12
			if c[1] == "오후" {
				h += 12
			}
		}
		if h < 24 && m < 60 {
			clock = fmt.Sprintf("%02d:%02d", h, m)
		}
	}
	count := 1
	if c := seriesCount.FindStringSubmatch(q); c != nil {
		count, _ = strconv.Atoi(c[1])
	}
	mode := "view"
	if strings.Contains(q, "예약") {
		mode = "schedule"
		if !seriesCount.MatchString(q) {
			count = seriesBatchLimit
		}
	} else if strings.Contains(q, "만들") || strings.Contains(q, "제작") {
		mode = "produce"
	}
	if !seriesCount.MatchString(q) {
		if seriesMonth.MatchString(q) {
			count = seriesBatchLimit
		} else if seriesWeek.MatchString(q) {
			count = 7
		}
	}
	audience, tone := seriesFacets(q)
	if e = emit("shorts_series", map[string]any{"audience": audience, "tone": tone, "sequential": mode == "produce" && seriesSequential.MatchString(q), "clock": clock, "project": p.ID, "mode": mode, "count": min(count, seriesBatchLimit), "excludeQuotes": strings.Contains(q, "명언 제외") || strings.Contains(q, "어록 제외")}); e != nil {
		return completionResult{}, e
	}
	text := fmt.Sprintf("%s · 미사용 %d편, 검토 대기 %d편, 예약 %d편, 게시 %d편입니다. 프로젝트 화면에서 대상과 일정을 확인하세요.", p.Name, counts["unused"], counts["ready"], counts["scheduled"], counts["published"])
	return completionResult{Content: text}, emit("delta", map[string]string{"delta": text})
}
func (s *Server) seriesSearch(ctx context.Context, w http.ResponseWriter, p int64, q string) {
	projects, e := s.db.SeriesList()
	if e != nil {
		http.Error(w, e.Error(), 500)
		return
	}
	for _, v := range projects {
		if v.ID == p {
			hits, e := s.hybridKnowledge(ctx, q, v.Collection, 50)
			if e != nil {
				http.Error(w, e.Error(), 500)
				return
			}
			topics, e := s.db.SeriesTopics(p)
			if e != nil {
				http.Error(w, e.Error(), 500)
				return
			}
			byDoc := map[string]db.Topic{}
			for _, t := range topics {
				byDoc[t.Document] = t
			}
			ids := []int64{}
			for _, hit := range hits {
				if t, ok := byDoc[hit.DocumentID]; ok {
					ids = append(ids, t.ID)
				}
			}
			writeJSON(w, 200, ids)
			return
		}
	}
	http.Error(w, "프로젝트 없음", 404)
}

func seriesFacets(q string) (string, string) {
	var a, t string
	for _, v := range []string{"청소년", "청년", "중년", "장년", "노년", "세대 공통"} {
		if strings.Contains(q, v) {
			a = v
			break
		}
	}
	if strings.Contains(q, "젊은이") || strings.Contains(q, "청춘") {
		a = "청년"
	}
	if strings.Contains(q, "어르신") {
		a = "노년"
	}
	for _, v := range []string{"조용한 위로", "힘찬 응원", "희망과 재출발", "공감과 동행", "감사와 기쁨", "성찰과 지혜"} {
		if strings.Contains(q, v) || strings.Contains(q, strings.Fields(v)[1]) {
			t = v
			break
		}
	}
	if t == "" && strings.Contains(q, "희망") {
		t = "희망과 재출발"
	}
	return a, t
}
