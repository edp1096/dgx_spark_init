package server

import "testing"

func TestFocusRetrieval(t *testing.T) {
	for _, tc := range []struct {
		text                  string
		collector, attachment bool
	}{
		{"오늘 날씨 알려줘", false, false},
		{"오늘 주요 뉴스를 검색해", false, false},
		{"파이썬 계산기 코드 작성해", false, false},
		{"이 동적 페이지를 수집해", true, false},
		{"Collector로 자바스크립트 페이지 확인해", true, false},
		{"첨부한 PDF 문서를 요약해", false, true},
		{"저장된 영상 attachment_read로 열어", false, true},
		{"web_collect와 attachment_read 둘 다 써", true, true},
	} {
		keep := map[string]bool{
			"web_search": true, "web_fetch": true, "web_collect": true,
			"attachment_read": true, "custom_tool": true,
		}
		focusRetrieval(tc.text, keep)
		if keep["web_collect"] != tc.collector || keep["attachment_read"] != tc.attachment {
			t.Errorf("%q: keep=%v", tc.text, keep)
		}
		if !keep["web_search"] || !keep["web_fetch"] || !keep["custom_tool"] {
			t.Errorf("%q: removed required tool: %v", tc.text, keep)
		}
	}
}
