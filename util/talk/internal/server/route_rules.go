package server

import (
	"regexp"
	"strings"
)

var avoidWeb = regexp.MustCompile(`(?i)(?:웹|인터넷|web)\s*검색(?:을|은)?\s*(?:없이|금지|하지\s*마|쓰지\s*마)|(?:without|no)\s+(?:web |internet )?(?:search|browsing)|do not (?:browse|search the web)`)

var inlineTranslation = regexp.MustCompile(`(?i)^(?:다음 (?:문장|문단|글)을? (?:자연스럽게 )?(?:한국어로 |영어로 )?번역해(?:줘| 줘| 주세요|라)?|translate (?:this|the following)(?: sentence)?)[.:：\n ]+\S`)

func routeRules(text string) ([]string, bool) {
	text = strings.ToLower(strings.TrimSpace(text))
	switch strings.Trim(text, " !?.~。") {
	case "안녕", "안녕하세요", "반가워", "고마워", "감사합니다", "hello", "hi", "thanks", "你好", "bonjour":
		return nil, true
	}
	var groups []string
	for _, rule := range []struct {
		family string
		terms  []string
	}{
		{"web", []string{"뉴스", "날씨", "웹검색", "웹 검색", "검색해", "인터넷", "출처", "오늘의", "경기 결과", "환율", "최신", "news", "weather", "search the web", "web search", "검색해서", "기상", "天气", "新闻"}},
		{"history", []string{"지난 대화", "예전 대화", "이전 대화", "비교 대화", "채팅 기록", "지난번 대화", "previous chat", "conversation history"}},
		{"document", []string{"문서", "프레젠테이션", "발표 자료", "보고서", "파일로", "추출", "pdf", "docx", "xlsx", "epub", "pptx", "ocr", "document", "spreadsheet"}},
		{"code", []string{"프로젝트", "코드", "파이썬", "코딩", "소스 파일", "python", "source code", "project"}},
		{"media", []string{"이미지", "영상", "쇼츠", "음성", "음악", "작곡", "그려", "그림", "노래", "사진", "목소리", "더빙", "참조 구간", "나레이션", "video", "image", "shorts", "music", "voice", "tts"}},
		{"memory", []string{"기억해", "기억에서", "기억을", "저장된 기억", "remember", "forget"}},
		{"ssh", []string{"ssh", "등록 서버", "등록된 서버", "원격 서버", "서버에서", "서버 상태", "remote server"}},
		{"knowledge", []string{"지식", "라이브러리", "knowledge base"}},
		{"session", []string{"대화 제목", "채팅 제목", "세션 제목", "폴더로", "rename this chat"}},
		{"browser", []string{"브라우저", "탭 열", "browser"}},
	} {
		for _, term := range rule.terms {
			if strings.Contains(text, term) {
				groups = append(groups, rule.family)
				break
			}
		}
	}
	return groups, len(groups) > 0 || inlineTranslation.MatchString(text)
}
