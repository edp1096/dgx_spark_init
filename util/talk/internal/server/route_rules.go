package server

import (
	"regexp"
	"slices"
	"strings"
)

var avoidWeb = regexp.MustCompile(`(?i)(?:(?:웹|인터넷|web)\s*검색|웹|인터넷|(?:^|[\s,])검색)(?:을|은|를|는)?\s*(?:절대\s*)?(?:없이|(?:사용\s*)?금지|(?:하|쓰|사용하|이용하)지\s*(?:마|말|않도록))|(?:without|no)\s+(?:web |internet )?(?:search|browsing)|(?:do not|don['’]t) (?:browse|search the web)`)

var remoteMachineLogin = regexp.MustCompile(`(?:리눅스|원격)\s*(?:머신|호스트|장비|서버).{0,40}(?:로그인|접속)\s*(?:해|하|후)`)
var personalLibrary = regexp.MustCompile(`(?:내|개인|사내)\s*자료실|자료실에\s*(?:등록|저장|색인)`)
var historyLookup = regexp.MustCompile(`(?:지난번|예전|이전|어제|지난주).{0,30}(?:대화|채팅).{0,12}(?:찾|검색|불러|읽|참고)`)
var routeContinuation = regexp.MustCompile(`(?i)^(?:그대로|이어서|계속|마저|그렇게|나머지|continue|resume|go on)(?:[ .!?~]|해|하|번역|진행|$)|(?:계속|이어서|마저)\s*(?:번역|작업|진행|해)`)

var inlineTranslation = regexp.MustCompile(`(?i)^(?:다음 (?:문장|문단|글)을? (?:자연스럽게 )?(?:한국어로 |영어로 )?번역해(?:줘| 줘| 주세요|라)?|translate (?:this|the following)(?: sentence)?)[.:：\n ]+\S`)

func routeRules(text string) ([]string, bool) {
	text = strings.ToLower(strings.TrimSpace(text))
	switch strings.Trim(text, " !?.~。") {
	case "안녕", "안녕하세요", "반가워", "고마워", "감사합니다", "hello", "hi", "thanks", "你好", "bonjour":
		return nil, true
	}
	var groups []string
	if remoteMachineLogin.MatchString(text) {
		groups = append(groups, "ssh")
	}
	if personalLibrary.MatchString(text) {
		groups = append(groups, "knowledge")
	}
	if historyLookup.MatchString(text) {
		groups = append(groups, "history")
	}
	for _, rule := range []struct {
		family string
		terms  []string
	}{
		{"web", []string{"뉴스", "날씨", "웹에서", "온라인에서", "웹검색", "웹 검색", "검색해", "인터넷", "출처", "오늘의", "경기 결과", "환율", "최신", "news", "weather", "search the web", "web search", "검색해서", "기상", "天气", "新闻"}},
		{"history", []string{"지난 대화", "예전 대화", "이전 대화", "비교 대화", "채팅 기록", "지난번 대화", "previous chat", "conversation history"}},
		{"document", []string{"문서", "프레젠테이션", "발표 자료", "보고서", "워드로", "워드 파일", "엑셀", "파워포인트", "스프레드시트", "파일로", "추출", "pdf", "docx", "xlsx", "epub", "pptx", "ocr", "document", "spreadsheet", "word file", "excel", "powerpoint"}},
		{"code", []string{"프로젝트", "코드", "파이썬", "코딩", "데스크톱 앱", "데스크탑 앱", "웹 앱", "웹앱", "html", "소스 파일", "python", "source code", "project"}},
		{"media", []string{"효과음", "타격음", "환경음", "발걸음", "총성", "빗소리", "sfx", "sound effect", "foley", "이미지", "영상", "쇼츠", "음성", "음악", "루핑", "루프", "크로스페이드", "이음매", "bgm", "music loop", "crossfade", "작곡", "그려", "그림", "노래", "사진", "목소리", "더빙", "참조 구간", "나레이션", "video", "image", "shorts", "music", "voice", "tts"}},
		{"memory", []string{"기억해", "기억에서", "기억을", "저장된 기억", "remember", "forget"}},
		{"ssh", []string{"ssh", "등록 서버", "등록된 서버", "원격 서버", "서버에서", "서버 상태", "remote server"}},
		{"knowledge", []string{"지식", "라이브러리", "knowledge base"}},
		{"session", []string{"방제 리네임", "방제 변경", "방제 바꿔", "채팅방 이름", "방 제목", "대화방 제목", "대화 제목", "채팅 제목", "세션 제목", "폴더로", "폴더에", "rename this chat"}},
		{"browser", []string{"브라우저", "탭 열", "browser"}},
	} {
		for _, term := range rule.terms {
			if strings.Contains(text, term) {
				groups = append(groups, rule.family)
				break
			}
		}
	}
	if folderMovePhrase.MatchString(text) && !slices.Contains(groups, "session") {
		groups = append(groups, "session")
	}
	return groups, len(groups) > 0 || inlineTranslation.MatchString(text)
}

// Keep simple prose edits on the inline translation path only when the
// immediately preceding turn was plain text with no tools or attachments.
var translationRevision = regexp.MustCompile(`(?i)^(?:(?:그걸|이걸|번역문을?|그 문장을?)\s*)?(?:좀\s*)?(?:더\s*)?(?:자연스럽게|매끄럽게|간결하게|공손하게)(?:\s*(?:다듬어|고쳐|바꿔|번역해|써|해)(?:\s*(?:줘|주세요|라))?)?[.!?~ ]*$`)

var webRefinement = regexp.MustCompile(`(?i)^(?:그럼\s*)?(?:내일|모레|어제|오늘|이번 주말|다음 주|서울|부산|제주|인천|대전|대구|광주|tomorrow|yesterday)(?:은|는|도|은요|는요)?[?？!~. ]*$`)
