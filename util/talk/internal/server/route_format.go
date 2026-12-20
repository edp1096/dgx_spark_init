package server

import (
	"regexp"
	"strings"
)

// singleDocumentFormat returns the lowercase output format for requests that
// confidently ask to create one new document file in an explicitly named
// format. Anything ambiguous, multi-format, input-based, extractive,
// translational, or editorial returns "".
func singleDocumentFormat(text string) string {
	lower := strings.ToLower(strings.TrimSpace(text))
	if lower == "" {
		return ""
	}

	// Requests that operate on existing material or mutate other content are
	// never new single-file creation requests.
	if routeFormatTranslation.MatchString(lower) ||
		routeFormatConversion.MatchString(lower) ||
		routeFormatExtraction.MatchString(lower) ||
		routeFormatEdit.MatchString(lower) ||
		routeFormatMetaQuestion.MatchString(lower) ||
		routeFormatAbilityQuestion.MatchString(lower) ||
		routeFormatInputReference.MatchString(lower) ||
		routeFormatMultipleFiles.MatchString(lower) {
		return ""
	}

	masked := maskRouteFormatNoise(lower)
	mentions := routeFormatMentions(masked)
	if len(mentions) == 0 {
		return ""
	}
	formats := map[string]bool{}
	for _, mention := range mentions {
		formats[mention.format] = true
	}
	if len(formats) != 1 {
		return ""
	}

	format := mentions[0].format
	if !routeFormatCreationIntent.MatchString(masked) {
		return ""
	}
	for _, mention := range mentions {
		if routeFormatOutputMention(lower, mention.start, mention.end) {
			return format
		}
	}
	return ""
}

type routeFormatMention struct {
	format     string
	start, end int
}

var routeFormatPatterns = []struct {
	format string
	re     *regexp.Regexp
}{
	{"hwpx", regexp.MustCompile(`\bhwpx\b`)},
	{"hwp", regexp.MustCompile(`\bhwp\b|한글\s*(?:파일|문서|포맷|형식)|한컴(?:\s*오피스|\s*한글)?|아래아\s*한글`)},
	{"docx", regexp.MustCompile(`\b(?:microsoft\s+|ms\s+)?(?:docx|doc|word)\b|(?:ms\s+|마이크로소프트\s+)?워드`)},
	{"pptx", regexp.MustCompile(`\b(?:microsoft\s+|ms\s+)?(?:pptx|ppt|powerpoint|power\s*point|presentations?|slides?)\b|(?:ms\s+|마이크로소프트\s+)?(?:파워포인트|프레젠테이션|슬라이드|피피티|발표\s*자료)`)},
	{"xlsx", regexp.MustCompile(`\b(?:microsoft\s+|ms\s+)?(?:xlsx|xls|excel|spreadsheets?|workbooks?)\b|(?:ms\s+|마이크로소프트\s+|구글\s+|google\s+)?(?:엑셀|엑스엘|스프레드시트|표\s*계산)`)},
	{"pdf", regexp.MustCompile(`\b(?:adobe\s+)?pdfs?\b|피디에프`)},
}

func routeFormatMentions(text string) []routeFormatMention {
	var mentions []routeFormatMention
	for _, pattern := range routeFormatPatterns {
		for _, loc := range pattern.re.FindAllStringIndex(text, -1) {
			mentions = append(mentions, routeFormatMention{format: pattern.format, start: loc[0], end: loc[1]})
		}
	}
	return mentions
}

// maskRouteFormatNoise removes words that contain a format alias but are not
// format references. Byte length is preserved so match offsets stay valid.
func maskRouteFormatNoise(text string) string {
	for _, word := range []string{"키워드", "패스워드", "워드프레스", "비밀워드"} {
		text = strings.ReplaceAll(text, word, strings.Repeat(" ", len(word)))
	}
	return text
}

var (
	routeFormatTranslation = regexp.MustCompile(`번역|통역|\btranslat(?:e|es|ed|ing|ion)\b|\blocali[sz](?:e|es|ed|ing|ation)\b`)

	routeFormatConversion = regexp.MustCompile(`변환|전환|바꾸|바꿔|바꿀|\bconvert(?:s|ed|ing|ion)?\b|\btransform(?:s|ed|ing|ation)?\b|\bturn\b[^.!?\n]{0,40}\b(?:into|to)\b|\bsave\s+as\b|\bexport(?:s|ed|ing)?\b|\bchange\b[^.!?\n]{0,30}\b(?:to|into)\b`)

	routeFormatExtraction = regexp.MustCompile(`추출|뽑아|파싱|\bocr\b|\bextract(?:s|ed|ing|ion)?\b|\bparse(?:s|d|ing)?\b|\bscrap(?:e|es|ed|ing)\b|(?:pdf|docx|pptx|xlsx|hwp|hwpx|엑셀|워드|한글|문서|파일)\s*(?:에서|의|에\s*있는)?\s*(?:텍스트|내용|데이터|정보)?\s*(?:를|을)?\s*(?:읽어|읽고|긁어)|\b(?:read|summari[sz]e|analy[sz]e|transcribe)\s+(?:the\s+|this\s+|that\s+)?(?:pdf|excel|word|docx|pptx|xlsx|hwp|hwpx)\b`)

	routeFormatEdit = regexp.MustCompile(`수정|편집|고쳐|고치|변경|업데이트|패치|리팩터|덮어쓰|\bedit(?:s|ed|ing)?\b|\bmodify\b|\bupdate(?:s|d|ing)?\b|\bpatch(?:es|ed|ing)?\b|\brefactor(?:s|ed|ing)?\b|\bfix(?:es|ed|ing)?\b|\brevise(?:s|d|ing)?\b|\bappend(?:s|ed|ing)?\b|\boverwrite\b|\brewrite\b|\bmake\s+(?:a\s+|some\s+)?(?:change|changes|edit|edits|modification|modifications)\b`)

	routeFormatMetaQuestion = regexp.MustCompile(`어떻게|방법|뭐야|뭐지|무엇|뭔가요|알려줘|설명해|추천해|추천\s*해|차이|비교해|\bhow\s+(?:do|can|to|should)\b|\bwhat\s+is\b|\bwhat's\b|\bwhich\b|\bexplain\b|\bcompare\b|\bdifference\b|\brecommend\b`)

	routeFormatAbilityQuestion = regexp.MustCompile(`(?:만들|생성|작성|제작|정리|저장|제작)(?:어|아|할)?\s*수\s*있(?:어|나|니|을까)?\s*[?？]?\s*$`)

	routeFormatInputReference = regexp.MustCompile(`첨부|업로드|원본|(?:이|그|해당|위|아래|현재)\s*(?:파일|문서|pdf|docx|pptx|xlsx|hwp|hwpx|워드|엑셀|파워포인트|한글|프레젠테이션|스프레드시트)|(?:기존|제공된|주어진|입력|소스)\s*(?:파일|문서|pdf|docx|pptx|xlsx|hwp|hwpx|워드|엑셀|파워포인트|한글|프레젠테이션|스프레드시트)|\b(?:attached|uploaded)\b|\b(?:existing|original|input|source)\s+(?:files?|documents?|pdfs?|docx|xlsx|pptx|hwp|hwpx|word\s+documents?|excel\s+(?:files?|spreadsheets?|workbooks?)|powerpoint\s+(?:files?|presentations?)|spreadsheets?|presentations?)\b|\b(?:this|that|these|those|the\s+above|the\s+below|the\s+following|the\s+current|the\s+attached|the\s+uploaded|the\s+existing|the\s+original|the\s+provided|the\s+given)\s+(?:files?|documents?|pdfs?|docx|xlsx|pptx|hwp|hwpx|word\s+documents?|excel\s+(?:files?|spreadsheets?|workbooks?)|powerpoint\s+(?:files?|presentations?)|spreadsheets?|presentations?)\b|\b(?:pdf|docx|pptx|xlsx|hwp|hwpx)\s+(?:file\s+)?(?:i|you|we)\s+(?:uploaded|attached|provided|sent|shared)\b|\b(?:pdf|docx|pptx|xlsx|hwp|hwpx)\s+(?:file\s+)?(?:above|below|attached|provided|uploaded)\b`)

	routeFormatMultipleFiles = regexp.MustCompile(`(?:두|세|네|다섯|여섯|일곱|여덟|여러|복수|다수|\d+)\s*(?:(?:개의?|부|통|가지)\s*)?(?:서로\s*다른\s*)?(?:pdf|docx|pptx|xlsx|hwp|hwpx|워드|엑셀|파워포인트|한글|프레젠테이션|스프레드시트|파일|문서)|(?:pdf|docx|pptx|xlsx|hwp|hwpx|워드|엑셀|파워포인트|한글|프레젠테이션|스프레드시트)\s*(?:파일|문서)?\s*(?:을|를)?\s*(?:두|세|네|다섯|여러|복수|\d+)\s*(?:개|부|통)|\b(?:two|three|four|five|six|seven|eight|nine|ten|several|multiple|many|various|a\s+few|\d+)\s+(?:(?:separate|different|distinct)\s+)?(?:pdfs?|docx(?:es)?|xlsx|pptx|hwp|hwpx|word\s+documents?|excel\s+(?:files?|spreadsheets?|workbooks?)|powerpoint\s+(?:files?|presentations?|decks?)|spreadsheets?|presentations?|slides?|files?|documents?)\b|\b(?:pdfs|spreadsheets|presentations)\b`)

	routeFormatCreationIntent = regexp.MustCompile(`만들|생성|작성|제작|정리|저장|출력|내보내|써\s*(?:줘|주세요|라)|\b(?:create|make|generate|write|produce|build|prepare|draft|put(?:\s+together)?|organi[sz]e|arrange|compile|save|format|want|need|would\s+like|i'd\s+like|give\s+me|provide)\b`)

	routeFormatKoreanOutputSuffix = regexp.MustCompile(`^\s*(?:(?:파일|문서|보고서|서식|형식|포맷|양식|버전)\s*)?(?:로|으로)`)

	routeFormatKoreanObjectCreation = regexp.MustCompile(`^\s*(?:(?:파일|문서|보고서|리포트|자료|요약본|요약|양식|서식|표|결과물|산출물|버전)\s*)?(?:(?:이|가)\s*필요해[.!? ]|(?:을|를)?\s*(?:만들|생성|작성|제작|저장|써\s*(?:줘|주세요|라)))`)

	routeFormatEnglishDirectOutput = regexp.MustCompile(`(?:\b(?:i|we)\s+)?\b(?:create|make|generate|write|produce|build|prepare|draft|put(?:\s+together)?|give|want|need|would\s+like|i'd\s+like|provide|request)\s+(?:(?:me|us|a|an|the|some|one|single|new|full|complete|short|brief|simple|detailed|clean|professional|polished|final|proper|separate|standalone|well[- ]formatted)\s+){0,6}$`)

	routeFormatEnglishPrepositionOutput = regexp.MustCompile(`\b(?:in|into|as|to)\s+(?:(?:a|an|the|some|one|single|new|proper|separate|standalone|ms|microsoft|google|office|adobe)\s+){0,3}$`)

	routeFormatEnglishNonFileSuffix = regexp.MustCompile(`^\s*(?:formula|function|macro|script|code|snippet|shortcut|tip|trick|expression|query|reader|viewer|editor|parser|library|package|module|tool|converter|api|sdk|command|setting|option)\b`)
)

func routeFormatOutputMention(text string, start, end int) bool {
	suffix := text[end:]
	if routeFormatKoreanOutputSuffix.MatchString(suffix) || routeFormatKoreanObjectCreation.MatchString(suffix) {
		return true
	}

	prefix := text[:start]
	if routeFormatEnglishDirectOutput.MatchString(prefix) {
		return !routeFormatEnglishNonFileSuffix.MatchString(suffix)
	}
	if routeFormatEnglishPrepositionOutput.MatchString(prefix) {
		return !routeFormatEnglishNonFileSuffix.MatchString(suffix)
	}
	return false
}
