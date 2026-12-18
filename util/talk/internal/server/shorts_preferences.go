package server

import (
	"context"
	"regexp"
	"strings"

	"sparktalk/internal/llm"
)

// Derive production choices from the user's own request. A generated plan,
// history summary or the contents of a reference must not enable more voices.
func (s *Server) shortsUserRequest(ctx context.Context, session string, messages []llm.Message) string {
	if turn := turnFrom(ctx); turn != nil && turn.session == session {
		_, text := s.clipTurnIntent(ctx, session)
		return text
	}
	return currentTitleRequestText(messages)
}

var (
	musicOff        = regexp.MustCompile(`(?i)(?:배경\s*음악|음악|브금|bgm|반주|배경음|뮤직)\s*(?:은|는|을|를|도|따위|만)?\s*(?:없이|없는|없게|없음|안\s*(?:넣|깔|쓰|들어)|생략|제외|제거|빼|뺀|빼고|빼줘|끄|꺼|중지|(?:사용|포함|추가|재생)\s*(?:안|금지|하지\s*(?:말|마))|넣지\s*(?:말|마)|틀지\s*(?:말|마)|깔지\s*(?:말|마)|만들지\s*(?:말|마)|생성하지\s*(?:말|마)|off|금지)|(?:목소리|내레이션|나레이션|음성)\s*만(?:\s*(?:넣|나오|들리|사용|으로|해|진행)|[.!,?]|$)|(?:no|without|disable|remove|turn off|skip)\s+(?:the\s+)?(?:background\s+)?(?:music|bgm|soundtrack)|(?:music|bgm)\s+off|(?:voice[- ]?over|narration) only`)
	musicMention    = regexp.MustCompile(`(?i)배경\s*음악|음악|배경음|브금|반주|\bbgm\b|ace[- ]?music|\bmusic\b|\bsoundtrack\b`)
	singleVoice     = regexp.MustCompile(`(?i)(?:한|1)\s*명(?:의)?\s*(?:내레이터|나레이터|화자|성우|목소리)|(?:목소리|내레이터|나레이터|내레이션|나레이션|화자|성우)\s*(?:는|은|를|가|만)?\s*(?:(?:남성|여성|남자|여자)\s*)?(?:한|1)\s*(?:명|개|가지)|(?:단일|같은|하나의)\s*(?:목소리|화자|나레이터|내레이터)|(?:one|single) (?:voice|narrator|speaker)|(?:여러|다중|두|[2-4])\s*(?:명|개|가지)?(?:의)?\s*(?:목소리|화자|성우|내레이터|나레이터)?\s*(?:은|는|로|이|을|를)?\s*(?:말고|금지|쓰지|하지|사용하지|넣지|안\s*돼|제외)|(?:do not|don't|no) (?:use )?(?:two|multiple|different) (?:voices|narrators|speakers)`)
	castBefore      = regexp.MustCompile(`(?i)(두|둘|세|네\s*(?:명|가지|개|사람|인)|여러|다중|복수|[2-4]|남녀)\s*(?:명|사람|개|가지|인)?\s*(?:의|으로|이)?\s*(?:(?:여성|남성|남자|여자)\s*)?(?:내레이터|나레이터|내레이션|나레이션|화자|성우|목소리|음성)`)
	castAfter       = regexp.MustCompile(`(?i)(?:나레이터|내레이터|화자|성우|목소리|내레이션|나레이션|음성)\s*(?:는|은|를|가|을)?\s*(두|둘|세|네|여러|[2-4])\s*(?:명|사람|개|가지|인)`)
	castEnglish     = regexp.MustCompile(`(?i)\b(multiple|different|two|three|four|[2-4])[- ]+(?:different )?(?:narrators|voices|speakers)\b`)
	castAlternating = regexp.MustCompile(`(?i)(?:남녀|남자[^.!?]{0,8}여자|여자[^.!?]{0,8}남자|남성[^.!?]{0,8}여성|여성[^.!?]{0,8}남성)\s*(?:(?:이|가|로|가서)\s*)?(?:번갈|교대|교차|목소리|나레이션|내레이션|화자|나레이터|내레이터|성우)|(?:남녀|남자와 여자|여자와 남자).{0,5}대화(?:체|하듯| 형식)`)
)

var musicOn = regexp.MustCompile(`(?i)(?:배경\s*음악|음악|브금|bgm|반주|배경음)\s*(?:은|는|을|를|도)?\s*(?:꼭\s*)?(?:넣어|깔아|켜|원해|포함(?:해|시|하되|하고)|살려|끄지\s*(?:말|마)|빼지\s*(?:말|마)|유지|on\b)`)

func shortsMusicEnabled(text string) bool {
	off := lastShortsCue(text, musicOff, silentVideo, noVoiceOrMusic)
	return off < 0 || lastShortsCue(text, musicOn, captionsMusic) >= off
}

func shortsNarrators(text, first string) []string {
	if singleVoice.MatchString(text) {
		return nil
	}
	n := 0
	for _, matcher := range []*regexp.Regexp{castBefore, castAfter, castEnglish} {
		if m := matcher.FindStringSubmatch(text); len(m) > 1 {
			if strings.HasPrefix(m[1], "네") {
				n = 4
				break
			}
			switch strings.ToLower(m[1]) {
			case "세", "3", "three":
				n = 3
			case "4", "four":
				n = 4
			default:
				n = 2
			}
			break
		}
	}
	if n == 0 && castAlternating.MatchString(text) {
		n = 2
	}
	if n == 0 {
		return nil
	}
	choices := []string{"sohee", "uncle_fu", "ono_anna", "ryan"}
	female := strings.Contains(text, "여성") || strings.Contains(text, "여자")
	male := strings.Contains(text, "남성") || strings.Contains(text, "남자")
	if female && !male {
		choices = []string{"sohee", "ono_anna", "serena", "vivian"}
	}
	if male && !female {
		choices = []string{"uncle_fu", "ryan", "eric", "dylan"}
	}
	for i, value := range choices {
		if value == first {
			choices[0], choices[i] = choices[i], choices[0]
			break
		}
	}
	return choices[:n]
}

// nil keeps an existing project's audio choice. New projects default to speech.
// Only explicit production instructions should switch off the narrator.
const (
	voiceTerms = `(?:[내나][레래]이?션|[내나]레이터|음성(?:\s*해설)?|목소리|말소리|낭독|해설|더빙|보이스(?:\s*오버)?|TTS)`
	scoreTerms = `(?:배경\s*음악|음악|브금|bgm|반주|배경음|뮤직)`
	textTerms  = `(?:자막|텍스트|글자)`
	onlyEnd    = `\s*만(?:\s*(?:으로|가지고|남|넣|나오|들리|사용|보이|깔|써|쓰|제작|만들|진행|해\s*줘)|[.!,?]|$)`
	pairLink   = `\s*(?:과|와|이랑|랑|하고|및|에|[\+&,·/])?\s*`
)

var (
	noVoiceOrMusic = regexp.MustCompile(`(?i)(?:` + voiceTerms + `\s*(?:과|와|랑|이랑|도|및|,|[+&])\s*` + scoreTerms + `|` + scoreTerms + `\s*(?:과|와|랑|이랑|도|및|,|[+&])\s*` + voiceTerms + `)\s*(?:은|는|을|를|도)?\s*(?:모두|둘 다|전부|다)?\s*(?:없이|없는|빼고|제외|제거|빼줘)`)
	silentVideo    = regexp.MustCompile(`(?i)(?:무음(?:으로|인|의|\s*(?:영상|쇼츠|처리)|[.!,?]|$)|(?:(?:^|[\s,.!?])소리|오디오)\s*(?:를|는|도)?\s*(?:없이|없는|빼|제거)|\b(?:silent (?:shorts?|video)|no audio|without (?:any )?sound)\b)`)
	noVoice        = regexp.MustCompile(`(?i)` + voiceTerms + `\s*(?:은|는|을|를|도|만|가|이)?\s*(?:아예\s*|전부\s*|다\s*)?(?:없이|없는|없게|없도록|없음|없애|필요\s*없|생략|제외|제거|빼|뺀|뺄|지워|제끼|끄|꺼|말고|금지|안\s*(?:넣|하|쓰|들어|나오)|(?:넣|쓰|읽|틀|나오|들어가|들리|달|붙이)지\s*(?:말|마|않)|(?:사용|추가|생성|포함|합성|낭독|재생)\s*(?:없이|안|금지|하지\s*(?:말|마|않))|off\b)|무\s*[내나][레래]이션|\b(?:no|without|remove|disable|turn off|skip|omit)\s+(?:(?:a|any|the)\s+)?(?:voice[- ]?over|narrat(?:or|ion)|speech|voices?|tts)\b|\b(?:voice[- ]?over|narration|tts)\s+off\b`)
	captionsMusic  = regexp.MustCompile(`(?i)(?:` + textTerms + pairLink + scoreTerms + `|` + scoreTerms + pairLink + textTerms + `)` + onlyEnd + `|\b(?:only\s+(?:captions?|subtitles?)\s*(?:and|[+&])\s*(?:music|bgm)|(?:(?:captions?|subtitles?)\s*(?:and|[+&])\s*(?:music|bgm)|(?:music|bgm)\s*(?:and|[+&])\s*(?:captions?|subtitles?))\s+only)\b`)
	captionsOnly   = regexp.MustCompile(`(?i)` + textTerms + onlyEnd + `|\b(?:captions?|subtitles?)[ -]only\b`)
	keepVoice      = regexp.MustCompile(`(?i)` + voiceTerms + `\s*(?:은|는|을|를|도|만)?\s*(?:꼭\s*|다시\s*|그대로\s*)?(?:넣어|넣고|넣자|살려|유지|켜|포함(?:해|시|하되|하고)|추가(?:해|하자|하고)|빼지\s*(?:말|마)|끄지\s*(?:말|마)|없애지\s*(?:말|마)|제거하지\s*(?:말|마)|on\b)|(?:남성|여성|여자|남자)\s*(?:목소리|성우|음성|[내나]레이터|[내나]레이션)(?:으?로|만\s*(?:사용|넣|해))|\b(?:add|restore|enable|keep|turn on)\s+(?:the\s+)?(?:voice[- ]?over|narration|speech|tts)\b`)
)

func lastShortsCue(text string, patterns ...*regexp.Regexp) int {
	last := -1
	for _, pattern := range patterns {
		if matches := pattern.FindAllStringIndex(text, -1); len(matches) > 0 {
			last = max(last, matches[len(matches)-1][0])
		}
	}
	return last
}

func shortsNarrationPreference(text string) *bool {
	off := lastShortsCue(text, noVoice, captionsMusic, captionsOnly, silentVideo, noVoiceOrMusic)
	on := lastShortsCue(text, keepVoice)
	if on < 0 && off < 0 {
		return nil
	}
	enabled := on >= off
	return &enabled
}

func (a *shortsRequest) applyShortsAudio(text string) {
	if !shortsMusicEnabled(text) {
		a.BGM = false
	}
	if preference := shortsNarrationPreference(text); preference != nil {
		a.NarrationEnabled = preference
	}
	if a.NarrationEnabled != nil && !*a.NarrationEnabled {
		a.Narrators, a.VoicePreset = nil, ""
	} else if len(a.Narrators) == 0 {
		a.Narrators = shortsNarrators(text, a.VoicePreset)
	}
}
