package server

import (
	"context"
	"errors"
	"regexp"
	"strings"
	"unicode"
	"unicode/utf8"

	"sparktalk/internal/config"
	"sparktalk/internal/llm"
)

var errRepetition = errors.New("모델 출력이 같은 내용을 계속 반복해 생성을 중단했습니다")
var intentionalRepetition = regexp.MustCompile(`(?i)(?:[0-9]+\s*(?:번|회)\s*(?:반복|연속|출력|써|적어|나열)|반복\s*(?:해|출력|작성)|연속으로\s*(?:반복|출력|써|적어)|\brepeat\b.{0,60}\b(?:times|verbatim)\b)`)

// A request to say a short phrase can recover without another long reasoning
// pass. Keep this limited to explicit utterance requests in the current turn.
const utteranceReminder = "원래 요청에 직접 답하세요. 표현을 말해 보라는 요청이면 그 표현만 원문 그대로 한 번 적으세요. 예를 들어 ‘반가워 해봐’에는 ‘반가워’만 답하세요. 숫자와 영문 대소문자를 그대로 유지하세요."

var utteranceSuffix = regexp.MustCompile(`(?:이?라고\s*(?:말)?해\s*(?:봐|줘|보세요|주세요)|\s+(?:말)?해\s*봐)[.!~。]*$`)

func shortUtterance(messages []llm.Message) bool {
	if len(messages) == 0 || messages[len(messages)-1].Role != "user" {
		return false
	}
	text := strings.TrimSpace(currentTitleRequestText(messages))
	if utf8.RuneCountInString(text) > 64 || strings.ContainsAny(text, "\n\r") {
		return false
	}
	loc := utteranceSuffix.FindStringIndex(text)
	if loc == nil || loc[0] == 0 {
		return false
	}
	prefix := strings.TrimSpace(text[:loc[0]])
	// Unquoted "해 봐" alone is ambiguous in longer requests.
	return prefix != "" && (strings.Contains(text[loc[0]:], "라고") || len(strings.Fields(prefix)) <= 3)
}

// Count consecutive matches at each possible distance in a bounded window.
// This works across SSE boundaries and when the entire loop arrives at once.
const maxRepeatPeriod = 96

type periodicRun[T comparable] struct {
	window  [maxRepeatPeriod]T
	matched [maxRepeatPeriod + 1]int
	seen    int
}

// Return the longest exact suffix with at least ten full periods.
func (d *periodicRun[T]) add(value T) int {
	longest := 0
	for period := 1; period <= min(d.seen, maxRepeatPeriod); period++ {
		if value != d.window[(d.seen-period)%maxRepeatPeriod] {
			d.matched[period] = 0
			continue
		}
		d.matched[period]++
		if span := d.matched[period] + period; span >= 10*period {
			longest = max(longest, span)
		}
	}
	d.window[d.seen%maxRepeatPeriod] = value
	d.seen++
	return longest
}

type repeatDetector struct {
	run   periodicRun[rune]
	space int
}

func (d *repeatDetector) push(text string) bool {
	for _, r := range text {
		if unicode.IsSpace(r) {
			d.space++
			if d.space > 2048 {
				return true
			}
		} else {
			d.space = 0
		}
		span := d.run.add(r)
		if d.run.matched[1] >= 47 && (r == 'ㅋ' || r == 'ㅎ' || r == 'ㅠ' || r == 'ㅜ') {
			return true
		}
		// Ignore indentation, dividers, numeric padding and table rulers.
		if span >= 160 && unicode.IsLetter(r) {
			return true
		}
	}
	return false
}

func watchTokens(ctx context.Context) context.Context {
	var run periodicRun[uint32]
	return llm.WithTokenObserver(ctx, func(ids []uint32) error {
		for _, id := range ids {
			// Allow longer single-token runs for whitespace and padding.
			if span := run.add(id); span >= 256 || span >= 96 && run.matched[1] < 47 {
				return errRepetition
			}
		}
		return nil
	})
}

// A small penalty can end the loop just before the streaming threshold.
// Catch a finished reply consisting only of repeated jamo, or one where the
// loop breaks into invalid text. Preserve ordinary laughs followed by a reply.
func brokenRepeatEnding(content string) bool {
	var prev rune
	count, longest := 0, 0
	onlyJamo := true
	for _, r := range content {
		if unicode.IsSpace(r) {
			continue
		}
		if r != 'ㅋ' && r != 'ㅎ' && r != 'ㅠ' && r != 'ㅜ' {
			onlyJamo = false
		}
		if r == prev {
			count++
		} else {
			count = 1
			prev = r
		}
		if r == 'ㅋ' || r == 'ㅎ' || r == 'ㅠ' || r == 'ㅜ' {
			longest = max(longest, count)
		}
	}
	return longest >= 10 && (onlyJamo || strings.ContainsRune(content, '�'))
}

// The retry budget belongs to the whole tool loop. Only retry the failed
// generation. Never resubmit the user's turn or execute tools from a retry.
type repeatRecovery struct {
	client             *llm.Client
	emit               eventEmitter
	used               bool
	enabled            bool
	intentional        bool
	penalties          config.DeepSeekPenalties
	checked, supported bool
	textOnly           bool
}

// Only probe when at least one requested setting is non-neutral. In retry
// mode ordinary generations do not even make an extra HTTP request.
func (g *repeatRecovery) sampling(ctx context.Context, model string, retry bool) (context.Context, error) {
	p := g.penalties
	if g.intentional || (p.Mode != "always" && !(p.Mode == "retry" && retry)) ||
		(p.Repetition == 1 && p.Frequency == 0) {
		return ctx, nil
	}
	if !g.checked {
		g.supported = g.client.SupportsDeepSeekPenalties(ctx, model, p.Repetition, p.Frequency)
		if ctx.Err() != nil {
			return ctx, ctx.Err()
		}
		g.checked = true
		if !g.supported {
			return ctx, g.emit("response_status", map[string]string{"stage": "model_wait", "label": "서버에서 패널티 지원을 확인할 수 없어 기본값으로 생성 중"})
		}
	}
	if !g.supported {
		return ctx, nil
	}
	return llm.WithChatPenalties(ctx, p.Repetition, p.Frequency), nil
}

func (g *repeatRecovery) stream(ctx context.Context, messages []llm.Message, model, effort string, tools []llm.Tool, receive func(string, string) error) (llm.StreamResult, error) {
	if g.client.IsGemma26SGLang(model) && llm.NormalizeReasoningEffort("gemma4", effort) == "on" {
		// Only monitor private reasoning. A requested pattern in the answer is valid.
		if g.used {
			return g.client.Stream(ctx, messages, model, "none", tools, receive)
		}
		if err := g.emit("generation_begin", map[string]bool{"retry": false}); err != nil {
			return llm.StreamResult{}, err
		}
		var run periodicRun[rune]
		result, err := g.client.Stream(ctx, messages, model, effort, tools, func(kind, text string) error {
			if kind == "reasoning" {
				for _, r := range text {
					if run.add(r) >= 256 {
						return errRepetition
					}
				}
			}
			return receive(kind, text)
		})
		if ctx.Err() != nil {
			return result, ctx.Err()
		}
		if !errors.Is(err, errRepetition) || result.Content != "" || len(result.ToolCalls) > 0 {
			return result, err
		}
		if err := g.emit("generation_discard", struct{}{}); err != nil {
			return llm.StreamResult{}, err
		}
		g.used = true
		if err := g.emit("generation_begin", map[string]bool{"retry": true}); err != nil {
			return llm.StreamResult{}, err
		}
		return g.client.Stream(ctx, messages, model, "none", tools, receive)
	}
	if !g.enabled {
		return g.client.Stream(ctx, messages, model, effort, tools, receive)
	}
	for retry := false; ; retry = true {
		if err := ctx.Err(); err != nil {
			return llm.StreamResult{}, err
		}
		if err := g.emit("generation_begin", map[string]bool{"retry": retry}); err != nil {
			return llm.StreamResult{}, err
		}
		var answer, reasoning repeatDetector
		watch := func(kind, text string) error {
			if kind == "reasoning" && reasoning.push(text) || kind == "delta" && !g.intentional && answer.push(text) {
				return errRepetition
			}
			return receive(kind, text)
		}
		streamCtx, err := g.sampling(ctx, model, retry)
		if err != nil {
			return llm.StreamResult{}, err
		}
		observedCtx := streamCtx
		withTokens := !g.intentional && !g.textOnly && g.client.IsTensorFoldDeepSeek(model)
		if withTokens {
			observedCtx = watchTokens(streamCtx)
		}
		result, err := g.client.Stream(observedCtx, messages, model, effort, tools, watch)
		// Older servers can expose the same model ID but reject the optional
		// token extension before generation. Keep the text guard in that case.
		var rejected *llm.HTTPError
		if withTokens && ctx.Err() == nil && errors.As(err, &rejected) &&
			(rejected.StatusCode == 400 || rejected.StatusCode == 422) &&
			strings.Contains(rejected.Detail, "tensorfold_token_stream_version") {
			g.textOnly = true
			result, err = g.client.Stream(streamCtx, messages, model, effort, tools, watch)
		}
		if !g.intentional && len(result.ToolCalls) == 0 && (err == nil || errors.Is(err, llm.ErrOutputLimit)) && brokenRepeatEnding(result.Content) {
			err = errRepetition
		}
		if !errors.Is(err, errRepetition) {
			if retry && len(result.ToolCalls) > 0 {
				result.ToolCalls = nil
				return result, errors.New("반복 복구 중 반환된 도구 호출은 실행하지 않았습니다")
			}
			return result, err
		}

		// Discard the failed request's text, reasoning and incomplete tool
		// arguments in both the live view and the replayable event stream.
		if e := g.emit("generation_discard", struct{}{}); e != nil {
			return llm.StreamResult{}, e
		}
		if ctx.Err() != nil {
			return llm.StreamResult{}, ctx.Err()
		}
		if g.used || turnFrom(ctx).hasPending() {
			return llm.StreamResult{}, errRepetition
		}
		g.used = true
		tools = nil
		var instruction string
		if len(messages) > 0 && messages[len(messages)-1].Role == "tool" {
			instruction = "Finish the original request with the available tool results. Do not repeat actions, simulate tools or invent missing evidence. State any limitations."
		} else if !g.intentional && shortUtterance(messages) {
			instruction = utteranceReminder
		}
		// Switch reasoning mode for this retry only. A direct speech request
		// gets a new instruction with thinking off, even if it began that way.
		if instruction != utteranceReminder && llm.NormalizeReasoningEffort("deepseek-v4", effort) == "off" {
			effort = "max"
		} else {
			effort = "off"
		}
		if instruction != "" {
			retryMessages := append(append([]llm.Message(nil), messages...), llm.Message{Role: "user", Content: instruction})
			prepared, e := updateRequestContext(ctx, g.client.InputMessages(retryMessages), nil, nil, g.emit)
			if e != nil {
				return llm.StreamResult{}, e
			}
			messages = prepared
		}
	}
}
