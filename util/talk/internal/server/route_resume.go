package server

import (
	"regexp"
	"strings"

	"sparktalk/internal/llm"
)

var plainResume = regexp.MustCompile(`(?i)^(?:(?:계속|이어서|마저)(?:\s*(?:진행)?해(?:\s*(?:줘|주세요|라))?)?|continue|resume|go on)[.!~ ]*$`)

// Use only the previous request for selection. The actual conversation and
// current request used by action authorization must remain unchanged.
func resumeQuery(messages []llm.Message) []llm.Message {
	plain := func(m llm.Message, role string) (string, bool) {
		text, ok := m.Content.(string)
		return strings.TrimSpace(text), ok && m.Role == role && !m.ReferenceContext && !m.VideoFrames && len(m.ToolCalls) == 0 && m.ToolCallID == "" && (m.UserRequest == nil || text == *m.UserRequest)
	}
	for i := len(messages) - 1; i >= 2; i -= 2 {
		current, ok := plain(messages[i], "user")
		if !ok || !plainResume.MatchString(current) {
			break
		}
		answer, ok := plain(messages[i-1], "assistant")
		if !ok || answer == "" {
			break
		}
		source, ok := plain(messages[i-2], "user")
		if !ok || source == "" || len(source) > 4096 {
			break
		}
		if plainResume.MatchString(source) {
			continue
		}
		if name, _ := workflowMarker(messages[i-2 : i-1]); name != "" {
			break
		}
		if routeContinuation.MatchString(source) || userURLPattern.MatchString(source) || mediaNeedsContext.MatchString(source) || explicitAvatarChange(source) || clipContextCandidate(messages) || len(requestedSkills(messages[i-2:i-1])) > 0 {
			break
		}
		if i > 2 { // Earlier work may be essential to a short or ambiguous request.
			if _, certain := routeRules(source); !certain {
				break
			}
		}
		return messages[i-2 : i-1]
	}
	return nil
}
