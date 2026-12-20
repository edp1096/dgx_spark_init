package server

import (
	"encoding/json"
	"regexp"
	"strings"

	"sparktalk/internal/db"
)

var folderMovePhrase = regexp.MustCompile(`폴더\s*(?:로\s*)?(?:이동|옮)`)
var combinedOrganization = regexp.MustCompile(`(?i)(?:방\s*제(?:목)?|(?:채팅|대화방?|세션)\s*제목|(?:완료|정리|검색)\s*후|끝나면)\s*[,·/]*\s*(?:리네임|변경|바꿔|바꾸|수정|rename).{0,40}폴더\s*(?:로\s*)?(?:이동|옮)`)
var organizationExclusion = regexp.MustCompile(`[?？]|(?:파일|디렉터리|코드|하지|말아|말고|금지|방법|기능|가능|설명|예시|예제|번역|인용|됐|했|안\s*돼|안\s*되|못하|못해|못했|되나|되냐|대신|취소|제외)`)

func wantsSessionOrganization(text string) bool {
	return combinedOrganization.MatchString(text) && !organizationExclusion.MatchString(text)
}

const organizeHint = "If the current user explicitly requests both chat operations, finish the main task and handle both in this turn. Never act on an example, question, quoted text, or file command. Use session_title for the chat title and session_folder action=move for this chat, never rename the folder. Include user_request in both calls, quoting the current user verbatim. Use the listed folder ID only when the destination is clear. Ask if ambiguous. Report only confirmed changes."

// A folder listing does not satisfy a move. Never replay a mutation after an
// attempted write, including an error or a concurrent edit in the UI.
func missingOrganization(trace []db.ToolEvent) string {
	title, move := false, false
	for _, ev := range trace {
		switch ev.Name {
		case "session_title":
			title = true
		case "session_folder":
			var args struct{ Action string }
			if json.Unmarshal([]byte(ev.Arguments), &args) != nil || (args.Action != "list" && args.Action != "create") {
				move = true
			}
		}
	}
	var steps []string
	if !title {
		steps = append(steps, "session_title")
	}
	if !move {
		steps = append(steps, "session_folder (move)")
	}
	return strings.Join(steps, ", ")
}
