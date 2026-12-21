package server

import (
	"context"
	"maps"
	"strings"
	"time"

	"sparktalk/internal/llm"
)

// Match exact names only. Unclassified tools (including plugins) stay available.
var routeFamilies = map[string][]string{
	"web":        {"web_search", "web_fetch", "web_collect"},
	"media":      {"image_generate", "image_capabilities", "video_generate", "media_import", "clip_produce", "clip_manage", "shorts_generate", "shorts_assets", "shorts_manage", "shorts_project", "shorts_templates", "shorts_voices", "voice_tools", "music_generate", "music_loop", "sfx_generate"},
	"document":   {"document_task", "document_extract", "document_generate"},
	"history":    {"conversation_search", "conversation_read"},
	"code":       {"code_project"},
	"session":    {"session_title", "session_folder", "assistant_avatar", "user_avatar"},
	"memory":     {"memory_manage"},
	"browser":    {"browser", "browser_reviews"},
	"ssh":        {"ssh_exec", "ssh_download"},
	"knowledge":  {"knowledge_search", "knowledge_read", "knowledge_import"},
	"attachment": {"attachment_read"},
}

var routeDescriptions = map[string]string{
	"web":       "오늘 최신 뉴스, 날씨, 인터넷 검색과 출처 조사. Search the web for current facts and read URLs.",
	"document":  "문서 파일 생성, PDF 요약, 책 전체 번역, OCR 추출. Create reports, translate documents or extract text from files.",
	"media":     "영상, 쇼츠, 그림, 음악, 효과음, 음성 만들기와 편집. Generate or edit images, videos, songs and narration.",
	"code":      "실행 가능한 코드와 프로젝트 파일 작성. Build a software project or runnable code artifact.",
	"history":   "지난 대화와 이전 채팅 기록 찾기. Find previous chat conversations.",
	"memory":    "기억할 사용자 선호 저장 또는 삭제. Save or forget a preference.",
	"knowledge": "내 지식 라이브러리 자료 검색과 등록. Search or import knowledge library sources.",
	"session":   "대화 제목 변경 또는 폴더 이동. Rename or organize this chat.",
	"ssh":       "등록 서버 원격 명령 실행과 파일 다운로드. Run shell commands over SSH on a registered server.",
	"browser":   "연결된 브라우저에서 탭 열고 클릭. Control browser tabs and pages.",
}

// Apply explicit exclusions before taking a recovery snapshot. Abbreviated
// instructions or a failed search must never grant access to a disabled tool.
func routeWebEnabled(mode string, messages []llm.Message, enabled bool) bool {
	if !enabled || mode != "adaptive" && mode != "rules" {
		return enabled
	}
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].Role != "user" || messages[i].ReferenceContext {
			continue
		}
		text := strings.TrimSpace(currentTitleRequestText(messages[i : i+1]))
		if avoidWeb.MatchString(text) {
			return false
		}
		if !routeContinuation.MatchString(text) || strings.Contains(text, "검색해") || strings.Contains(text, "검색하") {
			return true
		}
	}
	return true
}

type routePlan struct {
	Mode      string `json:"mode"`
	Reason    string `json:"reason"`
	Available int    `json:"available"`
	Selected  int    `json:"selected"`
	ElapsedMS int64  `json:"elapsed_ms"`
	discovery bool
	format    string
	catalog   []string
	keep      map[string]bool
}

func (p *routePlan) apply(r *completionToolRegistry) bool {
	if p == nil || p.keep == nil || p.Mode == "shadow" || p.Available != len(r.definitions) {
		return false
	}
	// Fail open only to the freshly registered allowed set, never to stale tools.
	for i, tool := range r.definitions {
		if tool.Function.Name != p.catalog[i] {
			return false
		}
	}
	// Validate before filtering. A changed schema must leave the full registry intact.
	var narrowed llm.Tool
	if p.format != "" && p.keep["document_generate"] {
		for _, t := range r.definitions {
			if t.Function.Name == "document_generate" {
				var ok bool
				narrowed, ok = narrowDocumentTool(t, p.format)
				if !ok {
					return false
				}
				break
			}
		}
	}
	// A filtered view must not mutate the original registry needed for recovery.
	r.handlers = maps.Clone(r.handlers)
	r.restrictTools(p.keep)
	if narrowed.Function.Name != "" {
		for i, t := range r.definitions {
			if t.Function.Name == narrowed.Function.Name {
				r.definitions[i] = narrowed
				break
			}
		}
	}
	if p.discovery {
		r.compactIndex()
		r.addDiscovery(p.hiddenFamilies())
	}
	r.stableToolPrefix()
	return true
}

func (s *Server) planTools(ctx context.Context, mode string, messages []llm.Message, r completionToolRegistry, preview bool) *routePlan {
	if mode != "rules" && mode != "adaptive" && mode != "shadow" {
		return nil
	}
	start := time.Now()
	p := &routePlan{Mode: mode, Reason: "full", Available: len(r.definitions), Selected: len(r.definitions)}
	defer func() { p.ElapsedMS = time.Since(start).Milliseconds() }()
	if pendingHeadCall(ctx) != nil || len(messages) == 0 || ctx.Err() != nil || len(requestedSkills(messages)) > 0 || ctx.Value(workflowStageKey{}) != nil || ctx.Value(steeringContinuationKey{}) == true || len(turnFrom(ctx).appliedInputs()) > 0 {
		return p
	}
	if name, _ := workflowMarker(messages); name != "" {
		return p
	}
	text := strings.TrimSpace(currentTitleRequestText(messages))
	if text == "" || len(text) > 4096 {
		return p
	}
	hasAttachment := false
	if a, ok := ctx.Value(attachmentRequestKey{}).(*attachmentRequest); ok {
		hasAttachment = len(a.inputs) > 0
	}
	last := messages[len(messages)-1]
	if last.Role != "user" || last.ReferenceContext {
		return p
	}
	if _, ok := last.Content.(string); !ok && !preview && (!hasAttachment || last.UserRequest == nil) {
		return p
	}
	discovery := mode == "adaptive" && r.sessionID != "" && r.handlers["talk_control"] == nil
	if discovery && !hasAttachment && plainResume.MatchString(text) {
		if source := resumeQuery(messages); source != nil {
			messages = source
			text = strings.TrimSpace(currentTitleRequestText(source))
		}
	}
	groups, certain := routeRules(text)
	// A short, explicit news/weather refinement can reuse the identical web
	// prefix. Do not inherit media, URL, file, skill or workflow capabilities.
	if !certain && !hasAttachment && len(messages) >= 3 && webRefinement.MatchString(text) && routeWebEnabled(mode, messages, true) {
		prior, answer := messages[len(messages)-3], messages[len(messages)-2]
		if prior.Role == "user" && answer.Role == "assistant" && !prior.ReferenceContext && !answer.ReferenceContext && !clipContextCandidate(messages) {
			q := currentTitleRequestText(messages[len(messages)-3 : len(messages)-2])
			prev, _ := routeRules(q)
			if len(prev) == 1 && prev[0] == "web" && !avoidWeb.MatchString(q) && !userURLPattern.MatchString(q) && len(requestedSkills(messages[len(messages)-3:len(messages)-2])) == 0 {
				groups, certain = prev, true
			}
		}
	}
	if len(messages) > 1 && (routeContinuation.MatchString(text) || (avoidWeb.MatchString(text) && len(groups) == 1 && groups[0] == "web")) {
		p.Reason = "continuation"
		return p
	}
	if !hasAttachment && len(messages) == 1 && !userURLPattern.MatchString(text) {
		p.format = singleDocumentFormat(text)
		if p.format != "" {
			groups = append(groups, "document")
			certain = true
		}
	}
	revision := false
	if !hasAttachment && len(messages) >= 3 && translationRevision.MatchString(text) {
		prior, answer := messages[len(messages)-3], messages[len(messages)-2]
		source, plain := prior.Content.(string)
		_, textOnly := answer.Content.(string)
		if prior.Role == "user" && !prior.ReferenceContext && plain && (prior.UserRequest == nil || source == *prior.UserRequest) && inlineTranslation.MatchString(strings.TrimSpace(source)) && answer.Role == "assistant" && !answer.ReferenceContext && textOnly && len(answer.ToolCalls) == 0 && !clipContextCandidate(messages) {
			previous, _ := routeRules(source)
			revision = len(previous) == 0 && !userURLPattern.MatchString(source)
			certain = certain || revision
		}
	}
	if hasAttachment {
		// Do not classify extracted content. Preserve the full registry for
		// ambiguous attachments and edits depending on previous turns.
		if !certain || len(groups) == 0 || len(messages) > 1 {
			return p
		}
		groups = append(groups, "attachment")
		a := ctx.Value(attachmentRequestKey{}).(*attachmentRequest)
		for _, item := range a.inputs {
			switch {
			case isDocumentAttachment(item.Attachment):
				groups = append(groups, "document")
			case strings.HasPrefix(item.Attachment.MIME, "image/"), strings.HasPrefix(item.Attachment.MIME, "video/"), strings.HasPrefix(item.Attachment.MIME, "audio/"):
				groups = append(groups, "media")
			default:
				return p
			}
		}
	}
	// Ambiguous continuations must retain the previous task's full capabilities.
	if !certain && (len(messages) > 1 || len([]rune(text)) < 7) {
		return p
	}
	selected := map[string]bool{}
	for _, g := range groups {
		if _, ok := routeFamilies[g]; !ok {
			return p
		}
		selected[g] = true
	}
	var scores map[string]float64
	hybrid := false
	if mode != "rules" && !preview && s != nil && !hasAttachment && len(messages) == 1 {
		s.retrieval.queries.Add(1)
		defer s.retrieval.queries.Add(-1)
		bounded, cancel := context.WithTimeout(ctx, 200*time.Millisecond)
		defer cancel()
		var err error
		scores, err = s.routeScores(bounded, text, routeDescriptions)
		if err != nil || bounded.Err() != nil {
			if !certain {
				p.Reason = "unavailable"
				return p
			}
		} else {
			hybrid = s.hybridRoute(bounded, text, scores, selected)
		}
	}
	switch {
	case hybrid:
		p.Reason = "hybrid"
	case certain:
		p.Reason = "rule"
	case scores == nil:
		return p
	default:
		best, second := 0.0, 0.0
		for _, v := range scores {
			if v > best {
				second, best = best, v
			} else {
				second = max(second, v)
			}
		}
		// Near ties are unreliable on short Korean questions.
		if best < 0.70 || best-second < 0.04 {
			p.Reason = "ambiguous"
			return p
		}
		for g, v := range scores {
			if v >= best-0.08 {
				selected[g] = true
			}
		}
		p.Reason = "semantic"
	}
	if shortsIntentCandidate(text) || clipIntentCandidate(text) || voiceHelpRequest(text) || voiceReferenceIntent(text) || standaloneImageRequest(text) {
		selected["media"] = true
	}
	if !revision && len(messages) > 1 && (clipContextCandidate(messages) || strings.Contains(text, "적용") || strings.Contains(text, "바꿔") || strings.Contains(strings.ToLower(text), "apply")) {
		p.Reason = "continuation"
		return p
	}
	if userURLPattern.MatchString(text) {
		selected["web"] = true
		selected["media"] = true
	}
	if discovery && len(messages) == 1 && !hasAttachment && !userURLPattern.MatchString(text) && !avatarTopic.MatchString(text) {
		focusPlainIntent(text, selected)
	}
	if explicitAvatarChange(text) {
		selected["session"] = true
		selected["attachment"] = true
	}
	if hancomAction(text) != "" {
		selected["document"] = true
	}
	if selected["media"] || selected["document"] || selected["code"] || selected["ssh"] || selected["knowledge"] {
		selected["attachment"] = true
	}
	// Private library and standalone media tasks can load public web tools
	// on demand. Keep them up front for research and ambiguous mixed tasks.
	localOnly := discovery && !hasAttachment && len(messages) == 1 && !needsExternalSources.MatchString(text) && !userURLPattern.MatchString(text)
	if selected["knowledge"] && !localOnly || selected["browser"] {
		selected["web"] = true
	}
	if selected["history"] || selected["memory"] {
		selected["history"] = true
		selected["memory"] = true
	}
	if selected["media"] && (!localOnly || mediaNeedsContext.MatchString(text) || shortsIntentCandidate(text) || clipIntentCandidate(text)) {
		selected["web"] = true
	}
	if avoidWeb.MatchString(text) {
		delete(selected, "web")
	}
	// Keep context_read, skill discovery and workflow entry points. A skill load
	// restores its dependencies before the next inference.
	keep := map[string]bool{}
	for _, t := range r.definitions {
		keep[t.Function.Name] = true
	}
	for g, names := range routeFamilies {
		if !selected[g] {
			for _, name := range names {
				delete(keep, name)
			}
		}
	}
	p.discovery = discovery
	if p.discovery && !hasAttachment && len(messages) == 1 && selected["media"] {
		focusMedia(text, keep)
	}
	if p.discovery && !hasAttachment && len(messages) == 1 && !userURLPattern.MatchString(text) && !explicitAvatarChange(text) && !mediaNeedsContext.MatchString(text) {
		focusRetrieval(text, keep)
	}
	if p.discovery && !avatarTopic.MatchString(text) {
		delete(keep, "assistant_avatar")
		delete(keep, "user_avatar")
	}
	if p.format != "" && keep["document_generate"] {
		delete(keep, "document_task")
		delete(keep, "document_extract")
	}
	if len(keep) < len(r.definitions) || p.format != "" && keep["document_generate"] {
		for _, tool := range r.definitions {
			p.catalog = append(p.catalog, tool.Function.Name)
		}
		p.keep = keep
		p.Selected = len(keep)
		if p.discovery && len(p.hiddenFamilies()) > 0 {
			p.Selected++
		}
	}
	return p
}
