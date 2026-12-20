package server

import (
	"context"
	"encoding/json"
	"fmt"
	"regexp"
	"strings"

	"sparktalk/internal/config"
	"sparktalk/internal/llm"
)

var avatarTopic = regexp.MustCompile(`(?i)프로필|프사|아바타|avatar|profile (?:image|picture|photo)`)
var avatarChange = regexp.MustCompile(`(?i)(?:프로필(?:\s*사진)?|프사|아바타)\s*(?:으?로|을|를|에)?\s*(?:설정|적용|바꿔|교체|지정|등록|변경|추가|해\s*줘|해라)|(?:set|change|replace|update|use).{0,60}(?:your|assistant) (?:avatar|profile (?:image|picture|photo))`)
var avatarExclude = regexp.MustCompile(`(?i)[?？]|(?:내|제|사용자)\s*(?:프로필|프사|아바타)|(?:바꾸지|바꿀까|바꾸는|교체하는|변경하는|아니|아냐|하지|안\s*(?:바|해|되)|방법|설명|번역|인용|예시|취소|별개|말아|말고|말라|가능|되냐|됐|했어|싶어|어떻게|금지)|(?:my |don't |do not |how )`)

var userAvatarOwner = regexp.MustCompile(`(?i)(?:^|[\s,.])(?:내|제|나의|사용자|my)\s*(?:프로필|프사|아바타|avatar|profile)`)
var assistantOwner = regexp.MustCompile(`(?i)(?:너의|니|네|AI|너|스파크톡|sparktalk|your|assistant)\s*(?:프로필|프사|아바타|avatar|profile)`)
var englishUserAvatar = regexp.MustCompile(`(?i)^(?:please )?(?:set|change|replace|update|use) (?:this (?:image|photo) as )?my (?:avatar|profile (?:image|picture|photo))(?: to (?:this|the last (?:image|photo)))?[.! ]*$`)

func userAvatarChange(q string) bool {
	q = strings.TrimSpace(q)
	return englishUserAvatar.MatchString(q) || userAvatarOwner.MatchString(q) && directAvatar.MatchString(q) && !assistantOwner.MatchString(q)
}

func explicitAvatarChange(q string) bool {
	return userAvatarChange(q) || assistantAvatarChange(q)
}
func assistantAvatarChange(q string) bool {
	return !userAvatarOwner.MatchString(q) && avatarChange.MatchString(q) && !avatarExclude.MatchString(q)
}

// Keep the two owners separate. Reject calls targeting the wrong profile
// and reject stale requests after an intervening settings edit.
func (s *Server) registerAvatars(ctx context.Context, r *completionToolRegistry, session string) {
	if s.configPath == "" || s.media == nil {
		return
	}
	initial, _ := s.snapshot()
	applied := false
	if id := lastGeneratedImage(ctx, session); id != "" {
		r.addToolPrompt("assistant_avatar user_avatar", "latest_generated refers to "+id+" before this turn. Use exact IDs for new images. Ask if ambiguous. Confirm only on success.")
	}
	for _, user := range []bool{false, true} {
		name, label, owner, allowed := "assistant_avatar", "AI", "SparkTalk (네 프사)", assistantAvatarChange
		if user {
			name, label, owner, allowed = "user_avatar", "내", "the user (내 프사)", userAvatarChange
		}
		r.register(llm.Tool{Type: "function", Function: llm.ToolFunction{Name: name, Description: "Set the profile picture of " + owner + " on explicit current request only. Quote verbatim. Use a chat image ID or latest_generated.", Parameters: json.RawMessage(`{"type":"object","properties":{"image_id":{"type":"string"},"user_request":{"type":"string"}},"required":["image_id","user_request"],"additionalProperties":false}`)}}, func(ctx context.Context, call llm.ToolCall, messages []llm.Message, emit eventEmitter) (registeredToolResult, error) {
			var a struct {
				ID    string `json:"image_id"`
				Quote string `json:"user_request"`
			}
			q, bound := ctx.Value(sessionTitleRequestKey{}).(string)
			if !bound {
				q = currentTitleRequestText(messages)
			}
			if json.Unmarshal([]byte(call.Function.Arguments), &a) != nil || !allowed(q) || !allowed(a.Quote) || !matchesCurrentUserRequest(ctx, a.Quote, messages) {
				return registeredToolResult{}, fmt.Errorf("explicit current instruction required for %s", name)
			}
			if id := linkedImageID(a.ID); id != "" {
				a.ID = id
			}
			items, err := s.sessionImageAttachmentsForContext(ctx, session)
			if err != nil {
				return registeredToolResult{}, err
			}
			if a.ID == "latest_generated" {
				a.ID = lastGeneratedImage(ctx, session)
			}
			image, ok := items[a.ID]
			if !ok || !talkImagePath.MatchString(image.URL) || image.URL != "/api/images/"+a.ID {
				return registeredToolResult{}, fmt.Errorf("select an unambiguous image in this conversation using attachment_read")
			}
			if _, err = s.imageEvidence(a.ID, "avatar", "", items); err != nil {
				return registeredToolResult{}, err
			}
			s.runtimeMu.Lock()
			defer s.runtimeMu.Unlock()
			if err = ctx.Err(); err != nil {
				return registeredToolResult{}, err
			}
			cfg, _ := s.snapshot()
			url, crop := &cfg.Appearance.AssistantAvatar, &cfg.Appearance.AssistantCrop
			old, oldCrop := initial.Appearance.AssistantAvatar, initial.Appearance.AssistantCrop
			if user {
				url, crop = &cfg.Appearance.UserAvatar, &cfg.Appearance.UserCrop
				old, oldCrop = initial.Appearance.UserAvatar, initial.Appearance.UserCrop
			}
			if applied || *url != old || *crop != oldCrop {
				return registeredToolResult{}, fmt.Errorf("avatar already changed; keep the current selection")
			}
			changed := *url != image.URL
			if changed {
				if err = config.SaveAvatar(s.configPath, cfg, image.URL, user); err != nil {
					return registeredToolResult{}, err
				}
				*url = image.URL
				*crop = config.DefaultAvatarCrop()
				s.mu.Lock()
				s.cfg.Appearance = cfg.Appearance
				s.mu.Unlock()
			}
			applied = true
			result := map[string]any{"session_id": session, "changed": changed, "url": image.URL}
			if emit != nil {
				_ = emit(name, result)
			}
			b, _ := json.Marshal(result)
			reply := registeredToolResult{Result: string(b)}
			if avatarOnly(q) {
				reply.FinalContent = label + " 프로필 사진을 변경했습니다."
				if !changed {
					reply.FinalContent = "이미 " + label + " 프로필 사진으로 설정된 이미지입니다."
				}
			}
			return reply, nil
		})
	}
}

// "Latest" is relative to the selected branch. An uploaded size example
// cannot displace a generated image. Reject multi-image ambiguity.
func lastGeneratedImage(ctx context.Context, session string) string {
	req, _ := ctx.Value(attachmentRequestKey{}).(*attachmentRequest)
	if req == nil || req.sessionID != session {
		return ""
	}
	req.mu.Lock()
	defer req.mu.Unlock()
	var newest int64
	id := ""
	for _, x := range req.inputs {
		if x.Origin != "assistant" || !strings.HasPrefix(x.Attachment.MIME, "image/") || x.MessageID < newest {
			continue
		}
		if newest == x.MessageID && id != x.Attachment.ID {
			id = ""
			continue
		}
		newest = x.MessageID
		id = x.Attachment.ID
	}
	return id
}

// Route only direct, unambiguous current-turn requests. A separate generation
// request stays in the normal loop after the confirmed profile change.
var directAvatar = regexp.MustCompile(`(?i)^(?:(?:지금거|지금 거|이거)\s*좋네[.! ]*)?(?:(?:방금\s*)?(?:첨부한|올린|생성(?:한|된)?|만든|마지막|직전|방금|지금|이)\s*(?:이미지|사진|그림|거)(?:를|을|로|으로|걸로)?\s*)?(?:너의|니|네|AI|너|스파크톡|sparktalk|내|제|나의|사용자)\s*(?:프로필(?:\s*사진)?|아바타|프사)\s*(?:으로|로|을|를|에)?\s*(?:바꿔|설정|적용|교체|지정|등록|변경|추가|해)(?:\s*(?:줘|주세요|해줘|해라|하라|라))?[.!~ ]*$`)

func avatarOnly(q string) bool {
	return directAvatar.MatchString(strings.TrimSpace(q)) || englishUserAvatar.MatchString(strings.TrimSpace(q))
}
func directAvatarCall(ctx context.Context, session, q string) *llm.ToolCall {
	if !explicitAvatarChange(q) {
		return nil
	}
	combined, _, ok := strings.Cut(q, "교체하고")
	if !avatarOnly(q) && !(ok && avatarOnly(combined+"교체") && strings.Contains(q, "비율")) {
		return nil
	}
	req, _ := ctx.Value(attachmentRequestKey{}).(*attachmentRequest)
	if req == nil || req.sessionID != session {
		return nil
	}
	id := lastGeneratedImage(ctx, session)
	if len(req.linked) == 1 {
		id = req.linked[0]
	} else if len(req.linked) > 1 {
		return nil
	}
	if req.multipleUploads && len(req.linked) == 0 {
		return nil
	}
	if req.uploadID != "" && len(req.linked) == 0 && req.ratioExample == "" {
		if !avatarOnly(q) || strings.Contains(q, "생성") || strings.Contains(q, "만든") || strings.Contains(q, "직전") || strings.Contains(q, "마지막") {
			return nil
		}
		id = req.uploadID
	}
	if id == "" {
		return nil
	}
	b, _ := json.Marshal(map[string]string{"image_id": id, "user_request": q})
	name := "assistant_avatar"
	if userAvatarChange(q) {
		name = "user_avatar"
	}
	return &llm.ToolCall{ID: "apply-avatar", Type: "function", Function: llm.FunctionCall{Name: name, Arguments: string(b)}}
}
