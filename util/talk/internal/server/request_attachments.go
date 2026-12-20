package server

import (
	"context"
	"net/netip"
	"net/url"
	"regexp"
	"sort"
	"strings"
	"sync"

	"sparktalk/internal/db"
)

type attachmentRequestKey struct{}

type conversationAttachment struct {
	Attachment db.Attachment
	Origin     string
	MessageID  int64
	Index      int
}

// The selected retry/edit branch is immutable during completion. Tool outputs
// are added separately so every stage can use them before the response commits.
type attachmentRequest struct {
	mu                        sync.Mutex
	sessionID                 string
	ratioSource, ratioExample string
	uploadID                  string
	multipleUploads           bool
	linked                    []string
	inputs                    []conversationAttachment
	outputs                   []conversationAttachment
}

func withRequestAttachments(ctx context.Context, sessionID string, messages []db.Message) context.Context {
	request := &attachmentRequest{sessionID: sessionID}
	request.ratioSource, request.ratioExample = ratioExample(messages)
	for _, message := range messages {
		for index, attachment := range message.Attachments {
			request.inputs = append(request.inputs, conversationAttachment{attachment, message.Role, message.ID, index + 1})
		}
	}
	// Only the latest human request may opt an older generated image back in.
	if i := len(messages) - 1; i >= 0 && messages[i].Role == "user" && messages[i].SessionID == sessionID {
		request.multipleUploads = len(messages[i].Attachments) > 1
		if len(messages[i].Attachments) == 1 && strings.HasPrefix(messages[i].Attachments[0].MIME, "image/") {
			request.uploadID = messages[i].Attachments[0].ID
		}
		ids := linkedImageIDs(userTurnContent(messages[i]))
		if len(ids) > 0 {
			request.includeLinkedImages(messages[:i+1], ids)
		}
	}
	return context.WithValue(ctx, attachmentRequestKey{}, request)
}

func (r *attachmentRequest) includeLinkedImages(messages []db.Message, ids []string) {
	wanted := make(map[string]bool, len(ids))
	for _, id := range ids {
		wanted[id] = true
	}
	found := map[string]conversationAttachment{}
	for _, m := range messages {
		if m.SessionID != r.sessionID {
			continue
		}
		collect := func(items []db.Attachment) {
			for j, a := range items {
				if wanted[a.ID] && a.URL == "/api/images/"+a.ID && strings.HasPrefix(a.MIME, "image/") {
					found[a.ID] = conversationAttachment{a, m.Role, m.ID, j + 1}
				}
			}
		}
		collect(m.Attachments)
		if m.Role == "assistant" {
			for _, v := range m.Variants {
				collect(v.Attachments)
			}
		}
	}
	for _, id := range ids {
		if item, ok := found[id]; ok {
			r.inputs = append(r.inputs, item)
			r.linked = append(r.linked, id)
		}
	}
}

func recordRequestAttachments(ctx context.Context, sessionID, origin string, attachments []db.Attachment) {
	request, ok := ctx.Value(attachmentRequestKey{}).(*attachmentRequest)
	if !ok || request.sessionID != sessionID {
		return
	}
	request.mu.Lock()
	defer request.mu.Unlock()
	for _, attachment := range attachments {
		request.outputs = append(request.outputs, conversationAttachment{attachment, origin, 0, len(request.outputs) + 1})
	}
}

func (s *Server) conversationAttachments(ctx context.Context, sessionID string) ([]conversationAttachment, error) {
	var candidates []conversationAttachment
	if request, ok := ctx.Value(attachmentRequestKey{}).(*attachmentRequest); ok && request.sessionID == sessionID {
		request.mu.Lock()
		candidates = append(candidates, request.inputs...)
		candidates = append(candidates, request.outputs...)
		request.mu.Unlock()
	} else {
		messages, err := s.db.Messages(sessionID)
		if err != nil {
			return nil, err
		}
		for _, message := range messages {
			for index, attachment := range message.Attachments {
				candidates = append(candidates, conversationAttachment{attachment, message.Role, message.ID, index + 1})
			}
		}
	}
	// Direct image tool execution and resumed workflows also retain generated
	// images here. Include them even when they have not passed through a registry.
	if images, ok := ctx.Value(turnImageKey{}).(*turnImages); ok && images.sessionID == sessionID {
		images.mu.Lock()
		ids := make([]string, 0, len(images.items))
		for id := range images.items {
			ids = append(ids, id)
		}
		sort.Strings(ids)
		for index, id := range ids {
			candidates = append(candidates, conversationAttachment{images.items[id], "generated_this_turn", 0, index + 1})
		}
		images.mu.Unlock()
	}
	seen := make(map[string]bool)
	items := make([]conversationAttachment, 0, len(candidates))
	for _, item := range candidates {
		if item.Attachment.ID != "" && !seen[item.Attachment.ID] {
			items = append(items, item)
			seen[item.Attachment.ID] = true
		}
	}
	return items, nil
}

func (s *Server) sessionImageAttachmentsForContext(ctx context.Context, sessionID string) (map[string]db.Attachment, error) {
	attachments, err := s.conversationAttachments(ctx, sessionID)
	if err != nil {
		return nil, err
	}
	items := make(map[string]db.Attachment)
	for _, item := range attachments {
		if strings.HasPrefix(item.Attachment.MIME, "image/") {
			items[item.Attachment.ID] = item.Attachment
		}
	}
	return items, nil
}

// Treat a Talk URL as an attachment identifier only. Never fetch it. Membership
// is checked against structured metadata, never links in assistant prose.
var talkImagePath = regexp.MustCompile(`^/api/images/([0-9a-f]{32})$`)
var talkImageLink = regexp.MustCompile(`(?:^|[[:space:]<("'])((?:https?://[^/[:space:]]+)?/api/images/[0-9a-f]{32})`)

func linkedImageID(value string) string {
	u, err := url.Parse(value)
	if err != nil || u.User != nil || u.RawPath != "" || (u.Host == "" && u.Scheme != "") {
		return ""
	}
	if u.Host != "" {
		if u.Scheme != "http" && u.Scheme != "https" {
			return ""
		}
		ip, _ := netip.ParseAddr(u.Hostname())
		if u.Hostname() != "localhost" && !ip.IsLoopback() && !ip.IsPrivate() {
			return ""
		}
	}
	if match := talkImagePath.FindStringSubmatch(u.Path); match != nil {
		return match[1]
	}
	return ""
}

func linkedImageIDs(text string) []string {
	var ids []string
	seen := map[string]bool{}
	for _, loc := range talkImageLink.FindAllStringSubmatchIndex(text, 32) {
		if loc[3] < len(text) && !strings.ContainsRune(" \t\r\n?#>),.\"'!", rune(text[loc[3]])) {
			continue
		}
		if id := linkedImageID(text[loc[2]:loc[3]]); id != "" && !seen[id] {
			ids = append(ids, id)
			seen[id] = true
		}
	}
	return ids
}

func linkedImagePrompt(ctx context.Context, sessionID string) string {
	req, _ := ctx.Value(attachmentRequestKey{}).(*attachmentRequest)
	if req == nil || req.sessionID != sessionID || len(req.linked) == 0 {
		return ""
	}
	return "The current user linked these existing Talk image IDs in order: " + strings.Join(req.linked, ", ") + ". Use attachment_read for inspection or image_generate with the linked source_image_id for edits. Do not fetch these links via web, media_import, or SSH. Do not substitute a later retry."
}
