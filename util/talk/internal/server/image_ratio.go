package server

import (
	"context"
	"fmt"
	"math"
	"regexp"
	"strings"

	"sparktalk/internal/db"
)

var ratioOnly = regexp.MustCompile(`(?i)(?:이|그|같은|해당|첨부한|올린)\s*(?:이미지|사진|그림)?\s*(?:의|와 같은|처럼)?\s*(?:가로세로|화면)?\s*비율(?:로|만)|(?:비율|종횡비)만\s*(?:참고|참조|따라)|(?:aspect ratio|dimensions) only`)
var ratioContent = regexp.MustCompile(`(?i)합성|얼굴도|스타일도|그림체도|포즈도|구도도|참고하지|참조하지|하지 마|말고|do not|ignore`)

// Only an explicit size example accompanying an earlier, unambiguous
// generated image can replace the normal uploaded-original requirement.
func ratioExample(messages []db.Message) (source, example string) {
	if len(messages) < 2 {
		return
	}
	last := messages[len(messages)-1]
	if last.Role != "user" || len(last.Attachments) != 1 || !strings.HasPrefix(last.Attachments[0].MIME, "image/") {
		return
	}
	text := userTurnContent(last)
	if !ratioOnly.MatchString(text) || ratioContent.MatchString(text) || len(linkedImageIDs(text)) > 0 {
		return
	}
	for i := len(messages) - 2; i >= 0; i-- {
		m := messages[i]
		if m.Role == "user" && len(m.Attachments) > 0 {
			return "", ""
		}
		if m.SessionID != last.SessionID || m.Role != "assistant" {
			continue
		}
		for _, a := range m.Attachments {
			if !strings.HasPrefix(a.MIME, "image/") {
				continue
			}
			if source != "" {
				return "", ""
			}
			source = a.ID
		}
		if source != "" {
			return source, last.Attachments[0].ID
		}
	}
	return "", ""
}

// Restrict repair to one short contiguous omission in an otherwise exact
// 32-character identifier. Never search outside this request's attachments.
func repairImageID(id string, items map[string]db.Attachment) string {
	if v := linkedImageID(id); v != "" {
		id = v
	}
	if _, ok := items[id]; ok || len(id) < 29 || len(id) >= 32 {
		return id
	}
	match := ""
	for candidate := range items {
		if !talkImagePath.MatchString("/api/images/" + candidate) {
			continue
		}
		for i := 8; i <= len(id)-8; i++ {
			if strings.HasPrefix(candidate, id[:i]) && strings.HasSuffix(candidate, id[i:]) {
				if match != "" {
					return id
				}
				match = candidate
				break
			}
		}
	}
	if match != "" {
		return match
	}
	return id
}

func (s *Server) applyImageExample(ctx context.Context, session string, a *imageGenerationArgs, items map[string]db.Attachment) error {
	if a.Operation != "identity_edit" && a.Operation != "reference_generate" {
		return nil
	}
	a.SourceImageID = repairImageID(a.SourceImageID, items)
	for i := range a.ReferenceImages {
		r := &a.ReferenceImages[i]
		r.ImageID = repairImageID(r.ImageID, items)
	}
	req, _ := ctx.Value(attachmentRequestKey{}).(*attachmentRequest)
	if req == nil || req.sessionID != session || req.ratioSource == "" {
		return nil
	}
	if len(a.ReferenceGroups) > 0 || a.HeadTargets != nil || a.MaskImageID != "" {
		return fmt.Errorf("use a single reference for ratio-only changes")
	}
	original, example := req.ratioSource, req.ratioExample
	if a.SourceImageID != "" && a.SourceImageID != original && a.SourceImageID != example {
		return fmt.Errorf("confirm the source image; expected %s", original)
	}
	for _, ref := range a.ReferenceImages {
		if ref.ImageID != original && ref.ImageID != example {
			return fmt.Errorf("unexpected image for ratio change; use %s", original)
		}
	}
	ref, err := s.imageEvidence(example, "size", "", items)
	if err != nil {
		return err
	}
	if _, ok := items[original]; !ok {
		return fmt.Errorf("original image unavailable")
	}
	w, h := ratioCanvas(ref.Width, ref.Height)
	a.Operation = "reference_generate"
	a.Size = fmt.Sprintf("%dx%d", w, h)
	a.SourceImageID = ""
	a.SourceImageDescription = ""
	a.ReferenceImages = []imageReference{{ImageID: original, Description: "Only visual source. Preserve identity, clothing, pose and style. Extend framing to the requested aspect ratio."}}
	return nil
}

// The backend accepts multiples of 16 between 512 and 1024.
func ratioCanvas(w, h int) (int, int) {
	if h > w {
		a, b := ratioCanvas(h, w)
		return b, a
	}
	if h <= 0 {
		return 1024, 1024
	}
	return 1024, max(512, 16*int(math.Round(64*float64(h)/float64(w))))
}
