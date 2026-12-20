package server

import (
	"context"
	"fmt"
	"strings"

	"sparktalk/internal/db"
	"sparktalk/internal/media"
)

const (
	documentExtractionFingerprint = "sparktalk-document-v2-epub"
	maxDocumentPromptRunes        = 12000
	maxArchivePromptRunes         = 256000
	maxDocumentCacheRunes         = 4_000_000
)

func isDocumentAttachment(item db.Attachment) bool {
	return !strings.HasPrefix(item.MIME, "image/") && !strings.HasPrefix(item.MIME, "audio/") && !strings.HasPrefix(item.MIME, "video/")
}

func (s *Server) extractDocumentAttachment(ctx context.Context, item db.Attachment) (media.DocumentCache, error) {
	if cached, ok, err := s.media.LoadDocument(item.ID, documentExtractionFingerprint); err == nil && ok {
		return cached, nil
	}
	s.documentMu.Lock()
	defer s.documentMu.Unlock()
	if cached, ok, err := s.media.LoadDocument(item.ID, documentExtractionFingerprint); err == nil && ok {
		return cached, nil
	}
	if err := ctx.Err(); err != nil {
		return media.DocumentCache{}, err
	}
	if hancomFormat(item) == "hwp" {
		source, err := s.hancomRequest(ctx, item, "inspect", "", nil)
		if err != nil {
			return media.DocumentCache{}, err
		}
		var lines []string
		for _, seg := range source.Segments {
			if seg.Text != "" {
				lines = append(lines, seg.Text)
			}
		}
		cached := media.DocumentCache{Fingerprint: documentExtractionFingerprint, Text: strings.Join(lines, "\n"), PageCount: source.PageCount}
		if cached.Text == "" {
			return media.DocumentCache{}, fmt.Errorf("읽을 수 있는 한글 본문이 없습니다")
		}
		return cached, s.media.SaveDocument(item.ID, cached)
	}
	file, err := s.media.Open(item)
	if err != nil {
		return media.DocumentCache{}, fmt.Errorf("open document %s: %w", item.Name, err)
	}
	path := file.Name()
	file.Close()
	pages, err := s.knowledgeIndex.Extract(path, item.MIME)
	if err != nil {
		return media.DocumentCache{}, fmt.Errorf("extract document %s: %w", item.Name, err)
	}
	var output strings.Builder
	for _, page := range pages {
		text := strings.TrimSpace(page.Text)
		if text == "" {
			continue
		}
		fmt.Fprintf(&output, "[page %d]\n%s\n\n", page.Number, text)
		if output.Len() > maxDocumentCacheRunes*4 {
			break
		}
	}
	text, _ := truncateCollectedText(output.String(), maxDocumentCacheRunes)
	if strings.TrimSpace(text) == "" {
		return media.DocumentCache{}, fmt.Errorf("document %s contains no usable text", item.Name)
	}
	cached := media.DocumentCache{Fingerprint: documentExtractionFingerprint, Text: text, PageCount: len(pages)}
	if err := s.media.SaveDocument(item.ID, cached); err != nil {
		return media.DocumentCache{}, fmt.Errorf("cache document %s: %w", item.Name, err)
	}
	return cached, nil
}

func documentAttachmentBlock(item db.Attachment, cached media.DocumentCache) string {
	limit := maxDocumentPromptRunes
	if item.MIME == "application/zip" || item.MIME == "application/x-zip-compressed" || strings.HasSuffix(strings.ToLower(item.Name), ".zip") {
		// Source-code bundles retain their existing inspection budget. Books
		// stay on disk and are processed by the document worker in chunks.
		limit = maxArchivePromptRunes
	}
	text, truncated := truncateCollectedText(cached.Text, limit)
	guidance := ""
	if truncated {
		guidance = fmt.Sprintf("\n<attachment_read_required>Only the first %d characters are shown; the uploaded document remains in storage. For requested whole-document translation or summary, call attachment_read(attachment_id=%q, offset=0) once to obtain source_id, then start document_task with sources: [source_id]. The worker reads and splits the complete source; do not page the entire book into chat or write its translation through code_project. For passage-specific questions, use attachment_read and its returned next_offset as needed. Preview and source offsets may differ; start at offset=0. Truncation here is NOT a missing or corrupt file.</attachment_read_required>", limit, item.ID)
	}
	return fmt.Sprintf("<document_attachment attachment_id=%q filename=%q type=%q pages=%q truncated=%q>\n%s\n</document_attachment>%s",
		item.ID, item.Name, item.MIME, fmt.Sprint(cached.PageCount), fmt.Sprint(truncated), text, guidance)
}
