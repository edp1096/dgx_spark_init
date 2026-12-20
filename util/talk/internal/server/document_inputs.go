package server

import (
	"bytes"
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"net/url"
	"path"
	"regexp"
	"strings"
	"time"

	"sparktalk/internal/db"
	"sparktalk/internal/llm"
	"sparktalk/internal/sourcebook"
	"sparktalk/internal/webtools"
)

var documentQuotedText = regexp.MustCompile("(?s)```.*?```|`[^`]*`|\"[^\"]*\"|“[^”]*”|「[^」]*」")

var explicitDocumentTranslation = regexp.MustCompile(`(?i)번역\s*(?:해|하|을|부탁|$)|\btranslate\b|\btranslation\b`)
var documentNarrowScope = regexp.MustCompile(`(?i)\d+\s*(?:쪽|페이지|장|절)|(?:chapter|page|paragraph|sentence|passage)\s*\d+|(?:this|that|selected|first|second|last)\s+(?:chapter|page|paragraph|sentence|passage)|발췌|문장만|부분만`)
var documentOutputFormat = regexp.MustCompile(`(?i)\b(docx|pdf|hwpx|hwp)\s*(?:로|파일로|형식으로)|(?:to|as|output)\s+(?:a\s+)?(docx|pdf|hwpx|hwp)\b`)

func documentContainerName(name string) bool {
	switch strings.ToLower(path.Ext(name)) {
	case ".epub", ".docx", ".odt", ".hwp", ".hwpx":
		return true
	}
	return false
}

func documentRequestURLs(request string) []string {
	var out []string
	seen := map[string]bool{}
	for _, match := range userURLPattern.FindAllString(request, -1) {
		u := trimURLPunctuation(match)
		if !seen[u] {
			out = append(out, u)
			seen[u] = true
		}
	}
	return out
}

func directDocumentTranslation(request string) bool {
	text := strings.ToLower(documentQuotedText.ReplaceAllString(userURLPattern.ReplaceAllString(request, " "), " "))
	if strings.Contains(strings.ReplaceAll(text, " ", ""), "번역하지") {
		return false
	}
	for _, negative := range []string{"번역하지", "번역하지는", "번역 말고", "번역은 하지", "번역하지마", "don't translate", "do not translate", "번역하는 방법", "번역해줘라고", "번역하라고", "번역 방법", "번역 기능", "번역 오류", "번역 상태", "번역 취소", "번역 중지", "번역 재개"} {
		if strings.Contains(text, negative) {
			return false
		}
	}
	if !explicitDocumentTranslation.MatchString(text) {
		return false
	}
	if documentNarrowScope.MatchString(text) && !containsAnyDocumentWord(text, "전체", "전부", "모두", "entire", "whole", "full document", "all chapters") {
		return false
	}
	if containsAnyDocumentWord(text, "장만", "쪽만", "페이지만", "문단만") {
		return false
	}
	return true
}

func containsAnyDocumentWord(text string, words ...string) bool {
	for _, w := range words {
		if strings.Contains(text, w) {
			return true
		}
	}
	return false
}

// Clear translation requests bypass generative tool selection for every input
// format. The original bytes never enter the chat prompt or classifier.
func directDocumentRoute(request string, attachments []conversationAttachment, available map[string]db.Attachment) (*llm.ToolCall, error) {
	if !directDocumentTranslation(request) {
		return nil, nil
	}
	urls := documentRequestURLs(request)
	var ids []string
	var latest int64
	for _, a := range attachments {
		if _, ok := available[a.Attachment.ID]; ok && a.Origin == "user" && a.MessageID > latest {
			latest = a.MessageID
		}
	}
	for _, a := range attachments {
		if _, ok := available[a.Attachment.ID]; !ok {
			continue
		}
		named := strings.Contains(userURLPattern.ReplaceAllString(request, " "), a.Attachment.Name)
		if named || len(urls) == 0 && (latest == 0 || a.MessageID == latest) {
			ids = append(ids, a.Attachment.ID)
		}
	}
	if len(ids)+len(urls) == 0 {
		return nil, nil
	}
	if len(ids)+len(urls) > 1 && !containsAnyDocumentWord(strings.ToLower(request), "모두", "전부", "각각", "모든", "둘 다", "both", "all ", "each ") {
		return nil, fmt.Errorf("번역할 원본이 여러 개입니다. 대상 파일·링크를 지정하거나 모두 번역한다고 명시해 주세요")
	}
	format := ""
	if match := documentOutputFormat.FindStringSubmatch(request); match != nil {
		format = strings.ToLower(match[1] + match[2])
	}
	args := documentStart{Action: "start", Kind: "translate", Attachments: ids, URLs: urls, Instructions: request, Format: format}
	raw, _ := json.Marshal(args)
	return &llm.ToolCall{ID: "document_route_" + documentTextHash(request)[:16], Type: "function", Function: llm.FunctionCall{Name: "document_task", Arguments: string(raw)}}, nil
}

func (s *Server) fetchDocumentResource(ctx context.Context, target string) ([]byte, string, string, error) {
	ctx, cancel := context.WithTimeout(ctx, 3*time.Minute)
	defer cancel()
	if s.documentFetch != nil {
		return s.documentFetch(ctx, target, 128<<20)
	}
	return webtools.New(15, 30*time.Second).Resource(ctx, target, 128<<20)
}

func pdfDocumentResult(job db.ExtractionJob) *registeredToolResult {
	raw, _ := json.Marshal(extractionView(job))
	return &registeredToolResult{Result: string(raw), FinalContent: fmt.Sprintf("문서 번역 작업을 저장했습니다. PDF 원본을 구조화한 뒤 번역을 이어갑니다. [진행 상태](%s)", extractionView(job)["progress_url"])}
}

// Resolve input references inside the document tool, never through chat-sized
// previews. PDF extraction is one preprocessing branch of the same entrypoint.
func (s *Server) resolveDocumentInputs(ctx context.Context, session string, a *documentStart) (*registeredToolResult, error) {
	count := len(a.Attachments) + len(a.URLs)
	if count == 0 {
		return nil, nil
	}
	if a.Action != "start" || count > 8 || len(a.Sources) > 0 || a.SourceID != "" {
		return nil, fmt.Errorf("start accepts either saved sources or up to eight attachments/urls, not both")
	}
	if a.Kind != "translate" && a.Kind != "summarize" && a.Kind != "compare" {
		return nil, fmt.Errorf("invalid document task kind")
	}
	switch a.Format {
	case "", "docx", "pdf", "hwp", "hwpx":
	default:
		return nil, fmt.Errorf("unsupported document output format")
	}
	available, err := s.conversationAttachments(ctx, session)
	if err != nil {
		return nil, err
	}
	selected := map[string]db.Attachment{}
	for _, entry := range available {
		selected[entry.Attachment.ID] = entry.Attachment
	}
	// Validate all references before downloading anything or creating jobs.
	request, _ := ctx.Value(sessionTitleRequestKey{}).(string)
	allowedURLs := map[string]bool{}
	for _, u := range documentRequestURLs(request) {
		allowedURLs[u] = true
	}
	seen := map[string]bool{}
	for _, id := range a.Attachments {
		if _, ok := selected[id]; !ok || seen[id] {
			return nil, fmt.Errorf("document attachment is unavailable or duplicated")
		}
		seen[id] = true
	}
	for _, u := range a.URLs {
		if !allowedURLs[u] || seen[u] {
			return nil, fmt.Errorf("document URL must occur in the actual user request and cannot be duplicated")
		}
		seen[u] = true
	}
	var books []struct {
		id   string
		book *sourcebook.Book
		raw  []byte
	}
	var pdf *db.Attachment
	linked := false
	for _, id := range a.Attachments {
		item := selected[id]
		if item.MIME == "application/pdf" || strings.HasSuffix(strings.ToLower(item.Name), ".pdf") {
			copy := item
			pdf = &copy
			continue
		}
		source, book, e := s.attachmentSource(ctx, session, item)
		if e != nil {
			return nil, e
		}
		books = append(books, struct {
			id   string
			book *sourcebook.Book
			raw  []byte
		}{source, book, nil})
	}
	for _, target := range a.URLs {
		if count == 1 && a.Kind != "compare" {
			if id := routedExtractionID(ctx, session, "url:"+target, "en", a.Kind, a.Format, request); id != "" {
				if job, e := s.db.Extraction(session, id); e == nil {
					return pdfDocumentResult(job), nil
				} else if !errors.Is(e, sql.ErrNoRows) {
					return nil, e
				}
			}
		}
		raw, mime, final, e := s.fetchDocumentResource(ctx, target)
		if e != nil {
			return nil, e
		}
		if bytes.HasPrefix(raw, []byte("%PDF-")) || strings.Contains(strings.ToLower(mime), "application/pdf") {
			if count != 1 {
				return nil, fmt.Errorf("PDF 원본이 포함된 요청은 문서별로 시작해 주세요")
			}
			if s.media == nil {
				return nil, fmt.Errorf("document storage unavailable")
			}
			u, _ := url.Parse(final)
			name := path.Base(u.Path)
			if !strings.HasSuffix(strings.ToLower(name), ".pdf") {
				name = "linked-document.pdf"
			}
			item, e := s.media.SaveReader(bytes.NewReader(raw), name, "application/pdf", 128<<20)
			if e != nil {
				return nil, e
			}
			item.SourceURL = target
			pdf = &item
			linked = true
			continue
		}
		book, e := sourcebook.Parse(raw, mime, final, nil)
		if e != nil {
			return nil, e
		}
		id := documentTextHash(session + "/document-url/" + target + "/" + book.Hash)[:32]
		books = append(books, struct {
			id   string
			book *sourcebook.Book
			raw  []byte
		}{id, book, raw})
	}
	if pdf != nil {
		if count != 1 || a.Kind == "compare" {
			return nil, fmt.Errorf("PDF 원본이 포함된 요청은 문서별로 시작해 주세요")
		}
		input := extractionStart{Action: "start", Attachment: pdf.ID, NextKind: a.Kind, Format: a.Format}
		if linked {
			input.Linked = pdf
		}
		job, e := s.extractionAction(ctx, session, input)
		if e != nil {
			return nil, e
		}
		return pdfDocumentResult(job), nil
	}
	for _, source := range books {
		if source.book.Incomplete {
			return nil, fmt.Errorf("문서 전체를 확보하지 못했습니다. 부분 원문으로 전체 번역을 시작하지 않습니다")
		}
		if source.raw != nil {
			if _, e := s.db.Source(session, source.id, false); errors.Is(e, sql.ErrNoRows) {
				if e = s.db.SaveSource(source.id, session, source.book, source.raw); e != nil {
					return nil, e
				}
			} else if e != nil {
				return nil, e
			}
		}
		a.Sources = append(a.Sources, source.id)
	}
	a.URLs = nil
	a.Attachments = nil
	return nil, nil
}
