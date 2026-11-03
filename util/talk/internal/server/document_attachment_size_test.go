package server

import (
	"encoding/json"
	"os"
	"sparktalk/internal/db"
	"sparktalk/internal/media"
	"strings"
	"testing"
)

func TestDocumentInitialTextBudget(t *testing.T) {
	text := strings.Repeat("x", 40000) + "LAST_FILE_END"
	block := documentAttachmentBlock(db.Attachment{ID: "zip", MIME: "application/zip"}, media.DocumentCache{Text: text})
	if !strings.Contains(block, text) || !strings.Contains(block, `truncated="false"`) {
		t.Fatal("small archive truncated")
	}
	for _, mime := range []string{"application/pdf", "application/epub+zip", "text/plain", "text/html"} {
		block = documentAttachmentBlock(db.Attachment{ID: "book", MIME: mime}, media.DocumentCache{Text: strings.Repeat("가", 500000) + "BOOK_TAIL"})
		if strings.Count(block, "가") != 12000 || strings.Contains(block, "BOOK_TAIL") {
			t.Fatal("large document was inserted into chat context")
		}
		if !strings.Contains(block, `offset=0`) || !strings.Contains(block, "document_task") || !strings.Contains(block, "sources: [source_id]") || !strings.Contains(block, `truncated="true"`) {
			t.Fatal("missing whole-document processing route")
		}
	}
}
func TestUploadedZIPTextComplete(t *testing.T) {
	paths := os.Getenv("SPARKTALK_VERIFY_ZIP_CACHES")
	if paths == "" {
		t.Skip("opt-in read-only uploaded ZIP check")
	}
	for _, p := range strings.Split(paths, ":") {
		b, e := os.ReadFile(p)
		if e != nil {
			t.Fatal(e)
		}
		var c media.DocumentCache
		if e = json.Unmarshal(b, &c); e != nil {
			t.Fatal(e)
		}
		block := documentAttachmentBlock(db.Attachment{ID: "verify", MIME: "application/zip"}, c)
		if !strings.Contains(block, strings.TrimSpace(c.Text)) || !strings.Contains(block, `truncated="false"`) {
			t.Fatalf("uploaded ZIP incomplete: %s", p)
		}
		t.Logf("full extracted contents included: %d characters", len([]rune(c.Text)))
	}
}
