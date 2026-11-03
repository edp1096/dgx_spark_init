package sourcebook

import (
	"bytes"
	"os"
	"strings"
	"testing"
)

// Set to an actual independent CLI output to verify the cross-language contract
// without checking copyrighted source documents or model weights into the repo.
func TestDigitizedCLIArchiveIntegration(t *testing.T) {
	path := os.Getenv("SPARKTALK_DIGITIZER_ZIP")
	if path == "" {
		t.Skip("set SPARKTALK_DIGITIZER_ZIP to a CLI-generated document.zip")
	}
	file, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil {
		t.Fatal(err)
	}
	b, err := ParseDigitizedReader(file, info.Size())
	if err != nil {
		t.Fatal(err)
	}
	if b.Metadata["source_format"] != "digitized" || len(b.Warnings) == 0 {
		t.Fatalf("digitizer contract not imported: %+v", b.Metadata)
	}
	t.Logf("source: %d text characters, %d blocks, %d preserved illustrations, incomplete=%v", len([]rune(b.Text)), len(b.Blocks), len(b.Assets), b.Incomplete)
	values := map[string]string{}
	for _, slot := range b.TranslationSlots() {
		values[slot.ID] = "번역 " + slot.Text
	}
	output, err := b.HTML(values, true)
	if err != nil {
		t.Fatal(err)
	}
	if len(b.Assets) > 0 && !bytes.Contains(output, []byte("data:image/png;base64,")) {
		t.Fatal("original illustrations were lost")
	}
	if strings.Contains(path, "page100") || strings.Contains(path, "inside-spice-full") {
		if !bytes.Contains(output, []byte("(4.8)")) {
			t.Fatal("actual equation label lost")
		}
		for _, slot := range b.TranslationSlots() {
			if strings.Contains(slot.Text, `\frac`) {
				t.Fatal("actual LaTeX became a translation slot")
			}
		}
	}
}
