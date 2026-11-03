package sourcebook

import (
	"bytes"
	"encoding/json"
	"image"
	"image/png"
	"strings"
	"testing"
)

func digitizedFixture(t *testing.T) map[string][]byte {
	t.Helper()
	marshal := func(v any) []byte {
		data, err := json.Marshal(v)
		if err != nil {
			t.Fatal(err)
		}
		return data
	}
	var pngData bytes.Buffer
	if err := png.Encode(&pngData, image.NewRGBA(image.Rect(0, 0, 2, 2))); err != nil {
		t.Fatal(err)
	}
	asset := pngData.Bytes()
	assetPath := "assets/" + digest(asset) + ".png"
	page := marshal(map[string]any{"number": 1, "original_page": assetPath, "assets": []any{map[string]any{"path": assetPath, "sha256": digest(asset)}}, "ordered_blocks": []any{
		map[string]any{"stable_id": "p1-text", "kind": "text", "text": "A full source paragraph.", "original_crop": assetPath},
		map[string]any{"stable_id": "p1-formula", "kind": "formula", "latex": `Y(x+1)=Y(x)+h`, "equation_label": "4.8", "original_crop": assetPath},
	}})
	original := []byte("PDF fixture")
	manifest := marshal(map[string]any{"format": "sparktalk-digitized-document", "schema_version": 1, "status": "extracted", "complete_source": true, "quality": "needs_review",
		"source": map[string]any{"original_name": "book.pdf", "sha256": digest(original), "page_count": 1}, "selected_pages": []int{1},
		"pages": map[string]any{"1": map[string]any{"path": "pages/000001.json", "sha256": digest(page), "status": "completed"}}})
	return map[string][]byte{"manifest.json": manifest, "original.pdf": original, "pages/000001.json": page, assetPath: asset}
}

func TestDigitizedTranslationPreservesFormulaAndOriginalImage(t *testing.T) {
	b, err := Parse(archiveFixture(digitizedFixture(t)), "application/zip", "", nil)
	if err != nil {
		t.Fatal(err)
	}
	if b.Incomplete || len(b.Assets) != 1 || len(b.Warnings) == 0 {
		t.Fatalf("coverage/assets/warnings: %+v", b)
	}
	slots := b.TranslationSlots()
	if len(slots) != 1 || strings.Contains(b.Text, "Y(x+1)") {
		t.Fatalf("formula became translatable text: %+v", slots)
	}
	output, err := b.HTML(map[string]string{slots[0].ID: "번역된 문단."}, true)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"번역된 문단.", "Y(x+1)=Y(x)+h", "(4.8)", "data:image/png;base64,"} {
		if !bytes.Contains(output, []byte(want)) {
			t.Fatalf("lost %q: %s", want, output)
		}
	}
}

func TestDigitizedArchiveRejectsMissingOrCorruptProvenance(t *testing.T) {
	for _, target := range []string{"original.pdf", "pages/000001.json", "asset"} {
		t.Run(target, func(t *testing.T) {
			files := digitizedFixture(t)
			key := target
			if target == "asset" {
				for name := range files {
					if strings.HasPrefix(name, "assets/") {
						key = name
					}
				}
			}
			files[key] = []byte("corrupt")
			if _, err := Parse(archiveFixture(files), "application/zip", "", nil); err == nil {
				t.Fatal("accepted corrupt source provenance")
			}
		})
	}
}

func TestDigitizedArchiveDoesNotPromotePartialSource(t *testing.T) {
	files := digitizedFixture(t)
	var m map[string]any
	json.Unmarshal(files["manifest.json"], &m)
	m["complete_source"] = false
	m["source"].(map[string]any)["page_count"] = 2
	files["manifest.json"], _ = json.Marshal(m)
	b, err := Parse(archiveFixture(files), "application/zip", "", nil)
	if err != nil || !b.Incomplete {
		t.Fatalf("partial extraction became complete: %+v %v", b, err)
	}
	m["complete_source"] = true
	files["manifest.json"], _ = json.Marshal(m)
	if _, err := Parse(archiveFixture(files), "application/zip", "", nil); err == nil {
		t.Fatal("false full-coverage claim accepted")
	}
}

func TestDigitizedTableCellsAreTranslatedWithSpans(t *testing.T) {
	files := digitizedFixture(t)
	var page, manifest map[string]any
	json.Unmarshal(files["pages/000001.json"], &page)
	json.Unmarshal(files["manifest.json"], &manifest)
	crop := page["original_page"]
	page["ordered_blocks"] = append(page["ordered_blocks"].([]any), map[string]any{
		"stable_id": "table", "kind": "table", "original_crop": crop, "table_cells": map[string]any{
			"num_rows": 2, "num_cols": 2, "table_cells": []any{
				map[string]any{"start_row_offset_idx": 0, "start_col_offset_idx": 0, "row_span": 1, "col_span": 2, "text": "Spanning header", "column_header": true},
				map[string]any{"start_row_offset_idx": 1, "start_col_offset_idx": 0, "row_span": 1, "col_span": 1, "text": "First cell"},
				map[string]any{"start_row_offset_idx": 1, "start_col_offset_idx": 1, "row_span": 1, "col_span": 1, "text": "Second cell"},
			},
		},
	})
	files["pages/000001.json"], _ = json.Marshal(page)
	manifest["pages"].(map[string]any)["1"].(map[string]any)["sha256"] = digest(files["pages/000001.json"])
	files["manifest.json"], _ = json.Marshal(manifest)
	b, err := Parse(archiveFixture(files), "application/zip", "", nil)
	if err != nil {
		t.Fatal(err)
	}
	slots := b.TranslationSlots()
	if len(slots) != 4 {
		t.Fatalf("table text lost: %+v", slots)
	}
	values := map[string]string{}
	for _, slot := range slots {
		values[slot.ID] = "번역 " + slot.Text
	}
	output, err := b.HTML(values, true)
	if err != nil || !bytes.Contains(output, []byte(`colspan="2"`)) || !bytes.Contains(output, []byte("번역 Second cell")) {
		t.Fatalf("table rendering: %s %v", output, err)
	}
}

func TestDigitizedDiskReaderStreamsOriginalWithoutWholeBundleBuffering(t *testing.T) {
	files := digitizedFixture(t)
	original := bytes.Repeat([]byte("x"), (32<<20)+1)
	files["original.pdf"] = original
	var manifest map[string]any
	json.Unmarshal(files["manifest.json"], &manifest)
	manifest["source"].(map[string]any)["sha256"] = digest(original)
	files["manifest.json"], _ = json.Marshal(manifest)
	raw := archiveFixture(files)
	book, err := ParseDigitizedReader(bytes.NewReader(raw), int64(len(raw)))
	if err != nil {
		t.Fatal(err)
	}
	if book.Text != "A full source paragraph." || len(book.Assets) != 1 {
		t.Fatalf("streamed bundle lost content: %+v", book)
	}
}

func TestDigitizedInlineMathStaysOutsideTranslation(t *testing.T) {
	files := digitizedFixture(t)
	var page map[string]any
	if err := json.Unmarshal(files["pages/000001.json"], &page); err != nil {
		t.Fatal(err)
	}
	page["ordered_blocks"].([]any)[0].(map[string]any)["text"] = `Voltage $V=IR$ remains stable; \(I=\frac{V}{R}\) is preserved.`
	files["pages/000001.json"], _ = json.Marshal(page)
	var manifest map[string]any
	json.Unmarshal(files["manifest.json"], &manifest)
	manifest["pages"].(map[string]any)["1"].(map[string]any)["sha256"] = digest(files["pages/000001.json"])
	files["manifest.json"], _ = json.Marshal(manifest)
	b, err := Parse(archiveFixture(files), "application/zip", "", nil)
	if err != nil {
		t.Fatal(err)
	}
	translated := map[string]string{}
	for _, slot := range b.TranslationSlots() {
		if strings.Contains(slot.Text, "V=IR") || strings.Contains(slot.Text, `\frac`) {
			t.Fatalf("inline math in translation: %q", slot.Text)
		}
		translated[slot.ID] = "번역 " + slot.Text
	}
	output, err := b.HTML(translated, true)
	if err != nil {
		t.Fatal(err)
	}
	for _, formula := range []string{`$V=IR$`, `\(I=\frac{V}{R}\)`} {
		if !bytes.Contains(output, []byte(formula)) {
			t.Fatalf("lost inline formula %q", formula)
		}
	}
}

func TestDigitizedHeadingSurvivesTranslation(t *testing.T) {
	files := digitizedFixture(t)
	var page, manifest map[string]any
	json.Unmarshal(files["pages/000001.json"], &page)
	block := page["ordered_blocks"].([]any)[0].(map[string]any)
	block["kind"] = "heading"
	block["heading_level"] = 2
	files["pages/000001.json"], _ = json.Marshal(page)
	json.Unmarshal(files["manifest.json"], &manifest)
	manifest["pages"].(map[string]any)["1"].(map[string]any)["sha256"] = digest(files["pages/000001.json"])
	files["manifest.json"], _ = json.Marshal(manifest)
	raw := archiveFixture(files)
	book, err := ParseDigitizedReader(bytes.NewReader(raw), int64(len(raw)))
	if err != nil {
		t.Fatal(err)
	}
	slots := book.TranslationSlots()
	output, err := book.HTML(map[string]string{slots[0].ID: "번역된 제목"}, true)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(output, []byte("<h2>")) || !bytes.Contains(output, []byte("번역된 제목")) {
		t.Fatalf("heading structure lost: %s", output)
	}
}
