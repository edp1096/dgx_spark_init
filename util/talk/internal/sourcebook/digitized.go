package sourcebook

import (
	"bytes"
	"encoding/json"
	"fmt"
	"image"
	"path"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"unicode/utf8"
)

// digitizedArchive imports the independent extractor's checkpoints directly.
// Formulas and original images never become translation slots.
func (b *Book) digitizedArchive(raw []byte, read func(string) ([]byte, error), originalChecks ...func(string) error) (bool, error) {
	var manifest struct {
		Format   string `json:"format"`
		Version  int    `json:"schema_version"`
		Complete bool   `json:"complete_source"`
		Status   string `json:"status"`
		Quality  string `json:"quality"`
		Source   struct {
			Name  string `json:"original_name"`
			Hash  string `json:"sha256"`
			Pages int    `json:"page_count"`
		} `json:"source"`
		Selected []int `json:"selected_pages"`
		Pages    map[string]struct {
			Path   string `json:"path"`
			Hash   string `json:"sha256"`
			Status string `json:"status"`
		} `json:"pages"`
	}
	var header struct {
		Format string `json:"format"`
	}
	if err := json.Unmarshal(raw, &header); err != nil {
		if bytes.Contains(raw, []byte(`"sparktalk-digitized-document"`)) {
			return true, fmt.Errorf("invalid digitized manifest: %w", err)
		}
		return false, nil
	}
	if header.Format != "sparktalk-digitized-document" {
		return false, nil
	}
	if err := json.Unmarshal(raw, &manifest); err != nil {
		return true, fmt.Errorf("invalid digitized manifest: %w", err)
	}
	if manifest.Version != 1 || manifest.Status != "extracted" || manifest.Source.Pages < 1 || len(manifest.Selected) == 0 {
		return true, fmt.Errorf("unsupported or unfinished digitized document")
	}
	if manifest.Complete && len(manifest.Selected) != manifest.Source.Pages {
		return true, fmt.Errorf("digitized document claims missing pages are complete")
	}
	if len(originalChecks) > 0 {
		if err := originalChecks[0](manifest.Source.Hash); err != nil {
			return true, err
		}
	} else {
		original, err := read("original.pdf")
		if err != nil || digest(original) != manifest.Source.Hash {
			return true, fmt.Errorf("digitized original is missing or corrupt")
		}
	}
	b.Title = manifest.Source.Name
	b.Incomplete = !manifest.Complete
	b.Metadata = map[string]any{"source_format": "digitized", "extraction_quality": manifest.Quality, "original_sha256": manifest.Source.Hash, "page_count": manifest.Source.Pages}
	b.Warnings = append(b.Warnings, "Digitized text requires review against original pages; OCR may omit or alter content.")
	assets := map[string]string{}
	totalBytes := 0
	previous := 0
	for _, number := range manifest.Selected {
		if number <= previous || number > manifest.Source.Pages || manifest.Complete && number != previous+1 {
			return true, fmt.Errorf("digitized page order or coverage is invalid")
		}
		previous = number
		entry, ok := manifest.Pages[fmt.Sprint(number)]
		if !ok || entry.Status != "completed" || entry.Path != fmt.Sprintf("pages/%06d.json", number) {
			return true, fmt.Errorf("digitized page checkpoint is missing")
		}
		pageRaw, err := read(entry.Path)
		if err != nil || digest(pageRaw) != entry.Hash {
			return true, fmt.Errorf("digitized page checkpoint is corrupt")
		}
		var page struct {
			Number   int    `json:"number"`
			Original string `json:"original_page"`
			Assets   []struct {
				Path string `json:"path"`
				Hash string `json:"sha256"`
			} `json:"assets"`
			Blocks []struct {
				ID           string          `json:"stable_id"`
				HeadingLevel int             `json:"heading_level"`
				Kind         string          `json:"kind"`
				Text         string          `json:"text"`
				Latex        string          `json:"latex"`
				Label        string          `json:"equation_label"`
				Crop         string          `json:"original_crop"`
				Table        *digitizedTable `json:"table_cells"`
			} `json:"ordered_blocks"`
		}
		if json.Unmarshal(pageRaw, &page) != nil || page.Number != number {
			return true, fmt.Errorf("invalid digitized page")
		}
		// Validate every referenced original crop, even when it will not be embedded
		// in the translated output. No missing image is silently accepted.
		pageAssets := map[string]bool{}
		for _, asset := range page.Assets {
			if asset.Path != "assets/"+asset.Hash+".png" || len(asset.Hash) != 64 || path.Clean(asset.Path) != asset.Path {
				return true, fmt.Errorf("invalid digitized asset path")
			}
			data, err := read(asset.Path)
			if err != nil || digest(data) != asset.Hash {
				return true, fmt.Errorf("digitized asset is missing or corrupt")
			}
			if len(data) > MaxAssetBytes {
				return true, fmt.Errorf("digitized asset exceeds limit")
			}
			cfg, kind, err := image.DecodeConfig(bytes.NewReader(data))
			if err != nil || kind != "png" || cfg.Width <= 0 || cfg.Height <= 0 || int64(cfg.Width)*int64(cfg.Height) > 80_000_000 {
				return true, fmt.Errorf("invalid digitized image")
			}
			pageAssets[asset.Path] = true
		}
		if !pageAssets[page.Original] {
			return true, fmt.Errorf("digitized original page is missing")
		}
		section := &Node{Tag: "section", Attr: map[string]string{"id": fmt.Sprintf("page-%d", number)}}
		b.Root.Children = append(b.Root.Children, section)
		for _, block := range page.Blocks {
			if !pageAssets[block.Crop] {
				return true, fmt.Errorf("digitized block crop is missing")
			}
			if block.Kind == "formula" || block.Kind == "picture" || block.Kind == "table" {
				id := assets[block.Crop]
				if id == "" {
					data, err := read(block.Crop)
					if err != nil {
						return true, err
					}
					if len(b.Assets) >= 4096 || totalBytes+len(data) > MaxAssetsBytes {
						return true, fmt.Errorf("digitized illustrations exceed source limits")
					}
					totalBytes += len(data)
					id = fmt.Sprintf("a%d", len(b.Assets)+1)
					assets[block.Crop] = id
					b.Assets = append(b.Assets, Asset{ID: id, MIME: "image/png", Hash: digest(data), Size: len(data), Data: data})
				}
				section.Children = append(section.Children, &Node{Tag: "img", Asset: id})
			}
			if block.Kind == "formula" {
				if block.Latex != "" {
					section.Children = append(section.Children, &Node{Tag: "pre", Children: []*Node{{Text: block.Latex}}})
				}
				if block.Label != "" {
					section.Children = append(section.Children, &Node{Tag: "span", Children: []*Node{{Text: "(" + block.Label + ")"}}})
				}
			} else if block.Kind == "table" {
				if block.Table == nil {
					return true, fmt.Errorf("digitized table cells are missing")
				}
				table, err := b.digitizedTableNode(block.Table, number)
				if err != nil {
					return true, err
				}
				section.Children = append(section.Children, table)
			} else if strings.TrimSpace(block.Text) != "" {
				if b.chars+utf8.RuneCountInString(block.Text)+1 > MaxText {
					return true, fmt.Errorf("digitized text exceeds source limit")
				}
				children, err := b.digitizedTextNodes(block.Text, block.Kind, number)
				if err != nil {
					return true, err
				}
				tag := "p"
				if block.Kind == "heading" {
					level := block.HeadingLevel
					if level < 1 || level > 6 {
						return true, fmt.Errorf("invalid digitized heading level")
					}
					tag = fmt.Sprintf("h%d", level)
				}
				section.Children = append(section.Children, &Node{Tag: tag, Children: children})
			}
		}
	}
	return true, nil
}

type digitizedTable struct {
	Rows  int `json:"num_rows"`
	Cols  int `json:"num_cols"`
	Cells []struct {
		Row     int    `json:"start_row_offset_idx"`
		Col     int    `json:"start_col_offset_idx"`
		RowSpan int    `json:"row_span"`
		ColSpan int    `json:"col_span"`
		Text    string `json:"text"`
		Header  bool   `json:"column_header"`
	} `json:"table_cells"`
}

func (b *Book) digitizedTableNode(table *digitizedTable, page int) (*Node, error) {
	if table.Rows < 1 || table.Rows > 1024 || table.Cols < 1 || table.Cols > 256 || len(table.Cells) > 65536 {
		return nil, fmt.Errorf("digitized table exceeds limits")
	}
	sort.SliceStable(table.Cells, func(i, j int) bool {
		a, c := table.Cells[i], table.Cells[j]
		if a.Row != c.Row {
			return a.Row < c.Row
		}
		return a.Col < c.Col
	})
	result := &Node{Tag: "table"}
	rows := make([]*Node, table.Rows)
	for i := range rows {
		rows[i] = &Node{Tag: "tr"}
		result.Children = append(result.Children, rows[i])
	}
	occupied := map[int]bool{}
	for _, cell := range table.Cells {
		if cell.Row < 0 || cell.Col < 0 || cell.RowSpan < 1 || cell.ColSpan < 1 || cell.RowSpan > table.Rows-cell.Row || cell.ColSpan > table.Cols-cell.Col {
			return nil, fmt.Errorf("invalid digitized table cell span")
		}
		for r := cell.Row; r < cell.Row+cell.RowSpan; r++ {
			for c := cell.Col; c < cell.Col+cell.ColSpan; c++ {
				key := r*table.Cols + c
				if occupied[key] {
					return nil, fmt.Errorf("overlapping digitized table cells")
				}
				occupied[key] = true
			}
		}
		tag := "td"
		if cell.Header {
			tag = "th"
		}
		node := &Node{Tag: tag, Attr: map[string]string{"rowspan": strconv.Itoa(cell.RowSpan), "colspan": strconv.Itoa(cell.ColSpan)}}
		if strings.TrimSpace(cell.Text) != "" {
			if b.chars+utf8.RuneCountInString(cell.Text)+1 > MaxText {
				return nil, fmt.Errorf("digitized table text exceeds source limit")
			}
			children, err := b.digitizedTextNodes(cell.Text, tag, page)
			if err != nil {
				return nil, err
			}
			node.Children = children
		}
		rows[cell.Row].Children = append(rows[cell.Row].Children, node)
	}
	return result, nil
}

// Keep explicit inline LaTeX outside translation slots, just like display
// formulas. Surrounding prose remains translatable in its original order.
var digitizedMath = regexp.MustCompile(`(?s)\$\$.*?\$\$|\\\[.*?\\\]|\\\(.*?\\\)|\$[^$\n]+\$`)

func (b *Book) digitizedTextNodes(text, kind string, page int) ([]*Node, error) {
	var nodes []*Node
	addProse := func(part string) error {
		if part == "" {
			return nil
		}
		if strings.TrimSpace(part) == "" {
			nodes = append(nodes, &Node{Text: part})
			return nil
		}
		if b.chars+utf8.RuneCountInString(part)+1 > MaxText {
			return fmt.Errorf("digitized text exceeds source limit")
		}
		nodes = append(nodes, &Node{Block: b.add(part, kind, fmt.Sprintf("Page %d", page))})
		return nil
	}
	position := 0
	for _, match := range digitizedMath.FindAllStringIndex(text, -1) {
		if text[match[0]] == '$' && match[0] > 0 && text[match[0]-1] == '\\' {
			continue
		}
		if err := addProse(text[position:match[0]]); err != nil {
			return nil, err
		}
		nodes = append(nodes, &Node{Tag: "span", Children: []*Node{{Text: text[match[0]:match[1]]}}})
		position = match[1]
	}
	if err := addProse(text[position:]); err != nil {
		return nil, err
	}
	return nodes, nil
}
