package server

import (
	"fmt"
	"unicode/utf8"

	"sparktalk/internal/db"
)

const maxArtifactReadRunes = 12000

// The UI/download API still serves complete projects. Model tool reads are
// bounded so editing one chapter cannot replay the whole book every round.
func artifactReadView(project db.Artifact, args codeProjectArguments) (any, error) {
	if args.FileName != "" {
		for _, file := range project.Files {
			if file.Name != args.FileName {
				continue
			}
			text := []rune(file.Source)
			if args.Offset > len(text) {
				return nil, fmt.Errorf("offset is outside file %q (%d characters)", file.Name, len(text))
			}
			end := min(len(text), args.Offset+args.Limit)
			count := len(project.Files)
			project.Files = []db.ArtifactFile{{Name: file.Name, Source: string(text[args.Offset:end])}}
			return struct {
				db.Artifact
				TotalFiles int    `json:"total_files"`
				Offset     int    `json:"offset"`
				Next       int    `json:"next_offset"`
				Total      int    `json:"total_chars"`
				HasMore    bool   `json:"has_more"`
				Partial    bool   `json:"partial"`
				Guidance   string `json:"guidance"`
			}{project, count, args.Offset, end, len(text), end < len(text), args.Offset > 0 || end < len(text), "Only the selected file/range is returned; other files remain stored. Use replace with exact old/new for partial edits. Never overwrite a whole file with a partial range. Follow next_offset only when more of this file is needed."}, nil
		}
		return nil, fmt.Errorf("file %q not found in this project", args.FileName)
	}
	total := 0
	index := make([]map[string]any, 0, len(project.Files))
	for _, file := range project.Files {
		chars := utf8.RuneCountInString(file.Source)
		total += chars
		index = append(index, map[string]any{"name": file.Name, "characters": chars, "bytes": len(file.Source)})
	}
	if total <= maxArtifactReadRunes {
		return project, nil
	}
	project.Files = nil
	return struct {
		db.Artifact
		Index    []map[string]any `json:"file_index"`
		Total    int              `json:"total_chars"`
		Guidance string           `json:"guidance"`
	}{project, index, total, "Large project: file contents are not included. Call code_project action=read with project_id and file_name; use offset and next_offset to read only the needed range. All files are preserved. For requested whole-document translation use document_task with the original source_id instead of copying the book through this tool."}, nil
}
