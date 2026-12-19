package server

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"slices"
	"strings"

	"sparktalk/internal/llm"
)

// documentSchemaProperties lists the root document_generate properties accepted
// by each output format. The order here is only used for membership; output
// properties follow the order of the source schema.
var documentSchemaProperties = map[string][]string{
	"docx": {"format", "title", "filename", "page", "sections"},
	"pdf":  {"format", "title", "filename", "page", "sections"},
	"hwp":  {"format", "title", "filename", "page", "sections"},
	"hwpx": {"format", "title", "filename", "page", "sections"},
	"pptx": {"format", "title", "filename", "theme", "slides"},
	"xlsx": {"format", "title", "filename", "sheets"},
}

// narrowDocumentTool returns a copy of tool whose parameters retain only the
// root properties that apply to format and the transitive $defs they reference.
// The original tool and its parameter bytes are never modified. It returns false
// when tool is not document_generate, format is unsupported, or the schema is
// malformed.
func narrowDocumentTool(tool llm.Tool, format string) (llm.Tool, bool) {
	allowed, ok := documentSchemaProperties[format]
	if !ok || tool.Function.Name != "document_generate" {
		return tool, false
	}
	root, err := parseOrderedJSONObject(tool.Function.Parameters)
	if err != nil {
		return tool, false
	}

	allowedSet := make(map[string]bool, len(allowed))
	for _, name := range allowed {
		allowedSet[name] = true
	}

	var keptDefs map[string]bool
	rewritten := make([]jsonField, 0, len(root))
	hasFormat := false
	propertiesIndex := -1
	for _, field := range root {
		switch field.name {
		case "properties":
			props, err := parseOrderedJSONObject(field.value)
			if err != nil {
				return tool, false
			}
			kept := make([]jsonField, 0, len(allowed))
			for _, prop := range props {
				if prop.name == "format" {
					hasFormat = true
					var rule map[string]json.RawMessage
					var choices []string
					if json.Unmarshal(prop.value, &rule) != nil || json.Unmarshal(rule["enum"], &choices) != nil || !slices.Contains(choices, format) {
						return tool, false
					}
					rule["enum"], _ = json.Marshal([]string{format})
					prop.value, _ = json.Marshal(rule)
				}
				if allowedSet[prop.name] {
					kept = append(kept, prop)
				}
			}
			propertiesIndex = len(rewritten)
			rewritten = append(rewritten, jsonField{name: field.name, value: encodeOrderedJSONObject(kept)})
		case "$defs":
			// Defer rewriting defs until all kept root properties are known.
			rewritten = append(rewritten, field)
		default:
			rewritten = append(rewritten, field)
		}
	}
	if !hasFormat || propertiesIndex < 0 {
		return tool, false
	}

	// Find every definition reachable from the kept root schema, including the
	// root properties and any top-level references outside $defs.
	refs := make([]string, 0)
	for _, field := range rewritten {
		if field.name == "$defs" {
			continue
		}
		collectSchemaRefs(field.value, &refs)
	}
	defsIndex := -1
	var originalDefs []jsonField
	for i, field := range rewritten {
		if field.name == "$defs" {
			defsIndex = i
			defs, err := parseOrderedJSONObject(field.value)
			if err != nil {
				return tool, false
			}
			originalDefs = defs
			break
		}
	}
	if defsIndex < 0 && len(refs) > 0 {
		return tool, false
	}
	if defsIndex >= 0 {
		defsByName := make(map[string]json.RawMessage, len(originalDefs))
		for _, def := range originalDefs {
			defsByName[def.name] = def.value
		}
		keptDefs = make(map[string]bool)
		for len(refs) > 0 {
			name := refs[len(refs)-1]
			refs = refs[:len(refs)-1]
			if keptDefs[name] {
				continue
			}
			value, exists := defsByName[name]
			if !exists {
				return tool, false
			}
			keptDefs[name] = true
			collectSchemaRefs(value, &refs)
		}
		kept := make([]jsonField, 0, len(keptDefs))
		for _, def := range originalDefs {
			if keptDefs[def.name] {
				kept = append(kept, def)
			}
		}
		rewritten[defsIndex] = jsonField{name: "$defs", value: encodeOrderedJSONObject(kept)}
	}

	narrowed := tool
	narrowed.Function.Parameters = json.RawMessage(encodeOrderedJSONObject(rewritten))
	return narrowed, true
}

type jsonField struct {
	name  string
	value json.RawMessage
}

func parseOrderedJSONObject(raw []byte) ([]jsonField, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	tok, err := dec.Token()
	if err != nil {
		return nil, err
	}
	if delim, ok := tok.(json.Delim); !ok || delim != '{' {
		return nil, errors.New("schema must be a JSON object")
	}
	fields := make([]jsonField, 0)
	for dec.More() {
		keyToken, err := dec.Token()
		if err != nil {
			return nil, err
		}
		key, ok := keyToken.(string)
		if !ok {
			return nil, errors.New("schema object key must be a string")
		}
		var value json.RawMessage
		if err := dec.Decode(&value); err != nil {
			return nil, err
		}
		fields = append(fields, jsonField{name: key, value: value})
	}
	if _, err := dec.Token(); err != nil {
		return nil, err
	}
	if _, err := dec.Token(); err != io.EOF {
		return nil, errors.New("schema has trailing data")
	}
	return fields, nil
}

func encodeOrderedJSONObject(fields []jsonField) json.RawMessage {
	var out bytes.Buffer
	out.WriteByte('{')
	for i, field := range fields {
		if i > 0 {
			out.WriteByte(',')
		}
		key, _ := json.Marshal(field.name)
		out.Write(key)
		out.WriteByte(':')
		out.Write(field.value)
	}
	out.WriteByte('}')
	return out.Bytes()
}

func collectSchemaRefs(raw json.RawMessage, refs *[]string) {
	var value any
	if err := json.Unmarshal(raw, &value); err != nil {
		return
	}
	var walk func(any)
	walk = func(v any) {
		switch node := v.(type) {
		case map[string]any:
			if ref, ok := node["$ref"].(string); ok {
				if name, ok := strings.CutPrefix(ref, "#/$defs/"); ok && name != "" {
					*refs = append(*refs, unescapeJSONPointer(name))
				}
			}
			for _, child := range node {
				walk(child)
			}
		case []any:
			for _, child := range node {
				walk(child)
			}
		}
	}
	walk(value)
}

func unescapeJSONPointer(pointer string) string {
	pointer = strings.ReplaceAll(pointer, "~1", "/")
	return strings.ReplaceAll(pointer, "~0", "~")
}
