package server

import (
	"bytes"
	"encoding/json"
	"reflect"
	"testing"

	"sparktalk/internal/llm"
)

func TestNarrowDocumentToolFormats(t *testing.T) {
	original := documentToolDefinition()
	originalParams := append([]byte(nil), original.Function.Parameters...)

	tests := []struct {
		format string
		props  []string
		defs   []string
	}{
		{"docx", []string{"format", "title", "filename", "page", "sections"}, []string{"style", "run", "text", "image", "cell", "chart", "block", "page", "section"}},
		{"pdf", []string{"format", "title", "filename", "page", "sections"}, []string{"style", "run", "text", "image", "cell", "chart", "block", "page", "section"}},
		{"hwp", []string{"format", "title", "filename", "page", "sections"}, []string{"style", "run", "text", "image", "cell", "chart", "block", "page", "section"}},
		{"hwpx", []string{"format", "title", "filename", "page", "sections"}, []string{"style", "run", "text", "image", "cell", "chart", "block", "page", "section"}},
		{"pptx", []string{"format", "title", "filename", "theme", "slides"}, []string{"style", "run", "text", "image", "cell", "chart", "block", "slide"}},
		{"xlsx", []string{"format", "title", "filename", "sheets"}, []string{"style", "run", "image", "sheet"}},
	}
	var source struct {
		Properties map[string]json.RawMessage `json:"properties"`
		Defs       map[string]json.RawMessage `json:"$defs"`
		Required   []string                   `json:"required"`
	}
	if err := json.Unmarshal(originalParams, &source); err != nil {
		t.Fatal(err)
	}

	for _, tc := range tests {
		t.Run(tc.format, func(t *testing.T) {
			narrowed, ok := narrowDocumentTool(original, tc.format)
			if !ok {
				t.Fatal("expected narrowing to succeed")
			}
			if narrowed.Function.Name != original.Function.Name || narrowed.Function.Description != original.Function.Description || narrowed.Type != original.Type {
				t.Fatal("tool metadata changed")
			}
			props := schemaObjectKeys(t, schemaField(t, narrowed.Function.Parameters, "properties"))
			if !reflect.DeepEqual(props, tc.props) {
				t.Fatalf("properties = %v, want %v", props, tc.props)
			}
			defs := schemaObjectKeys(t, schemaField(t, narrowed.Function.Parameters, "$defs"))
			if !reflect.DeepEqual(defs, tc.defs) {
				t.Fatalf("defs = %v, want %v", defs, tc.defs)
			}

			var got map[string]json.RawMessage
			if err := json.Unmarshal(narrowed.Function.Parameters, &got); err != nil {
				t.Fatal(err)
			}
			if string(got["$defs"]) == "" {
				t.Fatal("missing $defs")
			}

			// Kept properties and definitions preserve their original constraints.
			var keptProps map[string]json.RawMessage
			if err := json.Unmarshal(schemaField(t, narrowed.Function.Parameters, "properties"), &keptProps); err != nil {
				t.Fatal(err)
			}
			for name, raw := range keptProps {
				if name == "format" {
					var spec struct{ Enum []string }
					if json.Unmarshal(raw, &spec) != nil || !reflect.DeepEqual(spec.Enum, []string{tc.format}) {
						t.Fatal("wrong output format", string(raw))
					}
					continue
				}
				if !jsonEqual(raw, source.Properties[name]) {
					t.Fatalf("property %s constraints changed", name)
				}
			}
			var keptDefs map[string]json.RawMessage
			if err := json.Unmarshal(schemaField(t, narrowed.Function.Parameters, "$defs"), &keptDefs); err != nil {
				t.Fatal(err)
			}
			for name, raw := range keptDefs {
				if !jsonEqual(raw, source.Defs[name]) {
					t.Fatalf("definition %s constraints changed", name)
				}
			}

			// Every ref inside the narrowed schema must resolve.
			for _, raw := range append(rawMapValues(keptProps), rawMapValues(keptDefs)...) {
				var refs []string
				collectSchemaRefs(raw, &refs)
				for _, ref := range refs {
					if _, ok := keptDefs[ref]; !ok {
						t.Fatalf("unresolved ref %s", ref)
					}
				}
			}

			// Idempotent and deterministic.
			again, ok := narrowDocumentTool(narrowed, tc.format)
			if !ok || !bytes.Equal(again.Function.Parameters, narrowed.Function.Parameters) {
				t.Fatal("narrowing is not deterministic")
			}
		})
	}

	if !bytes.Equal(original.Function.Parameters, originalParams) {
		t.Fatal("original tool schema was mutated")
	}
}

func TestNarrowDocumentToolRejects(t *testing.T) {
	original := documentToolDefinition()
	tests := []struct {
		name   string
		tool   llm.Tool
		format string
	}{
		{"other tool", llm.Tool{Type: "function", Function: llm.ToolFunction{Name: "web_search", Parameters: json.RawMessage(`{"type":"object","properties":{"q":{"type":"string"}}}`)}}, "pdf"},
		{"uppercase format", original, "DOCX"},
		{"unknown format", original, "odt"},
		{"empty format", original, ""},
		{"malformed schema", llm.Tool{Type: "function", Function: llm.ToolFunction{Name: "document_generate", Parameters: json.RawMessage(`{bad`)}}, "pdf"},
		{"non-object schema", llm.Tool{Type: "function", Function: llm.ToolFunction{Name: "document_generate", Parameters: json.RawMessage(`[]`)}}, "pdf"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			before := append([]byte(nil), tc.tool.Function.Parameters...)
			got, ok := narrowDocumentTool(tc.tool, tc.format)
			if ok {
				t.Fatal("expected rejection")
			}
			if !reflect.DeepEqual(got, tc.tool) {
				t.Fatal("rejected tool changed")
			}
			if !bytes.Equal(tc.tool.Function.Parameters, before) {
				t.Fatal("rejected schema mutated")
			}
		})
	}
}

func TestNarrowDocumentToolKeepsCyclesAndNestedRefs(t *testing.T) {
	tool := llm.Tool{Type: "function", Function: llm.ToolFunction{
		Name: "document_generate",
		Parameters: json.RawMessage(`{
			"type":"object",
			"properties":{
				"sheets":{"$ref":"#/$defs/a"},
				"format":{"type":"string","enum":["docx","pptx","xlsx"]},
				"unused":{"$ref":"#/$defs/dead"}
			},
			"required":["format"],
			"additionalProperties":false,
			"$defs":{
				"dead":{"type":"object"},
				"a":{"type":"object","properties":{"b":{"$ref":"#/$defs/b"}},"required":["b"]},
				"b":{"type":"object","properties":{"a":{"$ref":"#/$defs/a"},"c":{"items":{"$ref":"#/$defs/c"}}},"minimum":0},
				"c":{"enum":["x","y"]}
			}
		}`),
	}}
	before := append([]byte(nil), tool.Function.Parameters...)
	narrowed, ok := narrowDocumentTool(tool, "xlsx")
	if !ok {
		t.Fatal("expected narrowing to succeed")
	}
	if !bytes.Equal(tool.Function.Parameters, before) {
		t.Fatal("source schema mutated")
	}
	if got := schemaObjectKeys(t, schemaField(t, narrowed.Function.Parameters, "properties")); !reflect.DeepEqual(got, []string{"sheets", "format"}) {
		t.Fatalf("properties = %v", got)
	}
	if got := schemaObjectKeys(t, schemaField(t, narrowed.Function.Parameters, "$defs")); !reflect.DeepEqual(got, []string{"a", "b", "c"}) {
		t.Fatalf("defs = %v", got)
	}
	var root map[string]json.RawMessage
	if err := json.Unmarshal(narrowed.Function.Parameters, &root); err != nil {
		t.Fatal(err)
	}
	if string(root["required"]) != `["format"]` || string(root["additionalProperties"]) != "false" {
		t.Fatal("root constraints changed")
	}
}

func schemaField(t *testing.T, raw []byte, name string) json.RawMessage {
	t.Helper()
	fields, err := parseOrderedJSONObject(raw)
	if err != nil {
		t.Fatal(err)
	}
	for _, field := range fields {
		if field.name == name {
			return field.value
		}
	}
	t.Fatalf("missing field %q", name)
	return nil
}

func schemaObjectKeys(t *testing.T, raw json.RawMessage) []string {
	t.Helper()
	fields, err := parseOrderedJSONObject(raw)
	if err != nil {
		t.Fatal(err)
	}
	keys := make([]string, len(fields))
	for i, field := range fields {
		keys[i] = field.name
	}
	return keys
}

func jsonEqual(a, b json.RawMessage) bool {
	var av, bv any
	if json.Unmarshal(a, &av) != nil || json.Unmarshal(b, &bv) != nil {
		return false
	}
	return reflect.DeepEqual(av, bv)
}

func rawMapValues(m map[string]json.RawMessage) []json.RawMessage {
	out := make([]json.RawMessage, 0, len(m))
	for _, v := range m {
		out = append(out, v)
	}
	return out
}
