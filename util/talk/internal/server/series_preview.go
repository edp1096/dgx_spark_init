package server

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

type previewScene struct {
	Reference *referenceReport `json:"reference,omitempty"`
	Narration string           `json:"narration"`
	Audio     string           `json:"audio,omitempty"`
}
type seriesPreview struct {
	Scenes    []previewScene `json:"scenes"`
	Narrated  *bool          `json:"narration_enabled,omitempty"`
	Narration string         `json:"narration,omitempty"`
	Music     string         `json:"music,omitempty"`
	Sheet     string         `json:"sheet,omitempty"`
}

// Only expose completed artifacts from the worker job bound to this topic.
// The caller never supplies a filesystem path or a worker job identifier.
func (s *Server) seriesPreviewAPI(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Cache-Control", "private, no-store")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	if r.Method != "GET" && r.Method != "HEAD" {
		methodNotAllowed(w)
		return
	}
	idText, asset, _ := strings.Cut(strings.TrimPrefix(r.URL.Path, "/api/series/preview/"), "/")
	id, err := strconv.ParseInt(idText, 10, 64)
	var receipt seriesReceipt
	if err != nil || id <= 0 || ytRead(s.seriesFile(id)+".job.json", &receipt) != nil || !validShortsJobID(receipt.ID) || !strings.HasPrefix(receipt.Session, "api-") {
		http.NotFound(w, r)
		return
	}
	cfg, _ := s.snapshot()
	root, err := os.OpenRoot(filepath.Join(cfg.Runtime.DataDir, "shorts", receipt.ID))
	if err != nil {
		http.NotFound(w, r)
		return
	}
	defer root.Close()
	read := func(name string, out any) bool {
		f, e := root.Open(name)
		if e != nil {
			return false
		}
		defer f.Close()
		return json.NewDecoder(io.LimitReader(f, 4<<20)).Decode(out) == nil
	}
	var board seriesPreview
	var plan struct {
		Scenes   []previewScene `json:"scenes"`
		Narrated *bool          `json:"narration_enabled"`
	}
	if !read("storyboard.json", &plan) {
		http.NotFound(w, r)
		return
	}
	board.Scenes, board.Narrated = plan.Scenes, plan.Narrated
	served := false
	file := func(name string) string {
		if asset != "" && asset != name {
			return ""
		}
		f, e := root.Open(name)
		if e != nil {
			return ""
		}
		defer f.Close()
		info, e := f.Stat()
		if e != nil || !info.Mode().IsRegular() || info.Size() < 44 {
			return ""
		}
		mime := "audio/wav"
		if name == "preview-sheet.jpg" {
			mime = "image/jpeg"
		} else {
			var header [12]byte
			if _, e = io.ReadFull(f, header[:]); e != nil || string(header[:4]) != "RIFF" || string(header[8:]) != "WAVE" || int64(binary.LittleEndian.Uint32(header[4:8]))+8 != info.Size() {
				return ""
			}
		}
		version := strconv.FormatInt(info.ModTime().UnixNano(), 10)
		if asset != "" {
			if r.URL.Query().Get("v") != version {
				return ""
			}
			served = true
			w.Header().Set("Content-Type", mime)
			http.ServeContent(w, r, name, info.ModTime(), f)
		}
		return fmt.Sprintf("/api/series/preview/%d/%s?v=%s", id, name, version)
	}
	var speech struct {
		Items []struct{ Text, Fingerprint string }
	}
	read("speech.json", &speech)
	complete := len(board.Scenes) > 0
	for i, line := range board.Scenes {
		board.Scenes[i].Audio = ""
		board.Scenes[i].Reference = nil
		var assetInfo struct{ Reference *referenceReport }
		if asset == "" && read(fmt.Sprintf("asset-%d.json", i), &assetInfo) && assetInfo.Reference != nil && assetInfo.Reference.Status != "" {
			board.Scenes[i].Reference = assetInfo.Reference
		}
		text := strings.TrimSpace(line.Narration)
		if text == "" {
			continue
		}
		if i >= len(speech.Items) || speech.Items[i].Fingerprint == "failed_gap" || !previewSpeechMatches(speech.Items[i].Text, text) {
			complete = false
			continue
		}
		board.Scenes[i].Audio = file(fmt.Sprintf("voice-%d.wav", i))
	}
	board.Narration = ""
	if complete && (board.Narrated == nil || *board.Narrated) {
		board.Narration = file("narration.wav")
	}
	board.Music = file("bgm.wav")
	board.Sheet = file("preview-sheet.jpg")
	if asset == "" {
		writeJSON(w, 200, board)
	} else if !served {
		http.NotFound(w, r)
	}
}

func previewSpeechMatches(input, text string) bool {
	input = strings.TrimSpace(input)
	if input == text {
		return true
	}
	prefix, rest, ok := strings.Cut(input, "]")
	return ok && strings.HasPrefix(prefix, "[") && strings.TrimSpace(rest) == text
}
