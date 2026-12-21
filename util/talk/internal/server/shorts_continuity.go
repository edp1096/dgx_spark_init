package server

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"golang.org/x/image/draw"
	"image"
	"io"
	"net/http"
	"regexp"
	"slices"
	"strings"
	"sync"
	"time"

	"sparktalk/internal/db"
	"sparktalk/internal/llm"
)

type shotGroup struct {
	Shots       []int
	Look, Query string
	backup      string
	anchor      []byte
	sourceShot  int
}
type productionRefs struct {
	expiry *time.Timer
	mu     sync.Mutex
	groups []shotGroup
	photos map[string]shortPhoto
}
type referenceReport struct {
	Reframed bool        `json:"reframed,omitempty"`
	Status   string      `json:"status"`
	Query    string      `json:"query,omitempty"`
	Source   *shortPhoto `json:"source,omitempty"`
	Anchor   int         `json:"anchor,omitempty"`
}

// A concrete setting in the actual shot text can rescue a missing or over-specific search phrase.
var settingWord = regexp.MustCompile(`[a-z]+`)
var settingTerms = []string{"theater backstage", "stage curtains", "theater stage", "wooden furniture", "workshop tools", "school classroom", "school hallway", "bus stop", "train station", "kitchen countertop", "market stall", "hospital corridor", "apartment hallway", "street corner", "cafe interior", "garden path", "forest trail", "park bench", "library shelves", "wooden floor", "wooden door", "front porch", "living room", "dining table", "kitchen", "workshop", "library", "office", "umbrella", "shoes", "bicycle", "forest", "mountains", "beach"}

func shotSetting(shots []string, g shotGroup) string {
	var terms []string
	for i, prompt := range shots {
		if len(g.Shots) == 0 || slices.Contains(g.Shots, i+1) {
			terms = append(terms, strings.ToLower(prompt))
		}
	}
	source := " " + strings.Join(settingWord.FindAllString(strings.Join(terms, " ")+" "+strings.ToLower(g.Look), -1), " ") + " "
	for _, q := range settingTerms {
		if strings.Contains(source, " "+q+" ") {
			return q
		}
	}
	return ""
}

func (s *Server) clearShortRefs(key string) {
	if v, ok := s.shortRefs.LoadAndDelete(key); ok {
		state := v.(*productionRefs)
		state.mu.Lock()
		if state.expiry != nil {
			state.expiry.Stop()
		}
		state.mu.Unlock()
	}
}

func (s *Server) planShotGroups(ctx context.Context, shots []string) []shotGroup {
	var groups struct{ Groups []shotGroup }
	input := map[int]string{}
	for i, text := range shots {
		input[i+1] = string([]rune(text)[:min(len([]rune(text)), 500)])
	}
	data, _ := json.Marshal(input)
	result, e := s.shortsAuthor(ctx, shortsRequest{Phase: "visual_continuity", Data: data})
	if e != nil || json.Unmarshal(result.(json.RawMessage), &groups) != nil || len(groups.Groups) == 0 || len(groups.Groups) > 3 {
		return []shotGroup{{Query: shotSetting(shots, shotGroup{})}}
	}
	for i := range groups.Groups {
		g := &groups.Groups[i]
		g.Query = strings.ToLower(strings.Join(strings.Fields(g.Query), " "))
		if !photoQuery.MatchString(g.Query) || len(g.Query) > 55 {
			g.Query = shotSetting(shots, *g)
		}
		if backup := shotSetting(shots, *g); backup != "" && (len(strings.Fields(g.Query)) > 3 || g.Query == "") {
			g.Query = backup
		}
		g.backup = shotSetting(shots, *g)
		if g.backup == g.Query {
			g.backup = ""
		}
		if len(g.Look) > 600 {
			g.Look = ""
		}
	}
	return groups.Groups
}

// Bind references to one verified production, including supplemental cuts.
// Keep no downloaded photos on disk between renders.
func (s *Server) shotContext(ctx context.Context, a shortsRequest) *productionRefs {
	if !validShortsJobID(a.JobID) || a.Shot < 1 || s.llm == nil {
		return nil
	}
	key := a.SessionID + "/" + a.JobID
	if v, ok := s.shortRefs.Load(key); ok {
		return v.(*productionRefs)
	}
	job, err := s.conversationShortsJob(ctx, a.SessionID, a.JobID)
	if err != nil || job.Status != "running" {
		return nil
	}
	data, code, err := s.shortsCall(ctx, http.MethodGet, "/v1/projects/"+a.JobID+"/files/storyboard.json", nil)
	var board struct{ Scenes []shortsScene }
	if err != nil || code != 200 || json.Unmarshal(data, &board) != nil || len(board.Scenes) < a.Shot || len(board.Scenes) > 64 {
		return nil
	}
	var prompts []string
	for _, scene := range board.Scenes {
		prompts = append(prompts, scene.ImagePrompt)
	}
	state := &productionRefs{photos: map[string]shortPhoto{}}
	state.mu.Lock()
	defer state.mu.Unlock()
	if v, loaded := s.shortRefs.LoadOrStore(key, state); loaded {
		return v.(*productionRefs)
	}
	state.expiry = time.AfterFunc(3*time.Hour, func() { s.shortRefs.CompareAndDelete(key, state) })
	s.series.visualPhases.Store(a.SessionID, "장면별 인물·소품·배경 기준 정리")
	planCtx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	state.groups = s.planShotGroups(planCtx, prompts)
	return state
}
func (s *Server) generateShortFrame(ctx context.Context, a shortsRequest) (db.Attachment, referenceReport, error) {
	cfg, _ := s.snapshot()
	scene := a.Scene
	report := referenceReport{Status: "text"}
	prompt := "Vertical 9:16 composition, natural depth, no lettering. " + scene.ImagePrompt
	var refs []imageReference
	var files []db.Attachment
	add := func(data []byte, desc string) bool {
		if len(data) == 0 {
			return false
		}
		item, e := s.media.SaveReader(bytes.NewReader(data), "shorts-guide.jpg", "image/jpeg", s.media.Limits().ForType("image"))
		if e != nil {
			return false
		}
		files = append(files, item)
		refs = append(refs, imageReference{ImageID: item.ID, Description: desc})
		return true
	}
	defer func() {
		for _, f := range files {
			s.discardExternalVideo(f)
		}
	}()
	var group *shotGroup
	if cfg.Image.Mode == "reference" || cfg.Image.Mode == "qwen-image21" || cfg.Image.Mode == "paint" {
		defer s.series.visualPhases.Delete(a.SessionID)
		if state := s.shotContext(ctx, a); state != nil {
			state.mu.Lock()
			defer state.mu.Unlock()
			if len(state.groups) > 0 {
				group = &state.groups[0]
			}
			for i, g := range state.groups {
				if slices.Contains(g.Shots, a.Shot) {
					group = &state.groups[i]
					break
				}
			}
			if group != nil {
				if a.Repair && a.Shot == group.sourceShot && !a.Cutaway {
					group.anchor = nil
					group.sourceShot = 0
				}
				prompt += "\nContinuity for recurring subjects only: " + group.Look + " Show only the requested action, with plausible weight, contact, support and scale. All visible limbs must belong to the specified subjects. No background extras, orphan hands, extra feet or split panels."
				if add(group.anchor, "Previously generated frame. Preserve recurring character identity, wardrobe, set and palette. Change pose, action, camera and framing for this shot. Do not insert a person into an object detail.") {
					report.Anchor = group.sourceShot
				}
				if cfg.Tools.Enabled && cfg.Tools.MediaImportEnabled && group.Query != "" {
					report.Query = group.Query
					photo, ok := state.photos[group.Query]
					if !ok {
						s.series.visualPhases.Store(a.SessionID, fmt.Sprintf("%d번 장면 · 실물 사진 검색 및 검토 · %s", a.Shot, group.Query))
						searchCtx, cancel := context.WithTimeout(ctx, 35*time.Second)
						photo, report.Status = s.chooseShortPhoto(searchCtx, group.Query)
						cancel()
						state.photos[group.Query] = photo
						if len(photo.JPEG) == 0 && group.backup != "" && ctx.Err() == nil {
							group.Query = group.backup
							group.backup = ""
							report.Query = group.Query
							photo, ok = state.photos[group.Query]
							if !ok {
								searchCtx, cancel := context.WithTimeout(ctx, 22*time.Second)
								photo, report.Status = s.chooseShortPhoto(searchCtx, group.Query)
								cancel()
								state.photos[group.Query] = photo
							}
						}
					}
					if add(photo.JPEG, "Physical reference for "+group.Query+" only. Use structure, contact and proportions. Do not copy faces, art style, composition, logos or writing.") {
						report.Source = &photo
					}
				}
			}
		}
	}
	run := func(use bool) (registeredToolResult, error) {
		callCtx := ctx
		args := map[string]any{"operation": "generate", "size": "576x1024", "prompt": prompt}
		if use {
			args["operation"] = "reference_generate"
			args["reference_images"] = refs
			callCtx = withRequestAttachments(ctx, a.SessionID, []db.Message{{SessionID: a.SessionID, Role: "assistant", Attachments: files}})
		}
		raw, _ := json.Marshal(args)
		return s.executeImageGenerateTool(callCtx, a.SessionID, cfg.Image, llm.ToolCall{ID: "shorts-image", Function: llm.FunctionCall{Arguments: string(raw)}}, nil)
	}
	if len(refs) > 0 {
		report.Status = "reference"
		s.series.visualPhases.Store(a.SessionID, fmt.Sprintf("%d번 장면 · 참조 %d장으로 기준 프레임 생성", a.Shot, len(refs)))
	} else {
		s.series.visualPhases.Delete(a.SessionID)
	}
	result, err := run(len(refs) > 0)
	if err != nil && len(refs) > 0 && ctx.Err() == nil {
		report.Status = "text_fallback"
		report.Source = nil
		report.Anchor = 0
		s.series.visualPhases.Store(a.SessionID, fmt.Sprintf("%d번 장면 · 참조 생성 실패 · 텍스트로 재시도", a.Shot))
		result, err = run(false)
	}
	var frame db.Attachment
	if err != nil {
		return frame, report, err
	}
	if result.Attachment != nil {
		frame = *result.Attachment
	} else if len(result.Attachments) > 0 {
		frame = result.Attachments[0]
	} else {
		return frame, report, fmt.Errorf("이미지 출력이 없습니다")
	}
	if group != nil && !a.Cutaway && len(group.anchor) == 0 {
		group.anchor = s.frameJPEG(frame)
		group.sourceShot = a.Shot
	} else if group != nil && report.Anchor > 0 && similarShot(group.anchor, s.frameJPEG(frame)) && ctx.Err() == nil {
		// Drop the previous frame's composition, retaining the look sheet and any real prop photo.
		refs = refs[1:]
		filesForRetry := len(refs) > 0
		prompt = "New camera angle, distinctly different shot scale. Show a single coherent viewpoint with only the requested subjects. " + prompt
		s.series.visualPhases.Store(a.SessionID, fmt.Sprintf("%d번 장면 · 기준 컷과 구도 유사 · 새 구도 1회 생성", a.Shot))
		retry, e := run(filesForRetry)
		if retry.Attachment == nil && len(retry.Attachments) > 0 {
			retry.Attachment = &retry.Attachments[0]
		}
		if ctx.Err() != nil {
			s.discardExternalVideo(frame)
			return db.Attachment{}, report, ctx.Err()
		}
		if e == nil && retry.Attachment != nil {
			if !similarShot(group.anchor, s.frameJPEG(*retry.Attachment)) {
				s.discardExternalVideo(frame)
				frame = *retry.Attachment
				report.Anchor = 0
				report.Reframed = true
				if !filesForRetry {
					report.Status = "text"
				}
			} else {
				s.discardExternalVideo(*retry.Attachment)
			}
		}
	}
	return frame, report, nil
}

// Large-scale composition similarity catches near-copies despite small crops.
func similarShot(a, b []byte) bool {
	var grids [2]*image.Gray
	for i, data := range [][]byte{a, b} {
		src, _, e := image.Decode(bytes.NewReader(data))
		if e != nil {
			return false
		}
		grids[i] = image.NewGray(image.Rect(0, 0, 12, 16))
		draw.BiLinear.Scale(grids[i], grids[i].Bounds(), src, src.Bounds(), draw.Src, nil)
	}
	sum := 0
	for i, v := range grids[0].Pix {
		d := int(v) - int(grids[1].Pix[i])
		sum += d * d
	}
	return sum < 32*32*len(grids[0].Pix)
}

func (s *Server) frameJPEG(frame db.Attachment) []byte {
	f, e := s.media.Open(frame)
	if e != nil {
		return nil
	}
	defer f.Close()
	data, _ := io.ReadAll(io.LimitReader(f, 12<<20))
	return shortJPEG(data, 768)
}
