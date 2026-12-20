package server

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"strings"

	"sparktalk/internal/db"
	"sparktalk/internal/llm"
)

const loopRate = 48000
const loopFrame = 6

type loopArgs struct {
	ID    string  `json:"attachment_id"`
	Start float64 `json:"start_seconds"`
	End   float64 `json:"end_seconds"`
	Fade  int     `json:"crossfade_ms"`
}

func pcm24(p []byte) float64 {
	return float64(int32(uint32(p[0])<<8|uint32(p[1])<<16|uint32(p[2])<<24)>>8) / 8388608
}

// Restrict editing to the exact PCM layout produced by ACE Music.
// The overlap uses material AFTER the cut, preserving the loop period.
func loopWAV(raw []byte, a loopArgs) ([]byte, loopArgs, error) {
	le := binary.LittleEndian
	if len(raw) < 44 || string(raw[:4]) != "RIFF" || string(raw[8:16]) != "WAVEfmt " || le.Uint32(raw[16:]) != 16 || le.Uint16(raw[20:]) != 1 || le.Uint16(raw[22:]) != 2 || le.Uint32(raw[24:]) != loopRate || le.Uint16(raw[34:]) != 24 || le.Uint16(raw[32:]) != loopFrame || string(raw[36:40]) != "data" || int(le.Uint32(raw[40:])) != len(raw)-44 || (len(raw)-44)%loopFrame != 0 || len(raw) > maxMusicWAVBytes {
		return nil, a, fmt.Errorf("ACE Music 48kHz 스테레오 PCM24 WAV가 필요합니다")
	}
	if a.Fade == 0 {
		a.Fade = 80
	}
	if a.Start < 0 || a.End < 0 || a.Start > 120 || a.End > 120 || a.Fade < 5 || a.Fade > 500 {
		return nil, a, fmt.Errorf("루프 구간 또는 크로스페이드 범위 오류")
	}
	data := raw[44:]
	n := len(data) / loopFrame
	start, end, fade := int(math.Round(a.Start*loopRate)), int(math.Round(a.End*loopRate)), a.Fade*48
	if end == 0 && a.End == 0 {
		// Match the onset and loudness contours of the opening against the last
		// portion of the track. Ignore quiet tails and compare low-band energy too.
		const hop = 480
		const span = 160
		block := func(i int) [2]float64 {
			var energy, low, avg float64
			for j := 0; j < hop; j++ {
				p := data[(i+j)*loopFrame:]
				l, r := pcm24(p), pcm24(p[3:])
				avg += .025 * ((l+r)*.5 - avg)
				energy += l*l + r*r
				low += avg * avg
			}
			return [2]float64{math.Log(1e-7 + energy/(2*hop)), math.Log(1e-8 + low/hop)}
		}
		if n-start < 4*loopRate {
			return nil, a, fmt.Errorf("자동 탐색은 최소 4초가 필요합니다")
		}
		var ref [span][2]float64
		for i := range ref {
			ref[i] = block(start + i*hop)
		}
		first := max(start+(n-start)*2/3, n-16*loopRate)
		trail := make([][2]float64, (n-first)/hop)
		for i := range trail {
			trail[i] = block(first + i*hop)
		}
		best := math.Inf(1)
		for i := 1; i+span <= len(trail); i++ {
			if trail[i-1][0] < -10 || trail[i][0] < -10 {
				continue
			}
			score := 0.0
			for j, v := range ref {
				w := trail[i+j]
				score += math.Abs(v[0]-w[0]) + .55*math.Abs(v[1]-w[1])
			}
			if score < best {
				best = score
				end = first + i*hop
			}
		}
		if end == 0 {
			return nil, a, fmt.Errorf("연결 가능한 구간 없음. 끝 지점을 지정하세요")
		}
	}
	if end-start < loopRate || end+fade > n {
		return nil, a, fmt.Errorf("루프는 1초 이상이며 끝 지점 뒤에 크로스페이드 구간이 필요합니다")
	}
	out := make([]byte, 44+(end-start)*loopFrame)
	copy(out, raw[:44])
	copy(out[44:], data[start*loopFrame:end*loopFrame])
	le.PutUint32(out[4:], uint32(len(out)-8))
	le.PutUint32(out[40:], uint32(len(out)-44))
	for i := 0; i < fade; i++ {
		s, c := math.Sincos(math.Pi * .5 * float64(i) / float64(fade-1))
		for ch := 0; ch < 6; ch += 3 {
			p := out[44+i*loopFrame+ch:]
			v := pcm24(data[(end+i)*loopFrame+ch:])*c + pcm24(p)*s
			if math.Abs(v) > 1 {
				v /= s + c
			}
			k := int32(max(-8388608, min(8388607, math.Round(v*8388608))))
			p[0], p[1], p[2] = byte(k), byte(k>>8), byte(k>>16)
		}
	}
	a.Start = float64(start) / loopRate
	a.End = float64(end) / loopRate
	return out, a, nil
}

func (s *Server) registerMusicLoop(reg *completionToolRegistry) {
	reg.register(llm.Tool{Type: "function", Function: llm.ToolFunction{Name: "music_loop", Description: "Edit an existing ACE Music WAV into a game BGM loop copy locally. Defaults to latest Generated-music.wav, auto-match seam and 80 ms crossfade. Use after music_generate for new loops. No SSH. Listen to verify musical fit.", Parameters: json.RawMessage(`{"type":"object","properties":{"attachment_id":{"type":"string"},"start_seconds":{"type":"number","minimum":0},"end_seconds":{"type":"number","minimum":0},"crossfade_ms":{"type":"integer","minimum":5,"maximum":500}},"additionalProperties":false}`)}}, func(ctx context.Context, call llm.ToolCall, _ []llm.Message, _ eventEmitter) (registeredToolResult, error) {
		var a loopArgs
		dec := json.NewDecoder(strings.NewReader(call.Function.Arguments))
		dec.DisallowUnknownFields()
		if err := dec.Decode(&a); err != nil {
			return registeredToolResult{}, err
		}
		items, err := s.conversationAttachments(ctx, reg.sessionID)
		if err != nil {
			return registeredToolResult{}, err
		}
		for i := len(items) - 1; i >= 0; i-- {
			x := items[i].Attachment
			if (a.ID == "" && x.Name != "Generated-music.wav") || (a.ID != "" && x.ID != a.ID) || x.MIME != "audio/wav" {
				continue
			}
			f, err := s.media.Open(x)
			if err != nil {
				return registeredToolResult{}, err
			}
			defer f.Close()
			raw, err := io.ReadAll(io.LimitReader(f, maxMusicWAVBytes+1))
			if err != nil {
				return registeredToolResult{}, err
			}
			a.ID = x.ID
			out, edit, err := loopWAV(raw, a)
			if err != nil {
				return registeredToolResult{}, err
			}
			if err = ctx.Err(); err != nil {
				return registeredToolResult{}, err
			}
			saved, err := s.media.SaveReader(bytes.NewReader(out), "Music-loop.wav", "audio/wav", maxMusicWAVBytes)
			if err != nil {
				return registeredToolResult{}, err
			}
			info, _ := json.Marshal(map[string]any{"source": edit, "duration_seconds": edit.End - edit.Start, "attachment_id": saved.ID, "musical_fit": "requires listening"})
			return registeredToolResult{Result: string(info), Attachments: []db.Attachment{saved}}, nil
		}
		return registeredToolResult{}, fmt.Errorf("이 대화에서 대상 음악 WAV를 찾지 못했습니다")
	})
}
