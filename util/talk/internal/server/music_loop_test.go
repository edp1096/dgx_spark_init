package server

import (
	"bytes"
	"context"
	"encoding/binary"
	"testing"

	"sparktalk/internal/db"
	"sparktalk/internal/llm"
)

func TestMusicLoopCopy(t *testing.T) {
	raw := make([]byte, 44+6*loopRate*loopFrame)
	copy(raw, "RIFF....WAVEfmt ")
	le := binary.LittleEndian
	le.PutUint32(raw[4:], uint32(len(raw)-8))
	le.PutUint32(raw[16:], 16)
	le.PutUint16(raw[20:], 1)
	le.PutUint16(raw[22:], 2)
	le.PutUint32(raw[24:], loopRate)
	le.PutUint32(raw[28:], loopRate*loopFrame)
	le.PutUint16(raw[32:], 6)
	le.PutUint16(raw[34:], 24)
	copy(raw[36:], "data")
	le.PutUint32(raw[40:], uint32(len(raw)-44))
	for i := 44; i < len(raw); i += 3 {
		raw[i+2] = byte(12 + i%16)
	}
	original := bytes.Clone(raw)
	out, _, err := loopWAV(raw, loopArgs{End: 4.5})
	if err != nil || len(out) != 44+216000*6 || !bytes.Equal(raw, original) || !bytes.Equal(out[44:50], raw[44+216000*6:50+216000*6]) {
		t.Fatal(err)
	}
	for _, a := range []loopArgs{{End: 6}, {Start: 5, End: 4}, {Fade: 999}} {
		if _, _, err := loopWAV(raw, a); err == nil {
			t.Fatal(a)
		}
	}
	s, _ := testImageServer(t)
	x, err := s.media.SaveReader(bytes.NewReader(raw), "Generated-music.wav", "audio/wav", maxMusicWAVBytes)
	if err != nil {
		t.Fatal(err)
	}
	ctx := withRequestAttachments(context.Background(), "session", []db.Message{{Role: "assistant", Attachments: []db.Attachment{x}}})
	reg := completionToolRegistry{sessionID: "session", handlers: map[string]registeredToolHandler{}}
	s.registerMusicLoop(&reg)
	call := llm.ToolCall{Function: llm.FunctionCall{Name: "music_loop", Arguments: "{}"}}
	res, err := reg.execute(ctx, call, nil, nil)
	if err != nil || len(res.Attachments) != 1 || res.Attachments[0].ID == x.ID {
		t.Fatalf("%v %+v", err, res)
	}
	call.Function.Arguments = `{"attachment_id":"different"}`
	if _, err := reg.execute(ctx, call, nil, nil); err == nil {
		t.Fatal("wrong attachment accepted")
	}
}
