package server

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"math"
	"net/http"
	"strconv"
	"strings"

	"sparktalk/internal/asr"
	"sparktalk/internal/tts"
)

// External OpenAI-compatible audio endpoints.
//
// POST /v1/audio/speech (JSON body)
//   - input: required text to synthesize (up to maxTTSRequestBytes of JSON).
//   - model: optional compatibility field; the configured Qwen3-TTS model is
//     always used.
//   - voice: optional compatibility field; only the configured Qwen3-TTS voice
//     is available, so the configured voice is always used.
//   - response_format: "pcm" (default, signed 16-bit little-endian mono) or
//     "wav" (PCM wrapped in a RIFF/WAVE header). Other OpenAI formats are not
//     transcoded and are rejected.
//   - speed: optional playback-rate metadata in [0.25, 4]. Like the existing
//     TTS reader, the native Qwen service does not resample; the requested rate
//     is returned in X-Audio-Speak-Rate and defaults to the saved speak_rate.
//   - instructions and unknown fields are ignored.
//
// POST /v1/audio/transcriptions (multipart/form-data)
//   - file: required audio upload (maxVoiceRecordingBytes).
//   - response_format: "json" (default, {"text": "..."}) or "text"
//     (text/plain). Other formats are rejected.
//   - language: optional override for the configured ASR voice language.
//   - prompt: optional override for the configured ASR prompt.
//   - model and temperature: accepted compatibility fields; the configured ASR
//     model is always used and temperature is not forwarded.
//
// Both handlers reuse the existing serialized TTS/ASR clients and workload
// leases. They do not create database sessions or persist request content.
const maxExternalSpeechBytes = 256 << 20

type externalSpeechRequest struct {
	Model          string   `json:"model"`
	Input          string   `json:"input"`
	Voice          string   `json:"voice"`
	ResponseFormat string   `json:"response_format"`
	Speed          *float64 `json:"speed"`
	Instructions   string   `json:"instructions"`
}

func (s *Server) v1Speech(w http.ResponseWriter, r *http.Request) {
	var request externalSpeechRequest
	decoder := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxTTSRequestBytes))
	if err := decoder.Decode(&request); err != nil {
		var maxErr *http.MaxBytesError
		if errors.As(err, &maxErr) {
			apiError(w, http.StatusRequestEntityTooLarge, "request body is too large")
			return
		}
		apiError(w, http.StatusBadRequest, "invalid JSON request body")
		return
	}
	input := strings.TrimSpace(request.Input)
	if input == "" {
		apiError(w, http.StatusBadRequest, "input is required")
		return
	}
	format := strings.ToLower(strings.TrimSpace(request.ResponseFormat))
	if format == "" {
		format = "pcm"
	}
	if format != "pcm" && format != "wav" {
		apiError(w, http.StatusBadRequest, "unsupported response_format: use pcm or wav")
		return
	}
	var requestedRate float64
	if request.Speed != nil {
		requestedRate = *request.Speed
		if math.IsNaN(requestedRate) || math.IsInf(requestedRate, 0) || requestedRate < 0.25 || requestedRate > 4 {
			apiError(w, http.StatusBadRequest, "speed must be between 0.25 and 4")
			return
		}
	}
	client := s.ttsSnapshot()
	if client == nil || !client.Enabled() {
		apiError(w, http.StatusServiceUnavailable, "TTS is disabled")
		return
	}
	parts := client.SpeechParts(input)
	if len(parts) == 0 {
		apiError(w, http.StatusBadRequest, "input is required")
		return
	}
	release, err := s.acquireWorkload(r.Context(), "qwen3-tts")
	if err != nil {
		apiError(w, http.StatusServiceUnavailable, err.Error())
		return
	}
	var outcome error
	defer func() { _ = release(outcome) }()

	s.ttsMu.Lock()
	defer s.ttsMu.Unlock()

	speakRate := client.SpeakRate()
	if requestedRate > 0 {
		speakRate = requestedRate
	}
	setSpeechHeaders := func(header http.Header, sampleRate int) {
		header.Set("Cache-Control", "no-store")
		header.Set("X-Audio-Sample-Rate", strconv.Itoa(externalSampleRate(sampleRate)))
		header.Set("X-Audio-Speak-Rate", strconv.FormatFloat(speakRate, 'f', -1, 64))
		header.Set("X-Audio-Channels", "1")
		header.Set("X-Audio-Sample-Format", "s16le")
	}

	if format == "pcm" {
		started := false
		err = streamSpeechParts(r.Context(), client, parts, func(sampleRate int) error {
			w.Header().Set("Content-Type", "audio/pcm")
			setSpeechHeaders(w.Header(), sampleRate)
			started = true
			w.WriteHeader(http.StatusOK)
			return nil
		}, w)
		if err != nil {
			outcome = err
			if !started {
				apiError(w, http.StatusBadGateway, "speech synthesis failed: "+err.Error())
			}
			// Once started, headers are committed for a streaming response.
			return
		}
		return
	}

	var audio limitedBuffer
	audio.limit = maxExternalSpeechBytes
	sampleRate := 0
	err = streamSpeechParts(r.Context(), client, parts, func(rate int) error {
		sampleRate = rate
		return nil
	}, &audio)
	if err != nil {
		outcome = err
		apiError(w, http.StatusBadGateway, "speech synthesis failed: "+err.Error())
		return
	}
	if audio.Len() == 0 {
		outcome = errors.New("TTS API returned empty audio")
		apiError(w, http.StatusBadGateway, "speech synthesis returned no audio")
		return
	}
	sampleRate = externalSampleRate(sampleRate)
	header := wavHeader(sampleRate, audio.Len())
	w.Header().Set("Content-Type", "audio/wav")
	setSpeechHeaders(w.Header(), sampleRate)
	w.Header().Set("Content-Length", strconv.Itoa(len(header)+audio.Len()))
	w.WriteHeader(http.StatusOK)
	if _, err := w.Write(header); err != nil {
		outcome = err
		return
	}
	if _, err := w.Write(audio.Bytes()); err != nil {
		outcome = err
	}
}

func externalSampleRate(sampleRate int) int {
	if sampleRate < 8000 || sampleRate > 192000 {
		return 24000
	}
	return sampleRate
}

func streamSpeechParts(ctx context.Context, client *tts.Client, parts []tts.SpeechPart, beforeFirst func(sampleRate int) error, dst io.Writer) error {
	flusher, _ := dst.(http.Flusher)
	buffer := make([]byte, 32<<10)
	for index := range parts {
		stream, err := client.SpeechStreamLanguage(ctx, parts[index].Text, parts[index].Language)
		if err != nil {
			return err
		}
		if index == 0 && beforeFirst != nil {
			if err := beforeFirst(stream.SampleRate); err != nil {
				_ = stream.Body.Close()
				return err
			}
		}
		for {
			n, readErr := stream.Body.Read(buffer)
			if n > 0 {
				if _, writeErr := dst.Write(buffer[:n]); writeErr != nil {
					_ = stream.Body.Close()
					return writeErr
				}
				if flusher != nil {
					flusher.Flush()
				}
			}
			if readErr != nil {
				_ = stream.Body.Close()
				if readErr != io.EOF {
					return readErr
				}
				break
			}
		}
	}
	return nil
}

// wavHeader builds a 44-byte mono 16-bit PCM RIFF/WAVE header.
func wavHeader(sampleRate, dataLen int) []byte {
	header := make([]byte, 44)
	copy(header[0:4], "RIFF")
	binary.LittleEndian.PutUint32(header[4:8], uint32(36+dataLen))
	copy(header[8:12], "WAVE")
	copy(header[12:16], "fmt ")
	binary.LittleEndian.PutUint32(header[16:20], 16)
	binary.LittleEndian.PutUint16(header[20:22], 1)
	binary.LittleEndian.PutUint16(header[22:24], 1)
	binary.LittleEndian.PutUint32(header[24:28], uint32(sampleRate))
	binary.LittleEndian.PutUint32(header[28:32], uint32(sampleRate*2))
	binary.LittleEndian.PutUint16(header[32:34], 2)
	binary.LittleEndian.PutUint16(header[34:36], 16)
	copy(header[36:40], "data")
	binary.LittleEndian.PutUint32(header[40:44], uint32(dataLen))
	return header
}

type limitedBuffer struct {
	bytes.Buffer
	limit int
}

var errExternalAudioTooLarge = errors.New("synthesized audio is too large")

func (b *limitedBuffer) Write(p []byte) (int, error) {
	if b.Len()+len(p) > b.limit {
		return 0, errExternalAudioTooLarge
	}
	return b.Buffer.Write(p)
}

func (s *Server) v1Transcribe(w http.ResponseWriter, r *http.Request) {
	cfg, _ := s.snapshot()
	if !cfg.ASR.Enabled {
		apiError(w, http.StatusServiceUnavailable, "ASR is disabled")
		return
	}
	r.Body = http.MaxBytesReader(w, r.Body, maxVoiceRecordingBytes+(1<<20))
	if err := r.ParseMultipartForm(8 << 20); err != nil {
		var maxErr *http.MaxBytesError
		if errors.As(err, &maxErr) || strings.Contains(strings.ToLower(err.Error()), "request body too large") {
			apiError(w, http.StatusRequestEntityTooLarge, "request body is too large")
			return
		}
		apiError(w, http.StatusBadRequest, "invalid multipart form")
		return
	}
	defer r.MultipartForm.RemoveAll()

	format := strings.ToLower(strings.TrimSpace(r.FormValue("response_format")))
	if format == "" {
		format = "json"
	}
	if format != "json" && format != "text" {
		apiError(w, http.StatusBadRequest, "unsupported response_format: use json or text")
		return
	}
	file, header, err := r.FormFile("file")
	if err != nil {
		apiError(w, http.StatusBadRequest, "file is required")
		return
	}
	defer file.Close()
	mimeType := strings.TrimSpace(header.Header.Get("Content-Type"))
	if mimeType == "" {
		mimeType = "application/octet-stream"
	}

	language := strings.TrimSpace(r.FormValue("language"))
	prompt := r.FormValue("prompt")
	baseCfg := cfg.ASR
	changed := false
	if language != "" {
		baseCfg.VoiceLanguage = language
		changed = true
	}
	if strings.TrimSpace(prompt) != "" {
		baseCfg.Prompt = prompt
		changed = true
	}
	client := s.asrSnapshot()
	if client == nil || changed {
		client = asr.New(baseCfg)
	}

	s.asrMu.Lock()
	defer s.asrMu.Unlock()
	client, release, err := s.prepareASRWorkload(r.Context(), client)
	if err != nil {
		apiError(w, http.StatusServiceUnavailable, err.Error())
		return
	}
	var outcome error
	defer finishWorkload(release, &outcome)

	result, err := client.TranscribeVoice(r.Context(), file, header.Filename, mimeType)
	if err != nil && !errors.Is(err, asr.ErrNoText) {
		outcome = err
		if errors.Is(err, asr.ErrNoAudio) {
			apiError(w, http.StatusUnprocessableEntity, "recording has no audio")
			return
		}
		apiError(w, http.StatusBadGateway, err.Error())
		return
	}
	text := ""
	if !errors.Is(err, asr.ErrNoText) {
		text = result.Text
	}
	if format == "text" {
		w.Header().Set("Content-Type", "text/plain; charset=utf-8")
		w.Header().Set("Cache-Control", "no-store")
		w.WriteHeader(http.StatusOK)
		if _, writeErr := io.WriteString(w, text); writeErr != nil {
			outcome = writeErr
		}
		return
	}
	w.Header().Set("Cache-Control", "no-store")
	writeJSON(w, http.StatusOK, map[string]string{"text": text})
}
