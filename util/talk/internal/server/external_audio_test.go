package server

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"net/textproto"
	"strings"
	"testing"

	"sparktalk/internal/asr"
	"sparktalk/internal/config"
	"sparktalk/internal/tts"
)

func TestV1SpeechReturnsPCMAndWAV(t *testing.T) {
	const pcmAudio = "\x01\x02\x03\x04\x05\x06\x07\x08"
	calls := 0
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/audio/speech" {
			t.Errorf("unexpected upstream path: %s", r.URL.Path)
		}
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		if body["input"] != "안녕하세요" || body["model"] != "qwen3-tts" || body["voice"] != "sohee" || body["response_format"] != "pcm" {
			t.Errorf("unexpected Qwen payload: %+v", body)
		}
		calls++
		w.Header().Set("Content-Type", "audio/pcm")
		w.Header().Set("X-Audio-Sample-Rate", "24000")
		fmt.Fprint(w, pcmAudio)
	}))
	defer upstream.Close()

	ttsCfg := config.TTSConfig{
		Enabled: true, Endpoint: upstream.URL, Model: "qwen3-tts", Language: "ko-KR",
		HanjaReading: "korean", Voice: "sohee", SpeakRate: 1.3, SampleRate: 24000, Timeout: "5s",
	}
	s := &Server{tts: tts.New(ttsCfg), cfg: config.Config{TTS: ttsCfg}}

	recorder := httptest.NewRecorder()
	request := httptest.NewRequest(http.MethodPost, "/v1/audio/speech", strings.NewReader(`{"model":"tts-1","input":"안녕하세요","voice":"sohee","response_format":"pcm","speed":1.25}`))
	s.v1Speech(recorder, request)
	if recorder.Code != http.StatusOK || recorder.Body.String() != pcmAudio {
		t.Fatalf("pcm response: code=%d body=%q", recorder.Code, recorder.Body.String())
	}
	if got := recorder.Header().Get("Content-Type"); got != "audio/pcm" {
		t.Fatalf("pcm content type = %q", got)
	}
	if recorder.Header().Get("Cache-Control") != "no-store" || recorder.Header().Get("X-Audio-Sample-Rate") != "24000" ||
		recorder.Header().Get("X-Audio-Speak-Rate") != "1.25" || recorder.Header().Get("X-Audio-Channels") != "1" ||
		recorder.Header().Get("X-Audio-Sample-Format") != "s16le" {
		t.Fatalf("pcm headers = %v", recorder.Header())
	}

	recorder = httptest.NewRecorder()
	request = httptest.NewRequest(http.MethodPost, "/v1/audio/speech", strings.NewReader(`{"input":"안녕하세요","response_format":"wav"}`))
	s.v1Speech(recorder, request)
	if recorder.Code != http.StatusOK {
		t.Fatalf("wav response: code=%d body=%q", recorder.Code, recorder.Body.String())
	}
	body := recorder.Body.Bytes()
	if recorder.Header().Get("Content-Type") != "audio/wav" || len(body) != 44+len(pcmAudio) || string(body[:4]) != "RIFF" || string(body[8:12]) != "WAVE" || string(body[36:40]) != "data" {
		t.Fatalf("wav response headers=%v len=%d", recorder.Header(), len(body))
	}
	if binary.LittleEndian.Uint32(body[24:28]) != 24000 || binary.LittleEndian.Uint32(body[40:44]) != uint32(len(pcmAudio)) || string(body[44:]) != pcmAudio {
		t.Fatalf("invalid wav payload: %q", body)
	}
	if recorder.Header().Get("X-Audio-Speak-Rate") != "1.3" {
		t.Fatalf("wav speak rate = %q", recorder.Header().Get("X-Audio-Speak-Rate"))
	}
	if calls != 2 {
		t.Fatalf("upstream calls = %d, want 2", calls)
	}
}

func TestV1SpeechValidatesRequestsAndErrors(t *testing.T) {
	calls := 0
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls++
		w.WriteHeader(http.StatusInternalServerError)
		fmt.Fprint(w, "upstream down")
	}))
	defer upstream.Close()
	ttsCfg := config.TTSConfig{Enabled: true, Endpoint: upstream.URL, Model: "qwen3-tts", Language: "ko-KR", Voice: "sohee", Timeout: "5s"}
	s := &Server{tts: tts.New(ttsCfg), cfg: config.Config{TTS: ttsCfg}}

	for _, tc := range []struct {
		name string
		body string
		code int
	}{
		{"invalid json", `{`, http.StatusBadRequest},
		{"missing input", `{"input":"  "}`, http.StatusBadRequest},
		{"unsupported format", `{"input":"hello","response_format":"mp3"}`, http.StatusBadRequest},
		{"invalid speed", `{"input":"hello","speed":5}`, http.StatusBadRequest},
	} {
		t.Run(tc.name, func(t *testing.T) {
			recorder := httptest.NewRecorder()
			s.v1Speech(recorder, httptest.NewRequest(http.MethodPost, "/v1/audio/speech", strings.NewReader(tc.body)))
			if recorder.Code != tc.code || !strings.Contains(recorder.Header().Get("Content-Type"), "application/json") {
				t.Fatalf("code=%d type=%q body=%s", recorder.Code, recorder.Header().Get("Content-Type"), recorder.Body.String())
			}
		})
	}
	if calls != 0 {
		t.Fatalf("invalid requests reached upstream %d times", calls)
	}

	recorder := httptest.NewRecorder()
	s.v1Speech(recorder, httptest.NewRequest(http.MethodPost, "/v1/audio/speech", strings.NewReader(`{"input":"hello"}`)))
	if recorder.Code != http.StatusBadGateway || calls != 1 {
		t.Fatalf("upstream failure: code=%d calls=%d body=%s", recorder.Code, calls, recorder.Body.String())
	}

	disabled := &Server{cfg: config.Config{TTS: config.TTSConfig{Enabled: false}}}
	recorder = httptest.NewRecorder()
	disabled.v1Speech(recorder, httptest.NewRequest(http.MethodPost, "/v1/audio/speech", strings.NewReader(`{"input":"hello"}`)))
	if recorder.Code != http.StatusServiceUnavailable {
		t.Fatalf("disabled TTS code=%d body=%s", recorder.Code, recorder.Body.String())
	}
}

func transcriptionRequest(t *testing.T, fields map[string]string, filename, contentType string, data []byte) *http.Request {
	t.Helper()
	var body bytes.Buffer
	writer := multipart.NewWriter(&body)
	for name, value := range fields {
		if err := writer.WriteField(name, value); err != nil {
			t.Fatal(err)
		}
	}
	if filename != "" {
		header := make(textproto.MIMEHeader)
		header["Content-Disposition"] = []string{fmt.Sprintf(`form-data; name="file"; filename=%q`, filename)}
		if contentType != "" {
			header["Content-Type"] = []string{contentType}
		}
		part, err := writer.CreatePart(header)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := part.Write(data); err != nil {
			t.Fatal(err)
		}
	}
	if err := writer.Close(); err != nil {
		t.Fatal(err)
	}
	request := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", &body)
	request.Header.Set("Content-Type", writer.FormDataContentType())
	return request
}

func TestV1TranscribeJSONAndTextResponses(t *testing.T) {
	transcribeCalls := 0
	lastLanguage, lastPrompt, lastModel := "", "", ""
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/audio/extract":
			data, _ := io.ReadAll(r.Body)
			if string(data) != "webm-audio" || r.Header.Get("Content-Type") != "audio/webm" {
				t.Errorf("unexpected extract request: type=%q data=%q", r.Header.Get("Content-Type"), data)
			}
			w.Header().Set("Content-Type", "audio/wav")
			_, _ = w.Write([]byte("wav-audio"))
		case "/v1/audio/transcriptions":
			if err := r.ParseMultipartForm(1 << 20); err != nil {
				t.Error(err)
				http.Error(w, "bad form", http.StatusBadRequest)
				return
			}
			file, _, err := r.FormFile("file")
			if err != nil {
				t.Error(err)
				http.Error(w, "missing file", http.StatusBadRequest)
				return
			}
			data, _ := io.ReadAll(file)
			_ = file.Close()
			if string(data) != "wav-audio" {
				t.Errorf("unexpected ASR audio: %q", data)
			}
			lastLanguage, lastPrompt, lastModel = r.FormValue("language"), r.FormValue("prompt"), r.FormValue("model")
			transcribeCalls++
			w.Header().Set("Content-Type", "application/json")
			fmt.Fprint(w, `{"text":"안녕하세요","language":"Korean"}`)
		default:
			http.NotFound(w, r)
		}
	}))
	defer upstream.Close()

	asrCfg := config.ASRConfig{
		Enabled: true, FFmpegEndpoint: upstream.URL, Endpoint: upstream.URL,
		Model: "nemotron", VoiceLanguage: "ko-KR", Prompt: "default prompt", Timeout: "5s",
	}
	s := &Server{cfg: config.Config{ASR: asrCfg}, asr: asr.New(asrCfg)}

	recorder := httptest.NewRecorder()
	request := transcriptionRequest(t, map[string]string{
		"model": "whisper-1", "language": "en-US", "prompt": "custom prompt", "response_format": "json",
	}, "clip.webm", "audio/webm", []byte("webm-audio"))
	s.v1Transcribe(recorder, request)
	if recorder.Code != http.StatusOK {
		t.Fatalf("json response: code=%d body=%s", recorder.Code, recorder.Body.String())
	}
	var payload struct {
		Text string `json:"text"`
	}
	if err := json.Unmarshal(recorder.Body.Bytes(), &payload); err != nil || payload.Text != "안녕하세요" {
		t.Fatalf("json payload=%q err=%v", recorder.Body.String(), err)
	}
	if lastLanguage != "en-US" || lastPrompt != "custom prompt" || lastModel != "nemotron" {
		t.Fatalf("forwarded language=%q prompt=%q model=%q", lastLanguage, lastPrompt, lastModel)
	}
	if recorder.Header().Get("Cache-Control") != "no-store" {
		t.Fatalf("cache-control = %q", recorder.Header().Get("Cache-Control"))
	}

	recorder = httptest.NewRecorder()
	request = transcriptionRequest(t, map[string]string{"response_format": "text"}, "clip.webm", "audio/webm", []byte("webm-audio"))
	s.v1Transcribe(recorder, request)
	if recorder.Code != http.StatusOK || recorder.Body.String() != "안녕하세요" || recorder.Header().Get("Content-Type") != "text/plain; charset=utf-8" {
		t.Fatalf("text response: code=%d type=%q body=%q", recorder.Code, recorder.Header().Get("Content-Type"), recorder.Body.String())
	}
	if lastLanguage != "ko-KR" || lastPrompt != "default prompt" || transcribeCalls != 2 {
		t.Fatalf("defaults not preserved: language=%q prompt=%q calls=%d", lastLanguage, lastPrompt, transcribeCalls)
	}
}

func TestV1TranscribeValidatesRequestsAndEmptyText(t *testing.T) {
	calls := 0
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/audio/extract" {
			w.Header().Set("Content-Type", "audio/wav")
			_, _ = w.Write([]byte("wav-audio"))
			return
		}
		if r.URL.Path == "/v1/audio/transcriptions" {
			if err := r.ParseMultipartForm(1 << 20); err != nil {
				t.Error(err)
			}
			calls++
			w.Header().Set("Content-Type", "application/json")
			fmt.Fprint(w, `{"text":"   ","language":"Korean"}`)
			return
		}
		http.NotFound(w, r)
	}))
	defer upstream.Close()
	asrCfg := config.ASRConfig{Enabled: true, FFmpegEndpoint: upstream.URL, Endpoint: upstream.URL, Model: "nemotron", Timeout: "5s"}
	s := &Server{cfg: config.Config{ASR: asrCfg}, asr: asr.New(asrCfg)}

	for _, tc := range []struct {
		name string
		req  *http.Request
		code int
	}{
		{"missing file", transcriptionRequest(t, map[string]string{"model": "whisper-1"}, "", "", nil), http.StatusBadRequest},
		{"unsupported format", transcriptionRequest(t, map[string]string{"response_format": "srt"}, "clip.webm", "audio/webm", []byte("webm-audio")), http.StatusBadRequest},
	} {
		t.Run(tc.name, func(t *testing.T) {
			recorder := httptest.NewRecorder()
			s.v1Transcribe(recorder, tc.req)
			if recorder.Code != tc.code {
				t.Fatalf("code=%d body=%s", recorder.Code, recorder.Body.String())
			}
		})
	}
	if calls != 0 {
		t.Fatalf("invalid requests reached ASR %d times", calls)
	}

	recorder := httptest.NewRecorder()
	request := transcriptionRequest(t, map[string]string{"response_format": "json"}, "clip.webm", "audio/webm", []byte("webm-audio"))
	s.v1Transcribe(recorder, request)
	if recorder.Code != http.StatusOK || !strings.Contains(recorder.Body.String(), `"text":""`) {
		t.Fatalf("empty transcript: code=%d body=%s", recorder.Code, recorder.Body.String())
	}
	if calls != 1 {
		t.Fatalf("ASR calls = %d, want 1", calls)
	}

	disabled := &Server{cfg: config.Config{ASR: config.ASRConfig{Enabled: false}}}
	recorder = httptest.NewRecorder()
	disabled.v1Transcribe(recorder, transcriptionRequest(t, nil, "clip.webm", "audio/webm", []byte("webm-audio")))
	if recorder.Code != http.StatusServiceUnavailable {
		t.Fatalf("disabled ASR code=%d body=%s", recorder.Code, recorder.Body.String())
	}
}
