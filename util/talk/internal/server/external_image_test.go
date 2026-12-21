package server

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"image"
	"image/color"
	"image/png"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"sparktalk/internal/config"
)

var externalImageTestPNG = func() []byte {
	canvas := image.NewRGBA(image.Rect(0, 0, 2, 2))
	canvas.SetRGBA(0, 0, color.RGBA{R: 220, G: 40, B: 20, A: 255})
	var encoded bytes.Buffer
	if err := png.Encode(&encoded, canvas); err != nil {
		panic(err)
	}
	return encoded.Bytes()
}()

func externalImageTestServer(endpoint, mode string) *Server {
	return &Server{cfg: config.Config{Image: config.ImageConfig{
		Enabled: true, Endpoint: endpoint, Model: "test-image", Mode: mode, DefaultSize: "512x512", Timeout: "2s",
	}}}
}

type externalImageUpload struct {
	Field string
	Name  string
	Data  []byte
}

func externalImageMultipartRequest(t *testing.T, fields map[string]string, uploads []externalImageUpload) *http.Request {
	t.Helper()
	var body bytes.Buffer
	writer := multipart.NewWriter(&body)
	for key, value := range fields {
		if err := writer.WriteField(key, value); err != nil {
			t.Fatal(err)
		}
	}
	for _, upload := range uploads {
		part, err := writer.CreateFormFile(upload.Field, upload.Name)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := part.Write(upload.Data); err != nil {
			t.Fatal(err)
		}
	}
	if err := writer.Close(); err != nil {
		t.Fatal(err)
	}
	request := httptest.NewRequest(http.MethodPost, "/v1/images/edits", &body)
	request.Header.Set("Content-Type", writer.FormDataContentType())
	return request
}

func externalImageWorkerResponse(w http.ResponseWriter) {
	_ = json.NewEncoder(w).Encode(map[string]any{
		"seed": 42,
		"data": []map[string]string{{"b64_json": base64.StdEncoding.EncodeToString(externalImageTestPNG)}},
	})
}

func externalImageDecodeResponse(t *testing.T, recorder *httptest.ResponseRecorder) []byte {
	t.Helper()
	if recorder.Code != http.StatusOK {
		t.Fatalf("status=%d body=%s", recorder.Code, recorder.Body.String())
	}
	if got := recorder.Header().Get("Content-Type"); got != "application/json" {
		t.Fatalf("content type=%q", got)
	}
	var response struct {
		Created int64 `json:"created"`
		Data    []struct {
			B64JSON string `json:"b64_json"`
		} `json:"data"`
	}
	if err := json.Unmarshal(recorder.Body.Bytes(), &response); err != nil {
		t.Fatal(err)
	}
	if response.Created <= 0 || len(response.Data) != 1 || response.Data[0].B64JSON == "" {
		t.Fatalf("unexpected image response: %s", recorder.Body.String())
	}
	data, err := base64.StdEncoding.DecodeString(response.Data[0].B64JSON)
	if err != nil {
		t.Fatal(err)
	}
	return data
}

func TestV1ImagesGenerationsJSON(t *testing.T) {
	var payload map[string]any
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/images/generations" || r.Method != http.MethodPost {
			t.Errorf("unexpected worker request %s %s", r.Method, r.URL.Path)
		}
		if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
			t.Error(err)
		}
		externalImageWorkerResponse(w)
	}))
	defer worker.Close()

	s := externalImageTestServer(worker.URL, "basic")
	request := httptest.NewRequest(http.MethodPost, "/v1/images/generations", strings.NewReader(`{"prompt":"a red fox","model":"test-image","n":1,"size":"512x512","seed":7,"response_format":"b64_json"}`))
	request.Header.Set("Content-Type", "application/json")
	recorder := httptest.NewRecorder()
	s.v1Images(recorder, request)

	if got := externalImageDecodeResponse(t, recorder); !bytes.Equal(got, externalImageTestPNG) {
		t.Fatal("returned image bytes differ from worker output")
	}
	if payload["prompt"] != "a red fox" || payload["size"] != "512x512" || payload["seed"] != float64(7) || payload["model"] != "test-image" || payload["response_format"] != "b64_json" || payload["n"] != float64(1) {
		t.Fatalf("unexpected worker payload: %+v", payload)
	}
	if payload["source_image"] != nil || payload["image"] != nil || payload["operation"] != nil {
		t.Fatalf("generation payload leaked unsupported fields: %+v", payload)
	}
}

func TestV1ImagesGenerationsRejectsInvalidRequests(t *testing.T) {
	var calls atomic.Int32
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		http.Error(w, "should not be called", http.StatusInternalServerError)
	}))
	defer worker.Close()
	s := externalImageTestServer(worker.URL, "basic")

	cases := []struct {
		name string
		body string
	}{
		{"missing prompt", `{}`},
		{"blank prompt", `{"prompt":"   "}`},
		{"invalid json", `{"prompt":`},
		{"trailing json", `{"prompt":"x"}{"prompt":"y"}`},
		{"url response", `{"prompt":"x","response_format":"url"}`},
		{"multiple images", `{"prompt":"x","n":2}`},
		{"image url field", `{"prompt":"x","image":"https://example.com/a.png"}`},
		{"image path field", `{"prompt":"x","image":"/etc/passwd"}`},
		{"invalid size", `{"prompt":"x","size":"100x100"}`},
		{"mismatched model", `{"prompt":"x","model":"other-model"}`},
		{"negative seed", `{"prompt":"x","seed":-1}`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			request := httptest.NewRequest(http.MethodPost, "/v1/images/generations", strings.NewReader(tc.body))
			recorder := httptest.NewRecorder()
			s.v1Images(recorder, request)
			if recorder.Code != http.StatusBadRequest {
				t.Fatalf("status=%d body=%s", recorder.Code, recorder.Body.String())
			}
		})
	}
	if calls.Load() != 0 {
		t.Fatalf("invalid requests reached image worker %d times", calls.Load())
	}
}

func TestV1ImagesEditsMultipart(t *testing.T) {
	var prompt, size, seed, model, responseFormat, operation string
	var uploaded [][]byte
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/images/edits" || r.Method != http.MethodPost {
			t.Errorf("unexpected worker request %s %s", r.Method, r.URL.Path)
			http.Error(w, "wrong endpoint", http.StatusBadRequest)
			return
		}
		if err := r.ParseMultipartForm(1 << 20); err != nil {
			t.Error(err)
			return
		}
		defer r.MultipartForm.RemoveAll()
		for _, header := range r.MultipartForm.File["image"] {
			file, err := header.Open()
			if err != nil {
				t.Error(err)
				return
			}
			data := new(bytes.Buffer)
			_, err = data.ReadFrom(file)
			_ = file.Close()
			if err != nil {
				t.Error(err)
				return
			}
			uploaded = append(uploaded, data.Bytes())
		}
		prompt = r.FormValue("prompt")
		size = r.FormValue("size")
		seed = r.FormValue("seed")
		model = r.FormValue("model")
		responseFormat = r.FormValue("response_format")
		operation = r.FormValue("operation")
		externalImageWorkerResponse(w)
	}))
	defer worker.Close()

	s := externalImageTestServer(worker.URL, "basic")
	uploads := []externalImageUpload{
		{Field: "image", Name: "first.png", Data: externalImageTestPNG},
		{Field: "image", Name: "second.png", Data: externalImageTestPNG},
	}
	request := externalImageMultipartRequest(t, map[string]string{
		"prompt": "Combine both images", "model": "test-image", "n": "1", "seed": "9", "response_format": "b64_json",
	}, uploads)
	recorder := httptest.NewRecorder()
	s.v1Images(recorder, request)

	if got := externalImageDecodeResponse(t, recorder); !bytes.Equal(got, externalImageTestPNG) {
		t.Fatal("returned image bytes differ from worker output")
	}
	if len(uploaded) != 2 || !bytes.Equal(uploaded[0], externalImageTestPNG) || !bytes.Equal(uploaded[1], externalImageTestPNG) {
		t.Fatalf("uploaded images were not forwarded in order: %d", len(uploaded))
	}
	if prompt != "Combine both images" || size != "512x512" || seed != "9" || model != "test-image" || responseFormat != "b64_json" || operation != "" {
		t.Fatalf("unexpected edit fields: prompt=%q size=%q seed=%q model=%q response_format=%q operation=%q", prompt, size, seed, model, responseFormat, operation)
	}
}

func TestV1ImagesEditsRejectsUnsafeAndInvalidInput(t *testing.T) {
	var calls atomic.Int32
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		http.Error(w, "should not be called", http.StatusInternalServerError)
	}))
	defer worker.Close()
	s := externalImageTestServer(worker.URL, "basic")

	validUpload := []externalImageUpload{{Field: "image", Name: "input.png", Data: externalImageTestPNG}}
	fiveUploads := make([]externalImageUpload, 0, 5)
	for i := 0; i < 5; i++ {
		fiveUploads = append(fiveUploads, externalImageUpload{Field: "image", Name: "input.png", Data: externalImageTestPNG})
	}
	cases := []struct {
		name    string
		fields  map[string]string
		uploads []externalImageUpload
	}{
		{"image url field", map[string]string{"prompt": "edit", "image": "https://example.com/a.png"}, nil},
		{"image path field", map[string]string{"prompt": "edit", "image": "/etc/passwd"}, nil},
		{"unknown url field", map[string]string{"prompt": "edit", "init_image": "https://example.com/a.png"}, validUpload},
		{"missing image", map[string]string{"prompt": "edit"}, nil},
		{"missing prompt", map[string]string{}, validUpload},
		{"non image bytes", map[string]string{"prompt": "edit"}, []externalImageUpload{{Field: "image", Name: "fake.png", Data: []byte("not an image")}}},
		{"multiple outputs", map[string]string{"prompt": "edit", "n": "2"}, validUpload},
		{"url response", map[string]string{"prompt": "edit", "response_format": "url"}, validUpload},
		{"mask upload", map[string]string{"prompt": "edit"}, []externalImageUpload{validUpload[0], {Field: "mask", Name: "mask.png", Data: externalImageTestPNG}}},
		{"too many images", map[string]string{"prompt": "edit"}, fiveUploads},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			request := externalImageMultipartRequest(t, tc.fields, tc.uploads)
			recorder := httptest.NewRecorder()
			s.v1Images(recorder, request)
			if recorder.Code != http.StatusBadRequest {
				t.Fatalf("status=%d body=%s", recorder.Code, recorder.Body.String())
			}
		})
	}
	if calls.Load() != 0 {
		t.Fatalf("invalid requests reached image worker %d times", calls.Load())
	}
}

func TestV1ImagesRequiresConfiguredImageServiceAndReportsUpstreamFailure(t *testing.T) {
	var calls atomic.Int32
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		http.Error(w, "upstream exploded", http.StatusBadGateway)
	}))
	defer worker.Close()

	disabled := &Server{cfg: config.Config{Image: config.ImageConfig{
		Enabled: false, Endpoint: worker.URL, Model: "test-image", Mode: "basic", DefaultSize: "512x512", Timeout: "2s",
	}}}
	recorder := httptest.NewRecorder()
	disabled.v1Images(recorder, httptest.NewRequest(http.MethodPost, "/v1/images/generations", strings.NewReader(`{"prompt":"x"}`)))
	if recorder.Code != http.StatusServiceUnavailable {
		t.Fatalf("disabled status=%d body=%s", recorder.Code, recorder.Body.String())
	}
	if calls.Load() != 0 {
		t.Fatal("disabled image service reached worker")
	}

	s := externalImageTestServer(worker.URL, "basic")
	recorder = httptest.NewRecorder()
	s.v1Images(recorder, httptest.NewRequest(http.MethodPost, "/v1/images/generations", strings.NewReader(`{"prompt":"x"}`)))
	if recorder.Code != http.StatusBadGateway || !strings.Contains(recorder.Body.String(), "upstream exploded") {
		t.Fatalf("upstream status=%d body=%s", recorder.Code, recorder.Body.String())
	}
	if calls.Load() != 1 {
		t.Fatalf("worker calls=%d", calls.Load())
	}
}
