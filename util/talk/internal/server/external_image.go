package server

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"io"
	"mime/multipart"
	"net/http"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	_ "golang.org/x/image/webp"

	"sparktalk/internal/config"
	"sparktalk/internal/imagegen"
)

const (
	maxExternalImageJSONBytes   = 256 << 10
	maxExternalImageFileBytes   = 40 << 20
	maxExternalImageFiles       = 4
	maxExternalImageUploadBytes = maxExternalImageFiles*maxExternalImageFileBytes + (1 << 20)
	maxExternalImagePromptRunes = 32768
	maxExternalImagePixels      = 40_000_000
)

type externalImageHTTPError struct {
	status  int
	message string
}

func (e *externalImageHTTPError) Error() string { return e.message }

type externalImageGenerationRequest struct {
	Prompt         string `json:"prompt"`
	Model          string `json:"model"`
	N              *int   `json:"n"`
	Size           string `json:"size"`
	ResponseFormat string `json:"response_format"`
	Seed           *int64 `json:"seed"`
	Quality        string `json:"quality"`
	Style          string `json:"style"`
	User           string `json:"user"`
	Background     string `json:"background"`
	OutputFormat   string `json:"output_format"`
}

type externalImageEditRequest struct {
	Prompt         string
	Model          string
	Size           string
	ResponseFormat string
	Seed           *int64
}

// v1Images exposes the configured local image engine as an OpenAI-compatible
// images endpoint. Requests are self-contained and never touch chat sessions,
// server files, or caller-supplied URLs.
func (s *Server) v1Images(w http.ResponseWriter, r *http.Request) {
	cfg, _ := s.snapshot()
	if !cfg.Image.Enabled || strings.TrimSpace(cfg.Image.Endpoint) == "" || strings.TrimSpace(cfg.Image.Model) == "" {
		apiError(w, http.StatusServiceUnavailable, "Image generation is not configured")
		return
	}
	switch r.URL.Path {
	case "/v1/images/generations":
		s.v1ImageGenerations(w, r, cfg)
	case "/v1/images/edits":
		s.v1ImageEdits(w, r, cfg)
	default:
		apiError(w, http.StatusNotFound, "Unsupported image API endpoint")
	}
}

func (s *Server) v1ImageGenerations(w http.ResponseWriter, r *http.Request, cfg config.Config) {
	var request externalImageGenerationRequest
	decoder := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxExternalImageJSONBytes))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&request); err != nil {
		writeExternalImageError(w, externalImageJSONError(err))
		return
	}
	if err := decoder.Decode(&struct{}{}); err != io.EOF {
		writeExternalImageError(w, externalImageJSONError(err))
		return
	}
	prompt, requestErr := externalImagePrompt(request.Prompt)
	if requestErr != nil {
		writeExternalImageError(w, requestErr)
		return
	}
	if requestErr := validateExternalImageModel(cfg.Image, request.Model); requestErr != nil {
		writeExternalImageError(w, requestErr)
		return
	}
	if requestErr := validateExternalImageN(request.N); requestErr != nil {
		writeExternalImageError(w, requestErr)
		return
	}
	if requestErr := validateExternalImageResponseFormat(request.ResponseFormat); requestErr != nil {
		writeExternalImageError(w, requestErr)
		return
	}
	if request.Seed != nil && *request.Seed < 0 {
		writeExternalImageError(w, &externalImageHTTPError{http.StatusBadRequest, "seed must be a non-negative integer"})
		return
	}
	size, requestErr := externalImageSize(cfg.Image, request.Size)
	if requestErr != nil {
		writeExternalImageError(w, requestErr)
		return
	}

	args := imageGenerationArgs{Operation: "generate", Prompt: prompt, Size: size, Seed: request.Seed}
	args.NativeQwenImage = cfg.Image.Mode == "qwen-image21"
	args.PaintMode = cfg.Image.Mode == "paint" || args.NativeQwenImage
	args.ExplicitOperation = externalImageUsesNativeOperation(cfg)
	payload := commonImagePayload(args, cfg.Image.Mode == "extended")

	result, err := s.callExternalImage(r.Context(), cfg.Image, func(ctx context.Context, client *imagegen.Client) (imagegen.Result, error) {
		return client.Generate(ctx, payload)
	})
	if err != nil {
		writeExternalImageError(w, err)
		return
	}
	writeExternalImageResult(w, result)
}

func (s *Server) v1ImageEdits(w http.ResponseWriter, r *http.Request, cfg config.Config) {
	request, images, requestErr := parseExternalImageEdit(w, r, cfg.Image)
	if requestErr != nil {
		writeExternalImageError(w, requestErr)
		return
	}
	var operation []string
	if externalImageUsesNativeOperation(cfg) {
		operation = []string{"identity_edit"}
	}
	result, err := s.callExternalImage(r.Context(), cfg.Image, func(ctx context.Context, client *imagegen.Client) (imagegen.Result, error) {
		return client.Edit(ctx, images, request.Prompt, request.Size, request.Seed, operation...)
	})
	if err != nil {
		writeExternalImageError(w, err)
		return
	}
	writeExternalImageResult(w, result)
}

func parseExternalImageEdit(w http.ResponseWriter, r *http.Request, imageCfg config.ImageConfig) (externalImageEditRequest, []imagegen.ReferenceImage, *externalImageHTTPError) {
	var request externalImageEditRequest
	r.Body = http.MaxBytesReader(w, r.Body, maxExternalImageUploadBytes)
	if err := r.ParseMultipartForm(8 << 20); err != nil {
		var tooLarge *http.MaxBytesError
		if errors.As(err, &tooLarge) {
			return request, nil, &externalImageHTTPError{http.StatusRequestEntityTooLarge, "Image upload is too large"}
		}
		return request, nil, &externalImageHTTPError{http.StatusBadRequest, "Expected a multipart/form-data image edit request"}
	}
	defer r.MultipartForm.RemoveAll()

	allowedValues := map[string]bool{
		"prompt": true, "model": true, "n": true, "size": true, "response_format": true, "seed": true,
		"quality": true, "style": true, "user": true, "background": true, "output_format": true,
	}
	for key := range r.MultipartForm.Value {
		if key == "image" || key == "image[]" {
			return request, nil, &externalImageHTTPError{http.StatusBadRequest, "image must be an uploaded image file, not a URL or path"}
		}
		if key == "mask" {
			return request, nil, &externalImageHTTPError{http.StatusBadRequest, "mask is not supported"}
		}
		if !allowedValues[key] {
			return request, nil, &externalImageHTTPError{http.StatusBadRequest, fmt.Sprintf("Unsupported field %q", key)}
		}
	}
	for key := range r.MultipartForm.File {
		if key == "mask" {
			return request, nil, &externalImageHTTPError{http.StatusBadRequest, "mask is not supported"}
		}
		if key != "image" && key != "image[]" {
			return request, nil, &externalImageHTTPError{http.StatusBadRequest, fmt.Sprintf("Unsupported file field %q", key)}
		}
	}

	firstValue := func(key string) string {
		if values := r.MultipartForm.Value[key]; len(values) > 0 {
			return values[0]
		}
		return ""
	}
	prompt, requestErr := externalImagePrompt(firstValue("prompt"))
	if requestErr != nil {
		return request, nil, requestErr
	}
	if requestErr := validateExternalImageModel(imageCfg, firstValue("model")); requestErr != nil {
		return request, nil, requestErr
	}
	if requestErr := parseExternalImageN(firstValue("n")); requestErr != nil {
		return request, nil, requestErr
	}
	if requestErr := validateExternalImageResponseFormat(firstValue("response_format")); requestErr != nil {
		return request, nil, requestErr
	}
	seed, requestErr := parseExternalImageSeed(firstValue("seed"))
	if requestErr != nil {
		return request, nil, requestErr
	}
	size, requestErr := externalImageSize(imageCfg, firstValue("size"))
	if requestErr != nil {
		return request, nil, requestErr
	}
	request = externalImageEditRequest{Prompt: prompt, Model: firstValue("model"), Size: size, ResponseFormat: firstValue("response_format"), Seed: seed}

	headers := make([]*multipart.FileHeader, 0, len(r.MultipartForm.File["image"])+len(r.MultipartForm.File["image[]"]))
	headers = append(headers, r.MultipartForm.File["image"]...)
	headers = append(headers, r.MultipartForm.File["image[]"]...)
	if len(headers) == 0 {
		return request, nil, &externalImageHTTPError{http.StatusBadRequest, "image is required"}
	}
	if len(headers) > maxExternalImageFiles {
		return request, nil, &externalImageHTTPError{http.StatusBadRequest, "image editing accepts one to four images"}
	}
	images := make([]imagegen.ReferenceImage, 0, len(headers))
	for _, header := range headers {
		if header.Size > maxExternalImageFileBytes {
			return request, nil, &externalImageHTTPError{http.StatusRequestEntityTooLarge, "Each image must be at most 40 MiB"}
		}
		file, err := header.Open()
		if err != nil {
			return request, nil, &externalImageHTTPError{http.StatusBadRequest, "Could not read uploaded image"}
		}
		data, readErr := io.ReadAll(io.LimitReader(file, maxExternalImageFileBytes+1))
		_ = file.Close()
		if readErr != nil {
			return request, nil, &externalImageHTTPError{http.StatusBadRequest, "Could not read uploaded image"}
		}
		if int64(len(data)) > maxExternalImageFileBytes {
			return request, nil, &externalImageHTTPError{http.StatusRequestEntityTooLarge, "Each image must be at most 40 MiB"}
		}
		if len(data) == 0 {
			return request, nil, &externalImageHTTPError{http.StatusBadRequest, "Uploaded image is empty"}
		}
		mimeType := strings.ToLower(strings.TrimSpace(strings.SplitN(http.DetectContentType(data), ";", 2)[0]))
		if mimeType != "image/png" && mimeType != "image/jpeg" && mimeType != "image/webp" {
			return request, nil, &externalImageHTTPError{http.StatusBadRequest, "Images must be PNG, JPEG, or WebP"}
		}
		decoded, _, err := image.DecodeConfig(bytes.NewReader(data))
		if err != nil || decoded.Width <= 0 || decoded.Height <= 0 || int64(decoded.Width)*int64(decoded.Height) > maxExternalImagePixels {
			return request, nil, &externalImageHTTPError{http.StatusBadRequest, "Uploaded image is not a valid PNG, JPEG, or WebP image"}
		}
		images = append(images, imagegen.ReferenceImage{Data: data, MIME: mimeType})
	}
	return request, images, nil
}

func (s *Server) callExternalImage(ctx context.Context, imageCfg config.ImageConfig, call func(context.Context, *imagegen.Client) (imagegen.Result, error)) (result imagegen.Result, resultErr error) {
	release, err := s.acquireWorkload(ctx, "flux2")
	if err != nil {
		return imagegen.Result{}, &externalImageHTTPError{http.StatusServiceUnavailable, err.Error()}
	}
	defer finishWorkload(release, &resultErr)
	client, err := imageClient(imageCfg)
	if err != nil {
		return imagegen.Result{}, &externalImageHTTPError{http.StatusServiceUnavailable, err.Error()}
	}
	result, err = call(ctx, client)
	if err != nil {
		return imagegen.Result{}, &externalImageHTTPError{http.StatusBadGateway, err.Error()}
	}
	return result, nil
}

func writeExternalImageResult(w http.ResponseWriter, result imagegen.Result) {
	if len(result.Image) == 0 {
		apiError(w, http.StatusBadGateway, "Image API returned an empty image")
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"created": time.Now().Unix(),
		"data": []map[string]string{{
			"b64_json": base64.StdEncoding.EncodeToString(result.Image),
		}},
	})
}

func writeExternalImageError(w http.ResponseWriter, err error) {
	var requestErr *externalImageHTTPError
	if errors.As(err, &requestErr) {
		apiError(w, requestErr.status, requestErr.message)
		return
	}
	apiError(w, http.StatusBadGateway, err.Error())
}

func externalImageJSONError(err error) *externalImageHTTPError {
	var tooLarge *http.MaxBytesError
	if errors.As(err, &tooLarge) {
		return &externalImageHTTPError{http.StatusRequestEntityTooLarge, "Image request is too large"}
	}
	return &externalImageHTTPError{http.StatusBadRequest, "Invalid image generation request"}
}

func externalImagePrompt(value string) (string, *externalImageHTTPError) {
	prompt := strings.TrimSpace(value)
	if prompt == "" {
		return "", &externalImageHTTPError{http.StatusBadRequest, "prompt is required"}
	}
	if utf8.RuneCountInString(prompt) > maxExternalImagePromptRunes {
		return "", &externalImageHTTPError{http.StatusBadRequest, "prompt is too long"}
	}
	return prompt, nil
}

func validateExternalImageModel(imageCfg config.ImageConfig, value string) *externalImageHTTPError {
	model := strings.TrimSpace(value)
	if model == "" || model == modelAPIAlias || model == imageCfg.Model {
		return nil
	}
	return &externalImageHTTPError{http.StatusBadRequest, "Use model sparktalk or the configured image model"}
}

func validateExternalImageN(n *int) *externalImageHTTPError {
	if n != nil && *n != 1 {
		return &externalImageHTTPError{http.StatusBadRequest, "n must be 1"}
	}
	return nil
}

func parseExternalImageN(value string) *externalImageHTTPError {
	value = strings.TrimSpace(value)
	if value == "" {
		return nil
	}
	n, err := strconv.Atoi(value)
	if err != nil || n != 1 {
		return &externalImageHTTPError{http.StatusBadRequest, "n must be 1"}
	}
	return nil
}

func validateExternalImageResponseFormat(value string) *externalImageHTTPError {
	format := strings.ToLower(strings.TrimSpace(value))
	if format == "" || format == "b64_json" {
		return nil
	}
	return &externalImageHTTPError{http.StatusBadRequest, "response_format must be b64_json"}
}

func parseExternalImageSeed(value string) (*int64, *externalImageHTTPError) {
	value = strings.TrimSpace(value)
	if value == "" {
		return nil, nil
	}
	seed, err := strconv.ParseInt(value, 10, 64)
	if err != nil || seed < 0 {
		return nil, &externalImageHTTPError{http.StatusBadRequest, "seed must be a non-negative integer"}
	}
	return &seed, nil
}

func externalImageSize(imageCfg config.ImageConfig, requested string) (string, *externalImageHTTPError) {
	size := strings.ToLower(strings.TrimSpace(requested))
	if size == "" {
		size = strings.ToLower(strings.TrimSpace(imageCfg.DefaultSize))
		if size == "" {
			size = "512x512"
		}
	}
	if !validImageToolSize(size) {
		return "", &externalImageHTTPError{http.StatusBadRequest, "size must be WIDTHxHEIGHT with each side 512..2048 and a multiple of 16"}
	}
	if imageCfg.Mode == "reference" || imageCfg.Mode == "paint" || imageCfg.Mode == "qwen-image21" {
		var width, height int
		if _, err := fmt.Sscanf(size, "%dx%d", &width, &height); err == nil && (width > 1024 || height > 1024) {
			return "", &externalImageHTTPError{http.StatusBadRequest, "This image mode supports dimensions up to 1024"}
		}
	}
	return size, nil
}

func externalImageUsesNativeOperation(cfg config.Config) bool {
	if cfg.Image.Mode == "qwen-image21" {
		return true
	}
	if cfg.Image.Mode != "reference" {
		return false
	}
	endpoint, ok := videoRuntime(cfg)
	return ok && endpoint == strings.TrimRight(cfg.Image.Endpoint, "/")
}
