package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"math"
	"mime"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

const maxSourceRequestBytes = 64 * 1024

// Project only fields used below. Full info JSON contains subtitle translations,
// signed URLs and fragment lists that can exceed the bounded process capture.
const sourceMetadataTemplate = `{"metadata": %(.{id,title,description,duration,webpage_url,extractor,extractor_key,thumbnail,live_status,language})j, "formats": %(formats.:.{format_id,ext,width,height,fps,tbr,acodec,vcodec,filesize,filesize_approx,language,language_preference,format_note}|[])j}`

type sourceRequest struct {
	URL                string `json:"url"`
	MaxDownloadMB      int64  `json:"max_download_mb,omitempty"`
	MaxDurationSeconds int64  `json:"max_duration_seconds,omitempty"`
	MaxHeight          int    `json:"max_height,omitempty"`
}

type sourceInfo struct {
	ID           string         `json:"id,omitempty"`
	Title        string         `json:"title,omitempty"`
	Description  string         `json:"description,omitempty"`
	Duration     float64        `json:"duration,omitempty"`
	WebpageURL   string         `json:"webpage_url,omitempty"`
	Extractor    string         `json:"extractor,omitempty"`
	ExtractorKey string         `json:"extractor_key,omitempty"`
	Thumbnail    string         `json:"thumbnail,omitempty"`
	LiveStatus   string         `json:"live_status,omitempty"`
	Language     string         `json:"language,omitempty"`
	Formats      []sourceFormat `json:"formats,omitempty"`
}

type sourceFormat struct {
	ID             string  `json:"format_id,omitempty"`
	Extension      string  `json:"ext,omitempty"`
	Width          int     `json:"width,omitempty"`
	Height         int     `json:"height,omitempty"`
	FPS            float64 `json:"fps,omitempty"`
	Bitrate        float64 `json:"tbr,omitempty"`
	AudioCodec     string  `json:"acodec,omitempty"`
	VideoCodec     string  `json:"vcodec,omitempty"`
	FileSize       int64   `json:"filesize,omitempty"`
	FileSizeApprox int64   `json:"filesize_approx,omitempty"`
	Language       string  `json:"language,omitempty"`
	LanguagePref   int     `json:"language_preference,omitempty"`
	FormatNote     string  `json:"format_note,omitempty"`
}

// yt-dlp can calculate byte estimates as floating-point JSON numbers. Preserve
// exact integer sizes, and round estimates up so the download budget stays safe.
func (f *sourceFormat) UnmarshalJSON(data []byte) error {
	type plain sourceFormat
	var decoded struct {
		plain
		FileSize       json.RawMessage `json:"filesize"`
		FileSizeApprox json.RawMessage `json:"filesize_approx"`
	}
	if err := json.Unmarshal(data, &decoded); err != nil {
		return err
	}
	for _, field := range []struct {
		name string
		raw  json.RawMessage
		dest *int64
	}{
		{"filesize", decoded.FileSize, &decoded.plain.FileSize},
		{"filesize_approx", decoded.FileSizeApprox, &decoded.plain.FileSizeApprox},
	} {
		value, err := sourceByteSize(field.raw)
		if err != nil {
			return fmt.Errorf("formats.%s: %w", field.name, err)
		}
		*field.dest = value
	}
	*f = sourceFormat(decoded.plain)
	return nil
}

func sourceByteSize(raw json.RawMessage) (int64, error) {
	value := strings.TrimSpace(string(raw))
	if value == "" || value == "null" {
		return 0, nil
	}
	if size, err := strconv.ParseInt(value, 10, 64); err == nil && size >= 0 {
		return size, nil
	}
	size, err := strconv.ParseFloat(value, 64)
	if err != nil || math.IsNaN(size) || math.IsInf(size, 0) || size < 0 || size >= float64(math.MaxInt64) {
		return 0, errors.New("byte size must be a nonnegative number within int64 range")
	}
	return int64(math.Ceil(size)), nil
}

func ytDLPVersion(path string) (string, error) {
	out, err := execOutput(path, "--version")
	if err != nil {
		return "", err
	}
	return strings.TrimSpace(string(out)), nil
}

func execOutput(path string, args ...string) ([]byte, error) {
	stdout, stderr, err := run(context.Background(), path, args...)
	if err != nil {
		return nil, fmt.Errorf("%w: %s", err, strings.TrimSpace(string(stderr)))
	}
	return stdout, nil
}

func (a *api) probeSource(w http.ResponseWriter, r *http.Request) {
	a.withSource(w, r, func(ctx context.Context, request sourceRequest, rawURL string, _ string) error {
		info, err := a.sourceMetadata(ctx, rawURL)
		if err != nil {
			return err
		}
		writeJSON(w, http.StatusOK, info)
		return nil
	})
}

func downloadContextError(ctx context.Context) error {
	if errors.Is(ctx.Err(), context.DeadlineExceeded) {
		return &httpError{Status: http.StatusGatewayTimeout, Message: "download timeout"}
	}
	return &httpError{Status: 499, Message: "download canceled"}
}

func (a *api) downloadSource(w http.ResponseWriter, r *http.Request) {
	id := r.Header.Get("X-Media-Download-ID")
	if id != "" && !validProgressID(id) {
		http.Error(w, "invalid download ID", 400)
		return
	}
	if !a.beginDownload(id) {
		http.Error(w, "download ID already in use", 409)
		return
	}
	complete := false
	defer func() {
		if !complete {
			a.downloadStage(id, "failed")
		}
	}()
	a.withSource(w, r, func(ctx context.Context, request sourceRequest, rawURL, dir string) error {
		maxDownloadMB := boundedLimit(request.MaxDownloadMB, a.cfg.MaxDownloadMB)
		maxDurationSec := boundedLimit(request.MaxDurationSeconds, a.cfg.MaxDurationSec)
		maxHeight := boundedIntLimit(request.MaxHeight, a.cfg.MaxVideoHeight)
		var info sourceInfo
		var selectedHeight int
		var format string
		var err error
		attemptDir := filepath.Join(dir, "download")
		// Retry only the data transfer once. Signed URLs may expire between
		// extraction and download. Keep the same request deadline and recheck
		// metadata, original audio, limits and formats on the refreshed source.
		for attempt := 0; ; attempt++ {
			a.updateDownload(id, func(p *downloadProgress) { p.Stage = "metadata"; p.Streams = []downloadStream{} })
			info, err = a.sourceMetadata(ctx, rawURL)
			if err != nil {
				return err
			}
			if info.LiveStatus == "is_live" {
				return &httpError{Status: http.StatusUnprocessableEntity, Message: "live streams are not supported"}
			}
			if info.Duration > 0 && info.Duration > float64(maxDurationSec) {
				return &httpError{Status: http.StatusRequestEntityTooLarge, Message: fmt.Sprintf("media duration exceeds %d seconds", maxDurationSec)}
			}

			if hasSourceAudio(info) && len(sourceAudioCandidates(info)) == 0 {
				return &httpError{Status: http.StatusUnprocessableEntity, Message: "cannot identify an original audio track; dubbed or ambiguous tracks were not downloaded"}
			}
			format, selectedHeight = selectDownloadFormat(info, maxDownloadMB, maxHeight)
			if format == "" {
				return &httpError{Status: http.StatusRequestEntityTooLarge, Message: fmt.Sprintf("no downloadable video/audio combination with known size fits %d MiB and height %d; retrying unchanged limits will not help", maxDownloadMB, maxHeight)}
			}
			log.Printf("yt-dlp selected format=%s height=%d source=%s", format, selectedHeight, info.ID)
			a.selectDownloadStreams(id, info, format)
			if err := os.Mkdir(attemptDir, 0700); err != nil {
				return err
			}
			outputTemplate := filepath.Join(attemptDir, "source.%(ext)s")
			maxSize := strconv.FormatInt(maxDownloadMB, 10) + "M"
			args := append(downloadProgressArgs(),
				"--no-playlist", "--no-warnings", "--no-part", "--abort-on-unavailable-fragments",
				"--max-filesize", maxSize,
				"--format", format,
				"--merge-output-format", "mp4",
				"--output", outputTemplate,
				"--", rawURL)
			stderr, err := a.runDownload(ctx, id, args...)
			if err == nil {
				break
			}
			if ctx.Err() != nil {
				return downloadContextError(ctx)
			}
			if attempt != 0 || !strings.Contains(strings.ToLower(string(stderr)), "http error 403:") {
				return processError("yt-dlp", err, stderr)
			}
			// With --no-part even a failed transfer can leave a final-looking file.
			if err := os.RemoveAll(attemptDir); err != nil {
				return err
			}
			log.Printf("yt-dlp HTTP 403; refreshing metadata for one retry")
			select {
			case <-ctx.Done():
				return downloadContextError(ctx)
			case <-time.After(400 * time.Millisecond):
			}
			if _, err := validateSourceURL(ctx, rawURL, net.DefaultResolver.LookupIPAddr); err != nil {
				return &httpError{Status: http.StatusBadRequest, Message: err.Error()}
			}
		}
		a.downloadStage(id, "processing")
		path, err := downloadedSourcePath(attemptDir)
		if err != nil {
			return err
		}
		if selectedHeight > 0 {
			if sourceNeedsVideoNormalization(info, format) {
				path, err = a.normalizeSourceVideo(ctx, path)
			} else {
				path, err = a.remuxVideo(ctx, path)
			}
			if err != nil {
				return err
			}
		}
		stat, err := os.Stat(path)
		if err != nil {
			return err
		}
		if stat.Size() > maxDownloadMB*1024*1024 {
			return &httpError{Status: http.StatusRequestEntityTooLarge, Message: "download exceeds configured limit"}
		}
		contentType := mime.TypeByExtension(strings.ToLower(filepath.Ext(path)))
		if contentType == "" {
			file, err := os.Open(path)
			if err != nil {
				return err
			}
			var header [512]byte
			n, _ := file.Read(header[:])
			_ = file.Close()
			contentType = http.DetectContentType(header[:n])
		}
		w.Header().Set("X-Media-Title", url.QueryEscape(info.Title))
		w.Header().Set("X-Media-Source-ID", info.ID)
		for _, f := range info.Formats {
			if f.ID == format || strings.HasSuffix(format, "+"+f.ID) {
				if hasFormatAudio(f) {
					w.Header().Set("X-Media-Audio-Language", f.Language)
					w.Header().Set("X-Media-Audio-Format", f.ID)
					w.Header().Set("X-Media-Audio-Original", strconv.FormatBool(isOriginalAudio(f)))
				}
			}
		}
		if err := serveFile(w, path, contentType, filepath.Base(path)); err != nil {
			return err
		}
		complete = true
		a.downloadStage(id, "downloaded")
		return nil
	})
}

func (a *api) remuxVideo(ctx context.Context, input string) (string, error) {
	output := filepath.Join(filepath.Dir(input), "ready.mp4")
	_, stderr, err := run(ctx, a.cfg.FFmpegPath,
		"-nostdin", "-hide_banner", "-loglevel", "error", "-y",
		"-i", input, "-map", "0:v:0", "-map", "0:a:0?",
		"-c", "copy", "-shortest", "-avoid_negative_ts", "make_zero",
		"-movflags", "+faststart", output)
	if err != nil {
		return "", processError("ffmpeg remux", err, stderr)
	}
	return output, nil
}

// normalizeSourceVideo converts formats that are fragile in model-side video
// readers (notably AV1/VP9 and high-frame-rate streams) to a conservative MP4.
func (a *api) normalizeSourceVideo(ctx context.Context, input string) (string, error) {
	output := filepath.Join(filepath.Dir(input), "ready.mp4")
	_, stderr, err := run(ctx, a.cfg.FFmpegPath,
		"-nostdin", "-hide_banner", "-loglevel", "error", "-y",
		"-i", input, "-map", "0:v:0", "-map", "0:a:0?",
		"-vf", "fps=30", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
		"-pix_fmt", "yuv420p", "-profile:v", "high", "-level", "4.0",
		"-c:a", "aac", "-b:a", "128k", "-ar", "48000",
		"-shortest", "-avoid_negative_ts", "make_zero", "-movflags", "+faststart", output)
	if err != nil {
		return "", processError("ffmpeg normalize", err, stderr)
	}
	return output, nil
}

func (a *api) withSource(w http.ResponseWriter, r *http.Request, fn func(context.Context, sourceRequest, string, string) error) {
	var request sourceRequest
	decoder := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxSourceRequestBytes))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&request); err != nil {
		writeError(w, &httpError{Status: http.StatusBadRequest, Message: "body must be JSON containing a url"})
		return
	}
	rawURL, err := validateSourceURL(r.Context(), request.URL, net.DefaultResolver.LookupIPAddr)
	if err != nil {
		writeError(w, &httpError{Status: http.StatusBadRequest, Message: err.Error()})
		return
	}

	select {
	case a.sem <- struct{}{}:
		defer func() { <-a.sem }()
	case <-r.Context().Done():
		writeError(w, &httpError{Status: 499, Message: "request canceled"})
		return
	}
	ctx, cancel := context.WithTimeout(r.Context(), a.cfg.ProcessTimeout)
	defer cancel()
	dir, err := os.MkdirTemp(a.cfg.TempDir, "source-")
	if err != nil {
		writeError(w, fmt.Errorf("create source directory: %w", err))
		return
	}
	defer os.RemoveAll(dir)
	if err := fn(ctx, request, rawURL, dir); err != nil {
		writeError(w, err)
	}
}

func boundedLimit(requested, maximum int64) int64 {
	if requested <= 0 || requested > maximum {
		return maximum
	}
	return requested
}

func boundedIntLimit(requested, maximum int) int {
	if requested <= 0 || requested > maximum {
		return maximum
	}
	return requested
}

// selectDownloadFormat chooses the highest resolution whose video and audio
// estimates fit together. yt-dlp's --max-filesize is per stream and cannot
// prevent two individually small streams from exceeding the final limit.
func selectDownloadFormat(info sourceInfo, maxDownloadMB int64, maxHeight int) (string, int) {
	limit := maxDownloadMB * 1024 * 1024 * 98 / 100
	allowedAudio := sourceAudioCandidates(info)
	hasAudio := hasSourceAudio(info)
	hasVideo := false
	for _, format := range info.Formats {
		// Progressive MP4 entries from X can omit both codec fields even
		// though their dimensions identify them as video.
		if format.Height > 0 && format.VideoCodec != "none" {
			hasVideo = true
			break
		}
	}
	if !hasVideo {
		if len(info.Formats) == 0 {
			// Some generic extractors expose no track inventory. Preserve their
			// fallback, without reporting a confirmed original audio track.
			return "bestaudio/best", 0
		}
		// Do not let bestaudio select a localized dub after we inspected tracks.
		best, score := "", int64(-1)
		for _, audio := range info.Formats {
			if !allowedAudio[audio.ID] || sourceFormatSize(audio, info.Duration) > limit {
				continue
			}
			if value := formatScore(sourceFormat{}, audio); value > score {
				best, score = audio.ID, value
			}
		}
		return best, 0
	}
	bestFormat, bestHeight, bestScore := "", 0, int64(-1)
	for _, video := range info.Formats {
		videoSize := sourceFormatSize(video, info.Duration)
		if video.ID == "" || video.Height < 1 || video.Height > maxHeight || videoSize < 1 || video.VideoCodec == "none" {
			continue
		}
		// A source with no declared audio needs no audio partner. This also
		// permits progressive video with missing codec metadata; normalization
		// inspects its actual streams. If audio exists anywhere in the source,
		// keep the original-track and combined-size rules below: do not silently
		// discard audio merely because it is ambiguous or will not fit.
		if !hasAudio {
			if videoSize <= limit {
				if score := formatScore(video, sourceFormat{}); score > bestScore {
					bestFormat, bestHeight, bestScore = video.ID, video.Height, score
				}
			}
			continue
		}
		if video.AudioCodec != "" && video.AudioCodec != "none" {
			if videoSize <= limit && allowedAudio[video.ID] {
				score := formatScore(video, sourceFormat{})
				if score > bestScore {
					bestFormat, bestHeight, bestScore = video.ID, video.Height, score
				}
			}
			continue
		}
		for _, audio := range info.Formats {
			audioSize := sourceFormatSize(audio, info.Duration)
			if audioSize < 1 || audio.VideoCodec != "none" || audio.AudioCodec == "" || audio.AudioCodec == "none" || videoSize+audioSize > limit {
				continue
			}
			if !allowedAudio[audio.ID] {
				continue
			}
			score := formatScore(video, audio)
			if score > bestScore {
				bestFormat, bestHeight, bestScore = video.ID+"+"+audio.ID, video.Height, score
			}
		}
	}
	if bestFormat != "" {
		return bestFormat, bestHeight
	}
	return "", 0
}

func hasFormatAudio(f sourceFormat) bool {
	if f.AudioCodec == "none" {
		return false
	}
	if f.AudioCodec != "" || f.VideoCodec == "none" {
		return true
	}
	// Generic audio extractors sometimes know the container but not the codec.
	switch strings.ToLower(f.Extension) {
	case "mp3", "m4a", "aac", "ogg", "opus", "wav", "flac", "weba", "mka":
		return true
	}
	return false
}

func hasSourceAudio(info sourceInfo) bool {
	for _, f := range info.Formats {
		if hasFormatAudio(f) {
			return true
		}
	}
	return false
}

func isOriginalAudio(f sourceFormat) bool {
	// yt-dlp's YouTube extractor uses 10 for original, 5 for default.
	return hasFormatAudio(f) && (f.LanguagePref == 10 || strings.Contains(strings.ToLower(f.FormatNote), "original"))
}

func sourceAudioCandidates(info sourceInfo) map[string]bool {
	original := false
	languages := map[string]bool{}
	for _, f := range info.Formats {
		if !hasFormatAudio(f) {
			continue
		}
		original = original || isOriginalAudio(f)
		if f.Language != "" {
			languages[f.Language] = true
		}
	}
	allowed := map[string]bool{}
	for _, f := range info.Formats {
		if !hasFormatAudio(f) || f.ID == "" {
			continue
		}
		if original {
			if isOriginalAudio(f) {
				allowed[f.ID] = true
			}
			continue
		}
		note := strings.ToLower(f.FormatNote)
		if strings.Contains(note, "dub") || strings.Contains(note, "descriptive") || f.LanguagePref == -10 {
			continue
		}
		if info.Language != "" && f.Language != "" && f.Language != info.Language {
			continue
		}
		// With multiple languages, an unlabelled/default track is not proof of
		// original audio. A declared primary language can resolve the selection.
		if len(languages) > 1 && (info.Language == "" || f.Language == "") {
			continue
		}
		allowed[f.ID] = true
	}
	return allowed
}

func knownFormatSize(format sourceFormat) int64 {
	if format.FileSize > 0 {
		return format.FileSize
	}
	return format.FileSizeApprox
}

// HLS manifests often provide bitrate and duration but no content length.
// Use those declared values with overhead for selection; --max-filesize and
// the downloaded-file size check still enforce the configured response limit.
func sourceFormatSize(format sourceFormat, duration float64) int64 {
	if size := knownFormatSize(format); size > 0 {
		return size
	}
	if duration <= 0 || format.Bitrate <= 0 {
		return 0
	}
	estimate := duration * format.Bitrate * 1000 / 8 * 1.10
	if math.IsNaN(estimate) || math.IsInf(estimate, 0) || estimate >= float64(math.MaxInt64) {
		return 0
	}
	return int64(math.Ceil(estimate))
}

func formatScore(video, audio sourceFormat) int64 {
	codec := strings.ToLower(video.VideoCodec)
	// Model-side FFmpeg/Decord is much more reliable with ordinary H.264 at
	// 30fps or below. Prefer compatible 480p over 720p AV1/VP9 or 60fps.
	score := int64(video.Height) * 1_000_000_000
	if isModelSafeVideo(codec, video.FPS) {
		score += 2_000_000_000_000
	}
	if video.Extension == "mp4" {
		score += 100_000_000
	}
	if strings.HasPrefix(codec, "avc1") || strings.HasPrefix(codec, "h264") {
		score += 50_000_000
	}
	if audio.Extension == "m4a" || strings.HasPrefix(strings.ToLower(audio.AudioCodec), "mp4a") {
		score += 10_000_000
	}
	if strings.Contains(strings.ToLower(audio.FormatNote), "drc") || strings.Contains(strings.ToLower(audio.ID), "drc") {
		score -= 5_000_000
	}
	score += knownFormatSize(audio) / 1024
	return score
}

func isModelSafeVideo(codec string, fps float64) bool {
	codec = strings.ToLower(codec)
	isH264 := strings.HasPrefix(codec, "avc1") || strings.HasPrefix(codec, "h264")
	return isH264 && (fps <= 0 || fps <= 30.5)
}

func sourceNeedsVideoNormalization(info sourceInfo, selected string) bool {
	videoID := strings.SplitN(selected, "+", 2)[0]
	for _, format := range info.Formats {
		if format.ID == videoID {
			return !isModelSafeVideo(format.VideoCodec, format.FPS)
		}
	}
	// A fallback selector expression does not identify one metadata entry.
	return true
}

func (a *api) sourceMetadata(ctx context.Context, rawURL string) (sourceInfo, error) {
	stdout, stderr, err := run(ctx, a.currentYtdlp(),
		"--print", sourceMetadataTemplate, "--skip-download", "--no-playlist", "--no-warnings", "--", rawURL)
	if err != nil {
		return sourceInfo{}, processError("yt-dlp", err, stderr)
	}
	var projected struct {
		Metadata sourceInfo     `json:"metadata"`
		Formats  []sourceFormat `json:"formats"`
	}
	if err := json.Unmarshal(stdout, &projected); err != nil {
		return sourceInfo{}, &httpError{Status: http.StatusUnprocessableEntity, Message: fmt.Sprintf("yt-dlp metadata decode failed (%d bytes): %v", len(stdout), err)}
	}
	info := projected.Metadata
	info.Formats = projected.Formats
	if info.ID == "" && info.Title == "" {
		return sourceInfo{}, &httpError{Status: http.StatusUnprocessableEntity, Message: "yt-dlp found no media"}
	}
	if info.Duration > 0 && info.Duration > float64(a.cfg.MaxDurationSec) {
		return sourceInfo{}, &httpError{Status: http.StatusRequestEntityTooLarge, Message: fmt.Sprintf("media duration exceeds %d seconds", a.cfg.MaxDurationSec)}
	}
	return info, nil
}

func downloadedSourcePath(dir string) (string, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return "", err
	}
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasPrefix(entry.Name(), "source.") || strings.HasSuffix(entry.Name(), ".part") || strings.HasSuffix(entry.Name(), ".ytdl") {
			continue
		}
		return filepath.Join(dir, entry.Name()), nil
	}
	return "", &httpError{Status: http.StatusUnprocessableEntity, Message: "yt-dlp completed without a media file"}
}

type ipLookup func(context.Context, string) ([]net.IPAddr, error)

func validateSourceURL(ctx context.Context, raw string, lookup ipLookup) (string, error) {
	raw = strings.TrimSpace(raw)
	parsed, err := url.Parse(raw)
	if err != nil || (parsed.Scheme != "http" && parsed.Scheme != "https") || parsed.Hostname() == "" {
		return "", errors.New("url must use http or https")
	}
	if parsed.User != nil {
		return "", errors.New("url credentials are not allowed")
	}
	if ip := net.ParseIP(parsed.Hostname()); ip != nil {
		if !isPublicIP(ip) {
			return "", errors.New("local and private network urls are not allowed")
		}
		return parsed.String(), nil
	}
	addresses, err := lookup(ctx, parsed.Hostname())
	if err != nil || len(addresses) == 0 {
		return "", errors.New("url host could not be resolved")
	}
	for _, address := range addresses {
		if !isPublicIP(address.IP) {
			return "", errors.New("local and private network urls are not allowed")
		}
	}
	return parsed.String(), nil
}

func isPublicIP(ip net.IP) bool {
	return ip != nil && !ip.IsLoopback() && !ip.IsPrivate() && !ip.IsLinkLocalUnicast() &&
		!ip.IsLinkLocalMulticast() && !ip.IsUnspecified() && !ip.IsMulticast()
}
