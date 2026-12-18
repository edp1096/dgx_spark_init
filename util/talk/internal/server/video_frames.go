package server

import (
	"bytes"
	"context"
	"encoding/base64"
	"fmt"
	"image"
	"image/jpeg"
	"io"
	"net/http"
	"strings"
	"time"

	"sparktalk/internal/db"
)

func (s *Server) videoFrameSheet(ctx context.Context, item db.Attachment, endpoint string) (output []byte, duration string, resultErr error) {
	release, err := s.acquireWorkload(ctx, "extra-media")
	if err != nil {
		return nil, "", err
	}
	defer finishWorkload(release, &resultErr)
	file, err := s.media.Open(item)
	if err != nil {
		return nil, "", err
	}
	defer file.Close()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, strings.TrimRight(endpoint, "/")+"/v1/video/frames", file)
	if err != nil {
		return nil, "", err
	}
	req.Header.Set("Content-Type", item.MIME)
	resp, err := (&http.Client{Timeout: 5 * time.Minute}).Do(req)
	if err != nil {
		return nil, "", fmt.Errorf("영상 프레임 추출: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, "", fmt.Errorf("영상 프레임 추출: HTTP %d (Extra Media 업데이트와 연결을 확인하세요)", resp.StatusCode)
	}
	const limit = 8 << 20
	data, err := io.ReadAll(io.LimitReader(resp.Body, limit+1))
	if err != nil {
		return nil, "", err
	}
	if len(data) > limit || http.DetectContentType(data) != "image/jpeg" {
		return nil, "", fmt.Errorf("invalid video frame image")
	}
	return data, resp.Header.Get("X-Video-Duration"), nil
}

// Extra Media samples eight 512px squares in row-major order. Keep a single
// image on backends with tighter image-count limits and on legacy layouts.
func videoFrameURLs(sheet []byte, separate bool) []string {
	asURL := func(data []byte) string { return "data:image/jpeg;base64," + base64.StdEncoding.EncodeToString(data) }
	single := func() []string { return []string{asURL(sheet)} }
	if !separate {
		return single()
	}
	const side = 512
	cfg, err := jpeg.DecodeConfig(bytes.NewReader(sheet))
	if err != nil || cfg.Width != 4*side || cfg.Height != 2*side {
		return single()
	}
	img, err := jpeg.Decode(bytes.NewReader(sheet))
	if err != nil {
		return single()
	}
	tiles, ok := img.(interface {
		SubImage(image.Rectangle) image.Image
	})
	if !ok {
		return single()
	}
	urls := make([]string, 0, 8)
	var buf bytes.Buffer
	for i := 0; i < 8; i++ {
		x, y := i%4*side, i/4*side
		buf.Reset()
		if err := jpeg.Encode(&buf, tiles.SubImage(image.Rect(x, y, x+side, y+side)), &jpeg.Options{Quality: 94}); err != nil {
			return single()
		}
		urls = append(urls, asURL(buf.Bytes()))
	}
	return urls
}
