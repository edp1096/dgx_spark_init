package server

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"image"
	"image/jpeg"
	"net/url"
	"regexp"
	"strings"
	"sync"
	"time"

	"golang.org/x/image/draw"
	_ "golang.org/x/image/webp"
	"sparktalk/internal/webtools"
)

type shortPhoto struct {
	ID      string `json:"id"`
	Page    string `json:"foreign_landing_url"`
	License string `json:"license"`
	JPEG    []byte `json:"-"`
}
type photoFetch func(context.Context, string, int) ([]byte, string, string, error)

var photoID = regexp.MustCompile(`^[a-f0-9]{8}(-[a-f0-9]{4}){3}-[a-f0-9]{12}$`)
var photoQuery = regexp.MustCompile(`^[a-z]+( [a-z]+){0,4}$`)

func shortJPEG(raw []byte, maxSide int) []byte {
	cfg, _, err := image.DecodeConfig(bytes.NewReader(raw))
	if err != nil || min(cfg.Width, cfg.Height) < 100 || max(cfg.Width, cfg.Height) > 4096 || cfg.Width*cfg.Height > 6_000_000 {
		return nil
	}
	img, _, err := image.Decode(bytes.NewReader(raw))
	if err != nil {
		return nil
	}
	if side := max(cfg.Width, cfg.Height); side > maxSide {
		dst := image.NewRGBA(image.Rect(0, 0, cfg.Width*maxSide/side, cfg.Height*maxSide/side))
		draw.BiLinear.Scale(dst, dst.Bounds(), img, img.Bounds(), draw.Src, nil)
		img = dst
	}
	var buf bytes.Buffer
	if jpeg.Encode(&buf, img, &jpeg.Options{Quality: 90}) != nil {
		return nil
	}
	return buf.Bytes()
}

// Only generic object/place keywords leave Talk. Fetch thumbnails by provider
// ID through the public-network transport, never from a model-supplied URL.
func searchShortPhotos(ctx context.Context, q string, fetch photoFetch) []shortPhoto {
	if !photoQuery.MatchString(q) || len(q) > 55 {
		return nil
	}
	const base = "https://api.openverse.org/v1/images/"
	raw, _, _, err := fetch(ctx, base+"?license=cc0,pdm&page_size=10&mature=false&q="+url.QueryEscape(q), 256<<10)
	var result struct {
		Results []struct {
			shortPhoto
			Source string
		}
	}
	if err != nil || json.Unmarshal(raw, &result) != nil {
		return nil
	}
	var photos []shortPhoto
	counts := map[string]int{}
	for _, v := range result.Results {
		if !photoID.MatchString(v.ID) || (v.License != "cc0" && v.License != "pdm") || !strings.HasPrefix(v.Page, "https://") {
			continue
		}
		if counts[v.Source] >= 3 {
			continue
		}
		counts[v.Source]++
		photos = append(photos, v.shortPhoto)
		if len(photos) == 4 {
			break
		}
	}
	var wg sync.WaitGroup
	for i := range photos {
		wg.Add(1)
		go func() {
			defer wg.Done()
			raw, _, _, err := fetch(ctx, base+photos[i].ID+"/thumb/", 2<<20)
			if err == nil {
				photos[i].JPEG = shortJPEG(raw, 768)
			}
		}()
	}
	wg.Wait()
	seen := map[[32]byte]bool{}
	out := photos[:0]
	for _, p := range photos {
		h := sha256.Sum256(p.JPEG)
		if len(p.JPEG) > 0 && !seen[h] {
			out = append(out, p)
			seen[h] = true
		}
	}
	return out
}

func (s *Server) chooseShortPhoto(ctx context.Context, q string) (shortPhoto, string) {
	fetchCtx, cancel := context.WithTimeout(ctx, 12*time.Second)
	defer cancel()
	results := searchShortPhotos(fetchCtx, q, webtools.New(4, 7*time.Second).Resource)
	if len(results) == 0 {
		return shortPhoto{}, "no_candidates"
	}
	var images []string
	for _, v := range results {
		images = append(images, "data:image/jpeg;base64,"+base64.StdEncoding.EncodeToString(shortJPEG(v.JPEG, 384)))
	}
	input, _ := json.Marshal(map[string]string{"object": q})
	result, err := s.shortsAuthor(ctx, shortsRequest{Phase: "photo_selection", Data: input, Images: images})
	if err != nil {
		return shortPhoto{}, "review_unavailable"
	}
	var pick struct{ Index int }
	if json.Unmarshal(result.(json.RawMessage), &pick) != nil || pick.Index < 1 || pick.Index > len(results) {
		return shortPhoto{}, "rejected"
	}
	return results[pick.Index-1], fmt.Sprintf("photo_%d", pick.Index)
}
