package server

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"time"
)

var ytExpired = errors.New("전송 기한 만료. YouTube Studio에서 중복 여부를 확인한 후 다시 시작하세요.")

func ytTransfer(ctx context.Context, client *http.Client, token func(context.Context) (string, error), file io.ReaderAt, size int64, mime string, metadata []byte, session string, save func(string) error, progress func(int64)) (string, error) {
	c := ytOAuthNoRedirectClient(client)
	send := func(req *http.Request) (*http.Response, error) {
		access, err := token(ctx)
		if err != nil {
			return nil, err
		}
		req.Header.Set("Authorization", "Bearer "+access)
		resp, err := c.Do(req)
		if err != nil {
			return nil, errors.New("YouTube 연결 오류")
		}
		return resp, nil
	}
	probe := session != ""
	if !probe {
		req, _ := http.NewRequestWithContext(ctx, "POST", "https://www.googleapis.com/upload/youtube/v3/videos?uploadType=resumable&part=snippet,status", bytes.NewReader(metadata))
		req.Header.Set("Content-Type", "application/json; charset=UTF-8")
		req.Header.Set("X-Upload-Content-Length", strconv.FormatInt(size, 10))
		req.Header.Set("X-Upload-Content-Type", mime)
		res, err := send(req)
		if err != nil {
			return "", err
		}
		res.Body.Close()
		if res.StatusCode/100 != 2 {
			return "", fmt.Errorf("YouTube 업로드 접수 실패 (HTTP %d)", res.StatusCode)
		}
		session = res.Header.Get("Location")
	}
	u, err := url.Parse(session)
	if err != nil || u.Scheme != "https" || u.User != nil || !strings.HasSuffix(u.Host, ".googleapis.com") {
		return "", errors.New("YouTube 전송 주소 오류")
	}
	if !probe {
		if err := save(session); err != nil {
			return "", err
		}
	}
	var offset int64
	failures := 0
	for {
		if err := ctx.Err(); err != nil {
			return "", err
		}
		if failures > 4 {
			return "", errors.New("전송 중단. 잠시 후 재개하세요.")
		}
		if failures > 0 && probe {
			select {
			case <-ctx.Done():
				return "", ctx.Err()
			case <-time.After(time.Second << (failures - 1)):
			}
		}
		n := min(int64(8<<20), size-offset)
		req, _ := http.NewRequestWithContext(ctx, "PUT", session, nil)
		if probe {
			req.Header.Set("Content-Range", fmt.Sprintf("bytes */%d", size))
		} else {
			req.Body = io.NopCloser(io.NewSectionReader(file, offset, n))
			req.ContentLength = n
			req.Header.Set("Content-Type", mime)
			req.Header.Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", offset, offset+n-1, size))
		}
		res, err := send(req)
		if err != nil {
			failures++
			probe = true
			continue
		}
		raw, readErr := io.ReadAll(io.LimitReader(res.Body, 1<<20))
		res.Body.Close()
		switch {
		case res.StatusCode == 200 || res.StatusCode == 201:
			var out struct {
				ID string `json:"id"`
			}
			if readErr != nil || json.Unmarshal(raw, &out) != nil || out.ID == "" {
				failures++
				probe = true
				continue
			}
			return out.ID, nil
		case res.StatusCode == 308:
			next := int64(0)
			if r := res.Header.Get("Range"); r != "" {
				end, e := strconv.ParseInt(strings.TrimPrefix(r, "bytes=0-"), 10, 64)
				if e != nil || !strings.HasPrefix(r, "bytes=0-") || end < 0 || end >= size {
					return "", errors.New("YouTube 전송 범위 오류")
				}
				next = end + 1
			}
			if next < offset || (!probe && next > offset+n) {
				return "", errors.New("YouTube 전송 위치 불일치")
			}
			if next > offset {
				failures = 0
			} else if !probe || next == size {
				failures++
			}
			offset = next
			progress(offset)
			probe = offset == size
		case res.StatusCode == 404 || res.StatusCode == 410:
			return "", ytExpired
		case res.StatusCode >= 500 || res.StatusCode == 429:
			failures++
			probe = true
		default:
			return "", fmt.Errorf("YouTube 전송 실패 (HTTP %d)", res.StatusCode)
		}
	}
}
