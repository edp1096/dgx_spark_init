package main

import (
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestSourceForbiddenDownloadRetry(t *testing.T) {
	for _, tc := range []struct {
		name, calls string
		status      int
	}{
		{"refresh", "MAMA", 200}, {"permanent", "MAMA", 422}, {"notfound", "MA", 422}, {"metadata", "M", 422}, {"duration", "MAM", 413}, {"dubbed", "MAM", 422}, {"oversize", "MAM", 413}, {"timeout", "MA", 504},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			binary := filepath.Join(dir, "yt-dlp")
			t.Setenv("CASE", tc.name)
			t.Setenv("TRACE", filepath.Join(dir, "trace"))
			const script = `#!/bin/sh
set -eu
if [ "$1" = --print ]; then
 printf M >> "$TRACE"
 if [ "$CASE" = metadata ]; then echo 'HTTP Error 403: Forbidden' >&2;exit 1;fi
 id=old;duration=5;size=1024;note=original
 if [ "$(cat "$TRACE")" = MAM ];then
  id=new
  case "$CASE" in
   duration) duration=40;;
   dubbed) note=dubbed;;
   oversize) size=30000000;;
  esac
 fi
 printf '{"metadata":{"id":"a","duration":%d},"formats":[{"format_id":"%s","filesize":%d,"acodec":"aac","vcodec":"none","format_note":"%s"}]}' "$duration" "$id" "$size" "$note"
 exit 0
fi
printf A >> "$TRACE"
while [ "$#" -gt 0 ];do
 case "$1" in
 --output) output="$(dirname "$2")/source.m4a";;
 --format) format="$2";;
 esac
 shift
done
[ ! -e "$output" ] || exit 4
if [ "$format" = old ] || [ "$CASE" = permanent ];then
 echo partial >"$output"
 if [ "$CASE" = notfound ];then echo 'HTTP Error 404: Not Found' >&2;exit 1;fi
 echo 'ERROR: unable to download video data: HTTP Error 403: Forbidden' >&2
 exit 1
fi
printf fresh >"$output"
`
			if err := os.WriteFile(binary, []byte(script), 0700); err != nil {
				t.Fatal(err)
			}
			a := &api{cfg: config{TempDir: dir, YtDLPPath: binary, UpdateDir: dir + "/override", MaxDownloadMB: 64, MaxDurationSec: 120, MaxVideoHeight: 720, ProcessTimeout: 5 * time.Second}, sem: make(chan struct{}, 1)}
			if tc.name == "timeout" {
				a.cfg.ProcessTimeout = 200 * time.Millisecond
			}
			req := httptest.NewRequest("POST", "/v1/source/download", strings.NewReader(`{"url":"https://93.184.216.34/video","max_duration_seconds":30,"max_download_mb":10}`))
			req.Header.Set("X-Media-Download-ID", testDownloadID)
			w := httptest.NewRecorder()
			a.downloadSource(w, req)
			trace, _ := os.ReadFile(filepath.Join(dir, "trace"))
			if w.Code != tc.status || string(trace) != tc.calls {
				t.Fatalf("HTTP %d, calls %s: %s", w.Code, trace, w.Body.String())
			}
			p := progressSnapshot(t, a)
			if tc.status == 200 {
				if w.Body.String() != "fresh" || p.Stage != "downloaded" || len(p.Streams) != 1 || p.Streams[0].ID != "new" {
					t.Fatalf("stale result %q %+v", w.Body.String(), p)
				}
			} else if p.Stage != "failed" {
				t.Fatalf("failure stage %s", p.Stage)
			}
		})
	}
}
