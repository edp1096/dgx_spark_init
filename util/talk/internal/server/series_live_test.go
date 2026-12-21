package server

import (
	"context"
	"net/http"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestSeriesLiveReadCalendar(t *testing.T) {
	if os.Getenv("TALK_TEST_YOUTUBE_READ") != "1" {
		t.Skip("requires connected channel")
	}
	root, _ := os.UserHomeDir()
	var a ytAccount
	if err := ytRead(filepath.Join(root, ".local/share/sparktalk/credentials/youtube/account.json"), &a); err != nil {
		t.Fatal(err)
	}
	c := &http.Client{Timeout: 20 * time.Second}
	if time.Until(a.Tokens.Expiry) < time.Minute {
		tokens, err := ytRefresh(context.Background(), c, a.ID, a.Secret, a.Tokens.Refresh)
		if err != nil {
			t.Fatal(err)
		}
		a.Tokens = tokens
	}
	slots, e := ytCalendar(context.Background(), ytOAuthNoRedirectClient(c), a.Tokens.Access, a.Channel)
	if e != nil {
		t.Fatal(e)
	}
	t.Logf("future reservations %d", len(slots))
}
