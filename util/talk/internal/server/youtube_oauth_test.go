package server

import (
	"context"
	"crypto/sha256"
	"encoding/base64"
	"errors"
	"io"
	"net/http"
	"net/url"
	"reflect"
	"strings"
	"testing"
	"time"
)

type ytOAuthRoundTripFunc func(*http.Request) (*http.Response, error)

func (f ytOAuthRoundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) {
	return f(r)
}

func ytOAuthFakeClient(fn func(*http.Request) (*http.Response, error)) *http.Client {
	return &http.Client{Transport: ytOAuthRoundTripFunc(fn)}
}

func ytOAuthResponse(status int, body string) *http.Response {
	return &http.Response{
		StatusCode:    status,
		Header:        make(http.Header),
		Body:          io.NopCloser(strings.NewReader(body)),
		ContentLength: int64(len(body)),
	}
}

func ytOAuthAssertSafeError(t *testing.T, err error, secrets ...string) {
	t.Helper()
	if err == nil {
		t.Fatal("expected an error")
	}
	msg := strings.ToLower(err.Error())
	forbidden := append([]string{"http://", "https://", "googleapis.com", "google.com"}, secrets...)
	for _, bad := range forbidden {
		if bad != "" && strings.Contains(msg, strings.ToLower(bad)) {
			t.Errorf("error %q leaks %q", err.Error(), bad)
		}
	}
}

func ytOAuthAssertPostForm(t *testing.T, r *http.Request, wantURL string, want url.Values) {
	t.Helper()
	if r.Method != http.MethodPost {
		t.Errorf("method = %q, want POST", r.Method)
	}
	if got := r.URL.String(); got != wantURL {
		t.Errorf("URL = %q, want %q", got, wantURL)
	}
	if got := r.Header.Get("Content-Type"); got != "application/x-www-form-urlencoded" {
		t.Errorf("Content-Type = %q, want form encoding", got)
	}
	if got := r.Header.Get("Authorization"); got != "" {
		t.Errorf("unexpected Authorization header %q", got)
	}
	if err := r.ParseForm(); err != nil {
		t.Errorf("ParseForm: %v", err)
		return
	}
	if !reflect.DeepEqual(r.PostForm, want) {
		t.Errorf("form = %v, want %v", r.PostForm, want)
	}
}

func ytOAuthAssertExpiry(t *testing.T, expiry, before, after time.Time, d time.Duration) {
	t.Helper()
	if expiry.Before(before.Add(d-time.Second)) || expiry.After(after.Add(d+time.Second)) {
		t.Errorf("expiry = %v, want about %v between %v and %v", expiry, d, before, after)
	}
}

func TestYtAuthURL(t *testing.T) {
	const (
		clientID = "client-id"
		redirect = "https://app.test/oauth/callback?x=1"
		state    = "state value"
		verifier = "verifier-abcdefghijklmnopqrstuvwxyz-0123456789"
	)
	raw := ytAuthURL(clientID, redirect, state, verifier)
	u, err := url.Parse(raw)
	if err != nil {
		t.Fatalf("parse auth URL: %v", err)
	}
	if u.Scheme != "https" || u.Host != "accounts.google.com" || u.Path != "/o/oauth2/v2/auth" {
		t.Fatalf("auth endpoint = %q", u.Scheme+"://"+u.Host+u.Path)
	}
	q := u.Query()
	want := map[string]string{
		"client_id":             clientID,
		"redirect_uri":          redirect,
		"response_type":         "code",
		"state":                 state,
		"access_type":           "offline",
		"prompt":                "consent",
		"scope":                 "https://www.googleapis.com/auth/youtube.upload https://www.googleapis.com/auth/youtube.readonly",
		"code_challenge_method": "S256",
	}
	sum := sha256.Sum256([]byte(verifier))
	want["code_challenge"] = base64.RawURLEncoding.EncodeToString(sum[:])
	if len(q) != len(want) {
		t.Errorf("query has %d parameters, want %d: %v", len(q), len(want), q)
	}
	for key, value := range want {
		if got := q.Get(key); got != value {
			t.Errorf("query %s = %q, want %q", key, got, value)
		}
	}
	if strings.Contains(raw, verifier) {
		t.Error("auth URL contains the PKCE verifier")
	}
}

func TestYtExchange(t *testing.T) {
	const (
		clientID = "client-id"
		secret   = "client-secret"
		redirect = "https://app.test/oauth/callback"
		verifier = "verifier-1"
		code     = "code-1"
	)
	wantForm := url.Values{
		"grant_type":    {"authorization_code"},
		"code":          {code},
		"redirect_uri":  {redirect},
		"client_id":     {clientID},
		"client_secret": {secret},
		"code_verifier": {verifier},
	}
	client := ytOAuthFakeClient(func(r *http.Request) (*http.Response, error) {
		ytOAuthAssertPostForm(t, r, "https://oauth2.googleapis.com/token", wantForm)
		return ytOAuthResponse(http.StatusOK, `{"access_token":"access-1","refresh_token":"refresh-1","expires_in":3600,"token_type":"Bearer"}`), nil
	})
	before := time.Now()
	tok, err := ytExchange(context.Background(), client, clientID, secret, redirect, verifier, code)
	after := time.Now()
	if err != nil {
		t.Fatalf("ytExchange: %v", err)
	}
	if tok.Access != "access-1" || tok.Refresh != "refresh-1" {
		t.Fatalf("tokens = %+v", tok)
	}
	ytOAuthAssertExpiry(t, tok.Expiry, before, after, time.Hour)
}

func TestYtExchangeErrors(t *testing.T) {
	const (
		secret   = "client-secret-xyz"
		code     = "code-xyz"
		verifier = "verifier-xyz"
		redirect = "https://app.test/cb"
		access   = "access-xyz"
	)
	transportErr := errors.New("POST https://oauth2.googleapis.com/token?client_secret=" + secret + "&code=" + code + " failed")
	cases := []struct {
		name   string
		status int
		body   string
		err    error
	}{
		{
			name:   "bad status",
			status: http.StatusBadRequest,
			body:   `{"error":"invalid_grant","error_description":"` + secret + ` ` + code + ` ` + access + ` https://oauth2.googleapis.com/token"}`,
		},
		{
			name:   "malformed json",
			status: http.StatusOK,
			body:   `{"access_token":` + access + ` ` + secret,
		},
		{
			name:   "missing access token",
			status: http.StatusOK,
			body:   `{"refresh_token":"` + secret + `","expires_in":3600}`,
		},
		{
			name: "transport error",
			err:  transportErr,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			calls := 0
			client := ytOAuthFakeClient(func(r *http.Request) (*http.Response, error) {
				calls++
				if tc.err != nil {
					return nil, tc.err
				}
				return ytOAuthResponse(tc.status, tc.body), nil
			})
			tok, err := ytExchange(context.Background(), client, "client-id", secret, redirect, verifier, code)
			ytOAuthAssertSafeError(t, err, secret, code, verifier, redirect, access)
			if tok != (ytTokens{}) {
				t.Errorf("tokens = %+v, want zero value", tok)
			}
			if calls != 1 {
				t.Errorf("transport calls = %d, want 1", calls)
			}
		})
	}
}

func TestYtRefresh(t *testing.T) {
	const (
		clientID = "client-id"
		secret   = "client-secret"
		oldToken = "refresh-old"
	)
	wantForm := url.Values{
		"grant_type":    {"refresh_token"},
		"refresh_token": {oldToken},
		"client_id":     {clientID},
		"client_secret": {secret},
	}
	cases := []struct {
		name        string
		body        string
		wantRefresh string
	}{
		{
			name:        "preserves omitted refresh token",
			body:        `{"access_token":"access-2","expires_in":120}`,
			wantRefresh: oldToken,
		},
		{
			name:        "preserves empty refresh token",
			body:        `{"access_token":"access-2","refresh_token":"","expires_in":120}`,
			wantRefresh: oldToken,
		},
		{
			name:        "uses rotated refresh token",
			body:        `{"access_token":"access-2","refresh_token":"refresh-new","expires_in":120}`,
			wantRefresh: "refresh-new",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			client := ytOAuthFakeClient(func(r *http.Request) (*http.Response, error) {
				ytOAuthAssertPostForm(t, r, "https://oauth2.googleapis.com/token", wantForm)
				return ytOAuthResponse(http.StatusOK, tc.body), nil
			})
			before := time.Now()
			tok, err := ytRefresh(context.Background(), client, clientID, secret, oldToken)
			after := time.Now()
			if err != nil {
				t.Fatalf("ytRefresh: %v", err)
			}
			if tok.Access != "access-2" || tok.Refresh != tc.wantRefresh {
				t.Fatalf("tokens = %+v, want access-2 and refresh %q", tok, tc.wantRefresh)
			}
			ytOAuthAssertExpiry(t, tok.Expiry, before, after, 2*time.Minute)
		})
	}
}

func TestYtRefreshErrors(t *testing.T) {
	const (
		secret = "client-secret-xyz"
		old    = "refresh-old-xyz"
		access = "access-xyz"
	)
	transportErr := errors.New("POST https://oauth2.googleapis.com/token failed for " + old + " " + secret)
	cases := []struct {
		name   string
		status int
		body   string
		err    error
	}{
		{
			name:   "bad status",
			status: http.StatusUnauthorized,
			body:   `{"error":"invalid_grant","error_description":"` + old + ` ` + secret + ` https://oauth2.googleapis.com/token"}`,
		},
		{
			name:   "malformed json",
			status: http.StatusOK,
			body:   `{"access_token":` + access + ` ` + secret,
		},
		{
			name:   "missing access token",
			status: http.StatusOK,
			body:   `{"refresh_token":"` + secret + `","expires_in":3600}`,
		},
		{
			name: "transport error",
			err:  transportErr,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			calls := 0
			client := ytOAuthFakeClient(func(r *http.Request) (*http.Response, error) {
				calls++
				if tc.err != nil {
					return nil, tc.err
				}
				return ytOAuthResponse(tc.status, tc.body), nil
			})
			tok, err := ytRefresh(context.Background(), client, "client-id", secret, old)
			ytOAuthAssertSafeError(t, err, secret, old, access, "https://oauth2.googleapis.com/token")
			if tok != (ytTokens{}) {
				t.Errorf("tokens = %+v, want zero value", tok)
			}
			if calls != 1 {
				t.Errorf("transport calls = %d, want 1", calls)
			}
		})
	}
}

func TestYtChannel(t *testing.T) {
	const access = "access-token-xyz"
	client := ytOAuthFakeClient(func(r *http.Request) (*http.Response, error) {
		if r.Method != http.MethodGet {
			t.Errorf("method = %q, want GET", r.Method)
		}
		if r.URL.Scheme != "https" || r.URL.Host != "www.googleapis.com" || r.URL.Path != "/youtube/v3/channels" {
			t.Errorf("URL = %q, want channels.list endpoint", r.URL.String())
		}
		q := r.URL.Query()
		if len(q) != 2 || q.Get("mine") != "true" || q.Get("part") != "id,snippet" {
			t.Errorf("query = %v, want mine=true and part=id,snippet", q)
		}
		if got := r.Header.Get("Authorization"); got != "Bearer "+access {
			t.Errorf("Authorization = %q, want bearer access token", got)
		}
		if r.Body != nil {
			t.Error("GET request unexpectedly has a body")
		}
		return ytOAuthResponse(http.StatusOK, `{"items":[{"id":"UC123","snippet":{"title":"Channel One"}},{"id":"UC999","snippet":{"title":"Other"}}]}`), nil
	})
	id, title, err := ytChannel(context.Background(), client, access)
	if err != nil {
		t.Fatalf("ytChannel: %v", err)
	}
	if id != "UC123" || title != "Channel One" {
		t.Fatalf("channel = (%q, %q), want (UC123, Channel One)", id, title)
	}
}

func TestYtChannelErrors(t *testing.T) {
	const access = "access-token-xyz"
	transportErr := errors.New("GET https://www.googleapis.com/youtube/v3/channels?mine=true failed for " + access)
	cases := []struct {
		name   string
		status int
		body   string
		err    error
	}{
		{
			name:   "bad status",
			status: http.StatusForbidden,
			body:   `{"error":{"message":"` + access + ` https://www.googleapis.com/youtube/v3/channels"}}`,
		},
		{
			name:   "malformed json",
			status: http.StatusOK,
			body:   `{"items":[` + access,
		},
		{
			name:   "no items",
			status: http.StatusOK,
			body:   `{"items":[]}`,
		},
		{
			name:   "missing id",
			status: http.StatusOK,
			body:   `{"items":[{"snippet":{"title":"No ID"}}]}`,
		},
		{
			name: "transport error",
			err:  transportErr,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			calls := 0
			client := ytOAuthFakeClient(func(r *http.Request) (*http.Response, error) {
				calls++
				if tc.err != nil {
					return nil, tc.err
				}
				return ytOAuthResponse(tc.status, tc.body), nil
			})
			id, title, err := ytChannel(context.Background(), client, access)
			ytOAuthAssertSafeError(t, err, access, "https://www.googleapis.com/youtube/v3/channels")
			if id != "" || title != "" {
				t.Errorf("channel = (%q, %q), want empty values", id, title)
			}
			if calls != 1 {
				t.Errorf("transport calls = %d, want 1", calls)
			}
		})
	}
}

func TestYtRevoke(t *testing.T) {
	const refresh = "refresh-token-xyz"
	calls := 0
	client := ytOAuthFakeClient(func(r *http.Request) (*http.Response, error) {
		calls++
		ytOAuthAssertPostForm(t, r, "https://oauth2.googleapis.com/revoke", url.Values{"token": {refresh}})
		return ytOAuthResponse(http.StatusOK, ""), nil
	})
	if err := ytRevoke(context.Background(), client, refresh); err != nil {
		t.Fatalf("ytRevoke: %v", err)
	}
	if calls != 1 {
		t.Errorf("transport calls = %d, want 1", calls)
	}
}

func TestYtRevokeErrors(t *testing.T) {
	const refresh = "refresh-token-xyz"
	transportErr := errors.New("POST https://oauth2.googleapis.com/revoke failed for " + refresh)
	cases := []struct {
		name   string
		status int
		body   string
		err    error
	}{
		{
			name:   "bad status",
			status: http.StatusBadRequest,
			body:   `{"error":"invalid_token","token":"` + refresh + `","url":"https://oauth2.googleapis.com/revoke"}`,
		},
		{
			name: "transport error",
			err:  transportErr,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			calls := 0
			client := ytOAuthFakeClient(func(r *http.Request) (*http.Response, error) {
				calls++
				if tc.err != nil {
					return nil, tc.err
				}
				return ytOAuthResponse(tc.status, tc.body), nil
			})
			err := ytRevoke(context.Background(), client, refresh)
			ytOAuthAssertSafeError(t, err, refresh, "https://oauth2.googleapis.com/revoke")
			if calls != 1 {
				t.Errorf("transport calls = %d, want 1", calls)
			}
		})
	}
}

func TestYtNoRedirects(t *testing.T) {
	const secret = "redirect-leak-xyz"
	location := "https://evil.test/collect?token=" + secret
	cases := []struct {
		name string
		call func(context.Context, *http.Client) error
	}{
		{
			name: "exchange",
			call: func(ctx context.Context, c *http.Client) error {
				_, err := ytExchange(ctx, c, "client-id", "client-secret", "https://app.test/cb", "verifier", "code")
				return err
			},
		},
		{
			name: "refresh",
			call: func(ctx context.Context, c *http.Client) error {
				_, err := ytRefresh(ctx, c, "client-id", "client-secret", "refresh-"+secret)
				return err
			},
		},
		{
			name: "channel",
			call: func(ctx context.Context, c *http.Client) error {
				_, _, err := ytChannel(ctx, c, "access-"+secret)
				return err
			},
		},
		{
			name: "revoke",
			call: func(ctx context.Context, c *http.Client) error {
				return ytRevoke(ctx, c, "refresh-"+secret)
			},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			calls := 0
			client := ytOAuthFakeClient(func(r *http.Request) (*http.Response, error) {
				calls++
				resp := ytOAuthResponse(http.StatusFound, "redirecting to "+location)
				resp.Header.Set("Location", location)
				return resp, nil
			})
			client.CheckRedirect = func(*http.Request, []*http.Request) error {
				t.Error("original CheckRedirect must not be used")
				return nil
			}
			err := tc.call(context.Background(), client)
			ytOAuthAssertSafeError(t, err, secret, location)
			if calls != 1 {
				t.Errorf("transport calls = %d, want 1 (redirects must not be followed)", calls)
			}
		})
	}
}
