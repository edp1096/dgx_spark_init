package server

import (
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"
)

const (
	ytOAuthAuthEndpoint     = "https://accounts.google.com/o/oauth2/v2/auth"
	ytOAuthTokenEndpoint    = "https://oauth2.googleapis.com/token"
	ytOAuthChannelsEndpoint = "https://www.googleapis.com/youtube/v3/channels"
	ytOAuthRevokeEndpoint   = "https://oauth2.googleapis.com/revoke"
	ytOAuthScope            = "https://www.googleapis.com/auth/youtube.upload https://www.googleapis.com/auth/youtube.readonly"
)

var (
	ytOAuthErrExchange = errors.New("youtube oauth: code exchange failed")
	ytOAuthErrRefresh  = errors.New("youtube oauth: token refresh failed")
	ytOAuthErrChannel  = errors.New("youtube oauth: channel lookup failed")
	ytOAuthErrRevoke   = errors.New("youtube oauth: token revoke failed")
)

type ytTokens struct {
	Access  string
	Refresh string
	Expiry  time.Time
}

type ytOAuthTokenResponse struct {
	AccessToken  string `json:"access_token"`
	RefreshToken string `json:"refresh_token"`
	ExpiresIn    int64  `json:"expires_in"`
}

func ytAuthURL(clientID, redirect, state, verifier string) string {
	challenge := sha256.Sum256([]byte(verifier))
	q := url.Values{
		"client_id":             {clientID},
		"redirect_uri":          {redirect},
		"response_type":         {"code"},
		"scope":                 {ytOAuthScope},
		"state":                 {state},
		"access_type":           {"offline"},
		"prompt":                {"consent"},
		"code_challenge":        {base64.RawURLEncoding.EncodeToString(challenge[:])},
		"code_challenge_method": {"S256"},
	}
	return ytOAuthAuthEndpoint + "?" + q.Encode()
}

func ytExchange(ctx context.Context, c *http.Client, clientID, secret, redirect, verifier, code string) (ytTokens, error) {
	form := url.Values{
		"grant_type":    {"authorization_code"},
		"code":          {code},
		"redirect_uri":  {redirect},
		"client_id":     {clientID},
		"client_secret": {secret},
		"code_verifier": {verifier},
	}
	data, ok := ytOAuthDo(ctx, c, http.MethodPost, ytOAuthTokenEndpoint, nil, form, "")
	if !ok {
		return ytTokens{}, ytOAuthErrExchange
	}
	tr, ok := ytOAuthDecodeTokens(data)
	if !ok {
		return ytTokens{}, ytOAuthErrExchange
	}
	return ytTokens{
		Access:  tr.AccessToken,
		Refresh: tr.RefreshToken,
		Expiry:  ytOAuthExpiry(tr.ExpiresIn),
	}, nil
}

func ytRefresh(ctx context.Context, c *http.Client, clientID, secret, refresh string) (ytTokens, error) {
	form := url.Values{
		"grant_type":    {"refresh_token"},
		"refresh_token": {refresh},
		"client_id":     {clientID},
		"client_secret": {secret},
	}
	data, ok := ytOAuthDo(ctx, c, http.MethodPost, ytOAuthTokenEndpoint, nil, form, "")
	if !ok {
		return ytTokens{}, ytOAuthErrRefresh
	}
	tr, ok := ytOAuthDecodeTokens(data)
	if !ok {
		return ytTokens{}, ytOAuthErrRefresh
	}
	nextRefresh := tr.RefreshToken
	if nextRefresh == "" {
		nextRefresh = refresh
	}
	return ytTokens{
		Access:  tr.AccessToken,
		Refresh: nextRefresh,
		Expiry:  ytOAuthExpiry(tr.ExpiresIn),
	}, nil
}

func ytChannel(ctx context.Context, c *http.Client, access string) (id, title string, err error) {
	q := url.Values{
		"part": {"id,snippet"},
		"mine": {"true"},
	}
	data, ok := ytOAuthDo(ctx, c, http.MethodGet, ytOAuthChannelsEndpoint, q, nil, access)
	if !ok {
		return "", "", ytOAuthErrChannel
	}
	var response struct {
		Items []struct {
			ID      string `json:"id"`
			Snippet struct {
				Title string `json:"title"`
			} `json:"snippet"`
		} `json:"items"`
	}
	if err := json.Unmarshal(data, &response); err != nil || len(response.Items) == 0 || response.Items[0].ID == "" {
		return "", "", ytOAuthErrChannel
	}
	return response.Items[0].ID, response.Items[0].Snippet.Title, nil
}

func ytRevoke(ctx context.Context, c *http.Client, refresh string) error {
	form := url.Values{"token": {refresh}}
	if _, ok := ytOAuthDo(ctx, c, http.MethodPost, ytOAuthRevokeEndpoint, nil, form, ""); !ok {
		return ytOAuthErrRevoke
	}
	return nil
}

func ytOAuthNoRedirectClient(c *http.Client) *http.Client {
	clone := *c
	clone.CheckRedirect = func(*http.Request, []*http.Request) error {
		return http.ErrUseLastResponse
	}
	return &clone
}

func ytOAuthDo(ctx context.Context, c *http.Client, method, endpoint string, query, form url.Values, access string) ([]byte, bool) {
	if c == nil {
		return nil, false
	}
	var body io.Reader
	if form != nil {
		body = strings.NewReader(form.Encode())
	}
	req, err := http.NewRequestWithContext(ctx, method, endpoint, body)
	if err != nil {
		return nil, false
	}
	if form != nil {
		req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	}
	if access != "" {
		req.Header.Set("Authorization", "Bearer "+access)
	}
	if query != nil {
		req.URL.RawQuery = query.Encode()
	}

	resp, err := ytOAuthNoRedirectClient(c).Do(req)
	if err != nil {
		return nil, false
	}
	defer resp.Body.Close()
	if resp.StatusCode < http.StatusOK || resp.StatusCode >= http.StatusMultipleChoices {
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 64<<10))
		return nil, false
	}
	data, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return nil, false
	}
	return data, true
}

func ytOAuthDecodeTokens(data []byte) (ytOAuthTokenResponse, bool) {
	var tr ytOAuthTokenResponse
	if err := json.Unmarshal(data, &tr); err != nil || tr.AccessToken == "" {
		return ytOAuthTokenResponse{}, false
	}
	return tr, true
}

func ytOAuthExpiry(seconds int64) time.Time {
	if seconds <= 0 {
		return time.Time{}
	}
	return time.Now().UTC().Add(time.Duration(seconds) * time.Second)
}
