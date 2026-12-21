package server

import (
	"encoding/json"
	"net"
	"net/http"
	"strings"
	"time"
)

type ytPair struct {
	Hash, Origin string
	Until        time.Time
}

// Use the host's LAN interface, never an arbitrary redirect supplied by the client.
func ytLANOrigin(r *http.Request) string {
	_, port, err := net.SplitHostPort(r.Host)
	if err != nil {
		return ""
	}
	interfaces, _ := net.Interfaces()
	fallback := ""
	for _, iface := range interfaces {
		if iface.Flags&net.FlagUp == 0 || iface.Flags&net.FlagLoopback != 0 || strings.HasPrefix(iface.Name, "br-") || strings.HasPrefix(iface.Name, "docker") || strings.HasPrefix(iface.Name, "veth") {
			continue
		}
		addrs, _ := iface.Addrs()
		for _, a := range addrs {
			ip, _, err := net.ParseCIDR(a.String())
			if err != nil || ip.To4() == nil || !ip.IsPrivate() {
				continue
			}
			origin := "http://" + net.JoinHostPort(ip.String(), port)
			if strings.HasPrefix(ip.String(), "192.168.") {
				return origin
			}
			if fallback == "" {
				fallback = origin
			}
		}
	}
	return fallback
}

func (y *youtubeState) claim(w http.ResponseWriter, r *http.Request, path, origin string, a ytAccount) {
	var in struct{ Code string }
	p := y.pairing
	if p == nil || a.Channel == "" || origin != p.Origin || time.Now().After(p.Until) || json.NewDecoder(http.MaxBytesReader(w, r.Body, 256)).Decode(&in) != nil || ytHash(in.Code) != p.Hash {
		http.Error(w, "연결 링크가 만료되었거나 유효하지 않습니다. 로컬 Talk에서 다시 연결하세요.", 403)
		return
	}
	y.pairing = nil
	key := ytRandom()
	a.LANHash = ytHash(key)
	a.LANOrigin = origin
	if ytWrite(path, a) != nil {
		http.Error(w, "브라우저 연결 저장 실패", 500)
		return
	}
	http.SetCookie(w, &http.Cookie{Name: "talk_yt_lan", Value: key, Path: ytBase, HttpOnly: true, SameSite: http.SameSiteStrictMode, MaxAge: 180 * 86400})
	writeJSON(w, 200, true)
}
