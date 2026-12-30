package server

import (
	"net"
	"net/http"
	"strings"
)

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

// Only share on the configured private origin, from a directly connected LAN peer.
// Neither Host alone nor forwarded client headers grant upload access.
func ytSharedLAN(r *http.Request, origin string, a ytAccount) bool {
	if a.Channel == "" || a.LANOrigin == "" || origin != a.LANOrigin {
		return false
	}
	host, _, err := net.SplitHostPort(r.RemoteAddr)
	if err != nil {
		return false
	}
	ip := net.ParseIP(host)
	return ip.IsPrivate() || ip.IsLoopback()
}
