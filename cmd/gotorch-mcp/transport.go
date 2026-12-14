package main

import (
	"crypto/subtle"
	"encoding/base64"
	"fmt"
	"mime"
	"net"
	"net/http"
	"net/url"
	"strconv"
	"strings"
)

const (
	base64HeaderPrefix = "=?base64?"
	base64HeaderSuffix = "?="
	maxOriginBytes     = 2048
)

// buildAllowedOrigins memvalidasi origin browser yang diizinkan secara
// eksplisit lewat -allow-origin. Origin loopback selalu diterima dan tidak
// perlu didaftarkan.
func buildAllowedOrigins(origins []string) (map[string]struct{}, error) {
	if len(origins) == 0 {
		return nil, nil
	}
	allowed := make(map[string]struct{}, len(origins))
	for _, raw := range origins {
		raw = strings.TrimSpace(raw)
		if raw == "" {
			return nil, fmt.Errorf("allow-origin: empty origin")
		}
		parsed, err := url.Parse(raw)
		if err != nil {
			return nil, fmt.Errorf("allow-origin %q: %w", raw, err)
		}
		if (parsed.Scheme != "http" && parsed.Scheme != "https") || parsed.Host == "" || parsed.User != nil {
			return nil, fmt.Errorf("allow-origin %q: want scheme://host[:port]", raw)
		}
		if (parsed.Path != "" && parsed.Path != "/") || parsed.RawQuery != "" || parsed.Fragment != "" {
			return nil, fmt.Errorf("allow-origin %q: must not contain a path, query or fragment", raw)
		}
		allowed[normalizeOrigin(parsed)] = struct{}{}
	}
	return allowed, nil
}

// originAllowed menerapkan pertahanan DNS rebinding. Browser selalu mengirim
// Origin untuk POST lintas-origin; klien non-browser biasanya tidak, dan
// ketiadaan Origin diterima. Same-origin tidak otomatis dipercaya karena
// penyerang dapat membuat Origin-nya sendiri lewat DNS rebinding, jadi origin
// non-loopback harus terdaftar eksplisit.
func originAllowed(r *http.Request, allowed map[string]struct{}) bool {
	origin := r.Header.Get("Origin")
	if origin == "" {
		return true
	}
	if len(origin) > maxOriginBytes || origin == "null" {
		return false
	}
	parsed, err := url.Parse(origin)
	if err != nil || parsed.User != nil {
		return false
	}
	if parsed.Scheme != "http" && parsed.Scheme != "https" {
		return false
	}
	if parsed.Host == "" || (parsed.Path != "" && parsed.Path != "/") || parsed.RawQuery != "" || parsed.Fragment != "" {
		return false
	}
	if isLoopbackHost(parsed.Hostname()) {
		return true
	}
	_, ok := allowed[normalizeOrigin(parsed)]
	return ok
}

func normalizeOrigin(u *url.URL) string {
	scheme := strings.ToLower(u.Scheme)
	host := strings.ToLower(u.Hostname())
	port := u.Port()
	if port == "" {
		if scheme == "https" {
			port = "443"
		} else {
			port = "80"
		}
	}
	return scheme + "://" + net.JoinHostPort(host, port)
}

// bearerAuthorized membandingkan token secara constant-time agar waktu respons
// tidak membocorkan prefiks token.
func bearerAuthorized(header, token string) bool {
	if token == "" {
		return true
	}
	scheme, value, ok := strings.Cut(header, " ")
	if !ok || !strings.EqualFold(scheme, "Bearer") {
		return false
	}
	return subtle.ConstantTimeCompare([]byte(value), []byte(token)) == 1
}

// decodeHeaderValue mendekode sentinel Base64 yang dipakai Mcp-Name dan
// Mcp-Param-* untuk nilai yang tidak aman sebagai header ASCII.
func decodeHeaderValue(value string) (string, error) {
	if !strings.HasPrefix(value, base64HeaderPrefix) {
		return value, nil
	}
	if !strings.HasSuffix(value, base64HeaderSuffix) || len(value) <= len(base64HeaderPrefix)+len(base64HeaderSuffix) {
		return "", fmt.Errorf("malformed base64 sentinel")
	}
	encoded := value[len(base64HeaderPrefix) : len(value)-len(base64HeaderSuffix)]
	decoded, err := base64.StdEncoding.DecodeString(encoded)
	if err != nil {
		return "", fmt.Errorf("invalid base64 value")
	}
	return string(decoded), nil
}

// isJSONContentType menerima application/json dengan parameter opsional.
func isJSONContentType(value string) bool {
	if value == "" {
		return false
	}
	mediaType, _, err := mime.ParseMediaType(value)
	return err == nil && mediaType == "application/json"
}

// acceptsJSON menerima ketiadaan Accept (klien legacy) dan setiap Accept yang
// masih mengizinkan application/json. Server selalu membalas JSON, bukan SSE.
func acceptsJSON(value string) bool {
	if strings.TrimSpace(value) == "" {
		return true
	}
	for _, part := range strings.Split(value, ",") {
		mediaType, params, err := mime.ParseMediaType(strings.TrimSpace(part))
		if err != nil {
			continue
		}
		if q, ok := params["q"]; ok {
			weight, err := strconv.ParseFloat(q, 64)
			if err != nil || weight <= 0 {
				continue
			}
		}
		switch mediaType {
		case "application/json", "application/*", "*/*":
			return true
		}
	}
	return false
}

// normalizeHTTPAddr membuat bentuk port-only ("8080") mengikat loopback,
// bukan seluruh antarmuka. Alamat dengan host eksplisit tidak diubah.
func normalizeHTTPAddr(addr string) string {
	addr = strings.TrimSpace(addr)
	if addr == "" {
		return addr
	}
	if _, _, err := net.SplitHostPort(addr); err == nil {
		return addr
	}
	if _, err := strconv.Atoi(addr); err == nil {
		return net.JoinHostPort("127.0.0.1", addr)
	}
	return addr
}

// isLoopbackAddr melaporkan apakah alamat dengar HTTP menunjuk ke loopback
// saja. Host kosong (":8080") berarti semua antarmuka dan karenanya bukan
// loopback.
func isLoopbackAddr(addr string) bool {
	host, _, err := net.SplitHostPort(addr)
	if err != nil {
		host = addr
	}
	if host == "" {
		return false
	}
	return isLoopbackHost(host)
}

// validateHTTPListen menolak HTTP tanpa autentikasi pada alamat non-loopback.
// Token statis adalah satu-satunya kontrol akses yang dimiliki server ini,
// jadi membiarkannya kosong di antarmuka publik bukan konfigurasi yang sah.
func validateHTTPListen(addr, token string) error {
	if token == "" && !isLoopbackAddr(addr) {
		return fmt.Errorf("refusing unauthenticated HTTP on non-loopback address %s; set GOTORCH_MCP_TOKEN or -token, or bind loopback", addr)
	}
	return nil
}

func isLoopbackHost(host string) bool {
	if strings.EqualFold(host, "localhost") {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

func (t *httpTransport) acquire() bool {
	select {
	case t.slots <- struct{}{}:
		return true
	default:
		return false
	}
}

func (t *httpTransport) release() { <-t.slots }
