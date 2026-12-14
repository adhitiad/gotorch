// Package main — runtime_auth.go menurunkan principal pemanggil terverifikasi
// untuk alat runtime MCP (TASK_46 T46.4) dari transport terautentikasi
// TASK_45. Token principal dibaca dari variabel lingkungan yang dinamai
// konfigurasi operator tepat sekali saat startup (snapshot; rotasi token
// membutuhkan restart terkontrol proses) dan dibandingkan secara
// constant-time. Header dari pemanggil tidak pernah dipercaya kecuali
// header tersebut secara eksplisit dinamai TrustedHeader pada konfigurasi
// operator untuk reverse proxy tepercaya.
package main

import (
	"crypto/subtle"
	"net/http"
	"os"
	"strings"
)

// stdioCallerEnv menamai variabel lingkungan yang secara eksplisit memilih
// principal untuk transport stdio lokal. Proses yang dapat menyetel env
// anak sudah mengendalikan proses itu; tanpa variabel ini stdio tidak
// memiliki principal dan alat runtime tetap denied (fail closed).
const stdioCallerEnv = "GOTORCH_MCP_STDIO_CALLER"

// resolvedRuntimePrincipal adalah principal dengan token yang sudah
// diresolusi dari environment saat startup. Token hanya hidup di memori
// proses dan tidak pernah ditulis ke log, status, atau respons.
type resolvedRuntimePrincipal struct {
	token  string
	caller RuntimeCaller
}

// SetRuntimePrincipals memasang snapshot principal teresolusi pada server.
func (s *Server) SetRuntimePrincipals(principals []resolvedRuntimePrincipal) {
	if s == nil {
		return
	}
	s.runtimePrincipals = principals
}

// resolveRuntimePrincipals membaca token setiap principal dari TokenEnv-nya.
// Principal yang variabelnya kosong/tidak diatur dilewati (tidak dapat
// terautentikasi lewat bearer); principal seperti itu masih dapat
// diidentifikasi lewat TrustedHeader atau caller ID stdio.
func resolveRuntimePrincipals(policy *RuntimePolicy) []resolvedRuntimePrincipal {
	if policy == nil || !policy.Enabled() {
		return nil
	}
	var resolved []resolvedRuntimePrincipal
	for _, principal := range policy.Config().CallerIdentity.Principals {
		if principal.TokenEnv == "" {
			continue
		}
		token := strings.TrimSpace(os.Getenv(principal.TokenEnv))
		if token == "" {
			continue
		}
		resolved = append(resolved, resolvedRuntimePrincipal{
			token: token,
			caller: RuntimeCaller{
				Principal:     principal.ID,
				Roles:         append([]string(nil), principal.Roles...),
				Authenticated: true,
			},
		})
	}
	return resolved
}

// callerByID mengembalikan principal terkonfigurasi berdasarkan ID persis.
// Lookup ini hanya untuk jalur terpercaya (TrustedHeader operator atau env
// stdio operator), tidak pernah untuk nilai dari pemanggil tak terautentikasi.
func (s *Server) callerByID(id string) (RuntimeCaller, bool) {
	if s == nil || s.runtimePolicy == nil || !s.runtimePolicy.Enabled() {
		return RuntimeCaller{}, false
	}
	for _, principal := range s.runtimePolicy.Config().CallerIdentity.Principals {
		if principal.ID == id {
			return RuntimeCaller{
				Principal:     principal.ID,
				Roles:         append([]string(nil), principal.Roles...),
				Authenticated: true,
			}, true
		}
	}
	return RuntimeCaller{}, false
}

// callerForBearerToken mencocokkan bearer token dengan snapshot principal
// secara constant-time atas seluruh entri.
func (s *Server) callerForBearerToken(token string) (RuntimeCaller, bool) {
	if s == nil || token == "" {
		return RuntimeCaller{}, false
	}
	var matched RuntimeCaller
	found := false
	for _, entry := range s.runtimePrincipals {
		if subtle.ConstantTimeCompare([]byte(token), []byte(entry.token)) == 1 {
			matched = entry.caller
			found = true
		}
	}
	if !found {
		return RuntimeCaller{}, false
	}
	matched.Roles = append([]string(nil), matched.Roles...)
	return matched, true
}

// callerFromTrustedHeader membaca identitas dari header yang dinamai
// konfigurasi operator. Tanpa TrustedHeader terkonfigurasi, header dari
// pemanggil tidak pernah dipercaya.
func (s *Server) callerFromTrustedHeader(request *http.Request) (RuntimeCaller, bool) {
	if s == nil || request == nil || s.runtimePolicy == nil || !s.runtimePolicy.Enabled() {
		return RuntimeCaller{}, false
	}
	headerName := strings.TrimSpace(s.runtimePolicy.Config().CallerIdentity.TrustedHeader)
	if headerName == "" {
		return RuntimeCaller{}, false
	}
	id := strings.TrimSpace(request.Header.Get(headerName))
	if id == "" {
		return RuntimeCaller{}, false
	}
	return s.callerByID(id)
}

// callerFromHTTPRequest menurunkan principal dari bearer token principal
// terlebih dahulu, lalu dari TrustedHeader terkonfigurasi.
func (s *Server) callerFromHTTPRequest(request *http.Request, bearerToken string) (RuntimeCaller, bool) {
	if caller, ok := s.callerForBearerToken(bearerToken); ok {
		return caller, true
	}
	return s.callerFromTrustedHeader(request)
}

// bearerTokenValue mengekstrak nilai Bearer dari header Authorization.
// Skema tidak case-sensitive seperti bearerAuthorized TASK_45.
func bearerTokenValue(header string) (string, bool) {
	scheme, value, ok := strings.Cut(header, " ")
	if !ok || !strings.EqualFold(scheme, "Bearer") {
		return "", false
	}
	value = strings.TrimSpace(value)
	if value == "" {
		return "", false
	}
	return value, true
}
