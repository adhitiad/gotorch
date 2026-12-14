package main

import (
	"encoding/base64"
	"testing"
)

func TestNormalizeHTTPAddr(t *testing.T) {
	cases := map[string]string{
		"":                "",
		"8080":            "127.0.0.1:8080",
		":8080":           ":8080",
		"127.0.0.1:8080":  "127.0.0.1:8080",
		"0.0.0.0:9000":    "0.0.0.0:9000",
		"localhost:7000":  "localhost:7000",
		"[::1]:7000":      "[::1]:7000",
		"not-an-address":  "not-an-address",
		" 127.0.0.1:9000": "127.0.0.1:9000",
	}
	for input, want := range cases {
		if got := normalizeHTTPAddr(input); got != want {
			t.Fatalf("normalizeHTTPAddr(%q)=%q want %q", input, got, want)
		}
	}
}

func TestIsLoopbackHost(t *testing.T) {
	loopback := []string{"localhost", "LOCALHOST", "127.0.0.1", "127.1.2.3", "::1"}
	for _, host := range loopback {
		if !isLoopbackHost(host) {
			t.Fatalf("%q must be loopback", host)
		}
	}
	remote := []string{"", "0.0.0.0", "::", "example.com", "10.0.0.1", "::ffff:10.0.0.1"}
	for _, host := range remote {
		if isLoopbackHost(host) {
			t.Fatalf("%q must not be loopback", host)
		}
	}
}

func TestIsLoopbackAddr(t *testing.T) {
	cases := map[string]bool{
		"127.0.0.1:8080": true,
		"localhost:8080": true,
		"[::1]:8080":     true,
		":8080":          false,
		"0.0.0.0:8080":   false,
		"10.0.0.1:8080":  false,
		"example.com:80": false,
		"8080":           false,
	}
	for addr, want := range cases {
		if got := isLoopbackAddr(addr); got != want {
			t.Fatalf("isLoopbackAddr(%q)=%v want %v", addr, got, want)
		}
	}
}

func TestValidateHTTPListen(t *testing.T) {
	cases := []struct {
		addr  string
		token string
		ok    bool
	}{
		{"127.0.0.1:8080", "", true},
		{"[::1]:8080", "", true},
		{"localhost:8080", "", true},
		{":8080", "", false},
		{"0.0.0.0:8080", "", false},
		{"192.168.1.10:8080", "", false},
		{"mcp.example.com:443", "", false},
		{":8080", "token", true},
		{"0.0.0.0:8080", "token", true},
	}
	for _, tc := range cases {
		err := validateHTTPListen(tc.addr, tc.token)
		if tc.ok && err != nil {
			t.Fatalf("validateHTTPListen(%q,%q)=%v want nil", tc.addr, tc.token, err)
		}
		if !tc.ok && err == nil {
			t.Fatalf("validateHTTPListen(%q,%q)=nil want error", tc.addr, tc.token)
		}
	}
}

func TestBearerAuthorized(t *testing.T) {
	cases := []struct {
		header string
		token  string
		want   bool
	}{
		{"", "", true},
		{"Bearer secret", "secret", true},
		{"bearer secret", "secret", true},
		{"Bearer wrong", "secret", false},
		{"secret", "secret", false},
		{"Basic secret", "secret", false},
		{"", "secret", false},
	}
	for _, tc := range cases {
		if got := bearerAuthorized(tc.header, tc.token); got != tc.want {
			t.Fatalf("bearerAuthorized(%q,%q)=%v want %v", tc.header, tc.token, got, tc.want)
		}
	}
}

func TestDecodeHeaderValue(t *testing.T) {
	encoded := base64.StdEncoding.EncodeToString([]byte("Hello, 世界"))
	if got, err := decodeHeaderValue(base64HeaderPrefix + encoded + base64HeaderSuffix); err != nil || got != "Hello, 世界" {
		t.Fatalf("decode base64=%q err=%v", got, err)
	}
	if got, err := decodeHeaderValue("plain"); err != nil || got != "plain" {
		t.Fatalf("decode plain=%q err=%v", got, err)
	}
	for _, invalid := range []string{base64HeaderPrefix + "%%%?=", base64HeaderPrefix + "?=", base64HeaderPrefix + "abc"} {
		if _, err := decodeHeaderValue(invalid); err == nil {
			t.Fatalf("decodeHeaderValue(%q) must fail", invalid)
		}
	}
}

func TestContentNegotiationHelpers(t *testing.T) {
	jsonTypes := []string{"application/json", "application/json; charset=utf-8", "Application/JSON"}
	for _, value := range jsonTypes {
		if !isJSONContentType(value) {
			t.Fatalf("%q must be JSON", value)
		}
	}
	for _, value := range []string{"", "text/plain", "application/json-patch+json"} {
		if isJSONContentType(value) {
			t.Fatalf("%q must not be JSON", value)
		}
	}

	accepted := []string{"", "application/json", "application/json;q=0.5", "*/*", "text/html, */*;q=0.1", "application/*"}
	for _, value := range accepted {
		if !acceptsJSON(value) {
			t.Fatalf("Accept %q must be accepted", value)
		}
	}
	rejected := []string{"text/event-stream", "application/json;q=0", "text/html"}
	for _, value := range rejected {
		if acceptsJSON(value) {
			t.Fatalf("Accept %q must be rejected", value)
		}
	}
}

func TestBuildAllowedOrigins(t *testing.T) {
	allowed, err := buildAllowedOrigins([]string{"https://app.example.com", "http://localhost:3000/"})
	if err != nil {
		t.Fatal(err)
	}
	for _, origin := range []string{"https://app.example.com:443", "http://localhost:3000"} {
		if _, ok := allowed[origin]; !ok {
			t.Fatalf("origin %q missing from %v", origin, allowed)
		}
	}
	for _, invalid := range []string{"", "app.example.com", "https://app.example.com/path", "ftp://app.example.com", "https://user@app.example.com"} {
		if _, err := buildAllowedOrigins([]string{invalid}); err == nil {
			t.Fatalf("origin %q must be rejected", invalid)
		}
	}
	if allowed, err := buildAllowedOrigins(nil); err != nil || allowed != nil {
		t.Fatalf("nil origins allowed=%v err=%v", allowed, err)
	}
}

func TestConcurrencyLimiter(t *testing.T) {
	transport := &httpTransport{slots: make(chan struct{}, 1)}
	if !transport.acquire() {
		t.Fatal("first acquire must succeed")
	}
	if transport.acquire() {
		t.Fatal("second acquire must be rejected while slot is held")
	}
	transport.release()
	if !transport.acquire() {
		t.Fatal("acquire after release must succeed")
	}
	transport.release()
}
