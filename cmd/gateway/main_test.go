package main

import (
	"bytes"
	"path/filepath"
	"strings"
	"testing"
)

func TestRunValidation(t *testing.T) {
	var stdout, stderr bytes.Buffer
	if code := run(nil, &stdout, &stderr); code != 2 || !strings.Contains(stderr.String(), "-path is required") {
		t.Fatalf("missing path: code=%d stderr=%q", code, stderr.String())
	}
	stdout.Reset()
	stderr.Reset()
	if code := run([]string{"-bogus"}, &stdout, &stderr); code != 2 {
		t.Fatalf("unknown flag: code=%d want 2 stderr=%q", code, stderr.String())
	}
	stdout.Reset()
	stderr.Reset()
	missing := filepath.Join(t.TempDir(), "does-not-exist.gguf")
	if code := run([]string{"-path", missing}, &stdout, &stderr); code != 1 {
		t.Fatalf("missing file: code=%d want 1 stderr=%q", code, stderr.String())
	}
	stdout.Reset()
	stderr.Reset()
	if code := run([]string{"-path", "x.gguf", "-max-new", "0"}, &stdout, &stderr); code != 2 {
		t.Fatalf("max-new 0: code=%d want 2 stderr=%q", code, stderr.String())
	}
	// Plaintext non-loopback tanpa TLS ditolak sebagai error konfigurasi.
	stdout.Reset()
	stderr.Reset()
	code := run([]string{"-addr", "0.0.0.0:18080", "-path", "x.gguf"}, &stdout, &stderr)
	if code != 2 || !strings.Contains(stderr.String(), "refusing plaintext") {
		t.Fatalf("guard plaintext: code=%d stderr=%q", code, stderr.String())
	}
	// TLS separuh dikonfigurasi ditolak.
	stdout.Reset()
	stderr.Reset()
	if code := run([]string{"-path", "x.gguf", "-tls-cert", "cert.pem"}, &stdout, &stderr); code != 2 {
		t.Fatalf("tls separuh: code=%d want 2 stderr=%q", code, stderr.String())
	}
}

func TestIsLoopbackAddr(t *testing.T) {
	cases := []struct {
		addr string
		want bool
	}{
		{"127.0.0.1:8080", true},
		{"127.0.0.2:8080", true},
		{"localhost:8080", true},
		{"[::1]:8080", true},
		{"0.0.0.0:8080", false},
		{":8080", false},
		{"192.168.1.5:8080", false},
		{"example.com:8080", false},
		{"tanpa-port", false},
	}
	for _, tc := range cases {
		if got := isLoopbackAddr(tc.addr); got != tc.want {
			t.Fatalf("isLoopbackAddr(%q)=%v want %v", tc.addr, got, tc.want)
		}
	}
}
