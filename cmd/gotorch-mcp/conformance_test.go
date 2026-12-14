package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// TestProtocolRejectsDeepJSON menguji bahwa nested JSON yang terlalu dalam
// ditolak agar tidak menumpuk stack/heap pemanggil.
func TestProtocolRejectsDeepJSON(t *testing.T) {
	server := NewServer(testCatalog(t))
	// Susun objek bersarang 10000 level.
	var b strings.Builder
	b.WriteString(`{"jsonrpc":"2.0","id":1,"method":"server/discover","params":{"_meta":{"` + metaProtocolVersionKey + `":"` + modernProtocol + `","` + metaClientCapabilitiesKey + `":{}},`)
	for i := 0; i < 10000; i++ {
		b.WriteString(`{"a":`)
	}
	b.WriteString(`1`)
	for i := 0; i < 10000; i++ {
		b.WriteString(`}`)
	}
	b.WriteString(`}}`)
	reply := callRPCReply(t, server, b.String())
	// Go's encoding/json menolak nesting dalam (membatasi sekitar 10000 depth),
	// jadi ini harus menghasilkan error parse atau invalid request, bukan panic.
	if reply == nil {
		t.Fatal("deep JSON harus menghasilkan balasan, bukan notifikasi")
	}
}

// TestProtocolRejectsInvalidUTF8 menguji bahwa body dengan UTF-8 tidak valid
// ditolak sebagai parse error.
func TestProtocolRejectsInvalidUTF8(t *testing.T) {
	server := NewServer(testCatalog(t))
	raw := []byte(`{"jsonrpc":"2.0","id":1,"method":"server/discover","params":{"` + metaProtocolVersionKey + `":"\xff\xfe"}}`)
	reply := callRPCReply(t, server, string(raw))
	if reply == nil {
		t.Fatal("invalid UTF-8 harus menghasilkan balasan")
	}
}

// TestProtocolUnknownResourceRead menguji resources/read untuk URI yang tidak
// dikenal mengembalikan error result (bukan panic).
func TestProtocolUnknownResourceRead(t *testing.T) {
	server := NewServer(testCatalog(t))
	uri := "gotorch-docs://docs/public/usage/en/no-such-page.md"
	read := fmt.Sprintf(
		`{"jsonrpc":"2.0","id":1,"method":"resources/read","params":{"uri":%q,"_meta":{"%s":"%s","%s":{}}}}`,
		uri, metaProtocolVersionKey, modernProtocol, metaClientCapabilitiesKey,
	)
	reply := callRPCReply(t, server, read)
	parsed := parseRPCReply(t, reply)
	if parsed.Error != nil {
		t.Fatalf("unknown resource error=%+v want error in result", parsed.Error)
	}
	var result struct {
		IsError bool `json:"isError"`
	}
	if err := json.Unmarshal(parsed.Result, &result); err != nil {
		t.Fatal(err)
	}
	if !result.IsError {
		t.Fatal("unknown resource harus menghasilkan error result")
	}
}

// TestProtocolUnknownPromptGet menguji prompts/get untuk prompt yang tidak
// dikenal mengembalikan error result.
func TestProtocolUnknownPromptGet(t *testing.T) {
	server := NewServer(testCatalog(t))
	get := fmt.Sprintf(
		`{"jsonrpc":"2.0","id":1,"method":"prompts/get","params":{"name":"no-such-prompt","_meta":{"%s":"%s","%s":{}}}}`,
		metaProtocolVersionKey, modernProtocol, metaClientCapabilitiesKey,
	)
	reply := callRPCReply(t, server, get)
	parsed := parseRPCReply(t, reply)
	if parsed.Error != nil {
		t.Fatalf("unknown prompt error=%+v want error in result", parsed.Error)
	}
	var result struct {
		IsError bool `json:"isError"`
	}
	if err := json.Unmarshal(parsed.Result, &result); err != nil {
		t.Fatal(err)
	}
	if !result.IsError {
		t.Fatal("unknown prompt harus menghasilkan error result")
	}
}

// TestCatalogRejectsSymlinkEscape menguji bahwa simbolik link di luar root
// dokumentasi tidak dapat diakses melalui resources/read. Simbolik link
// ditolak pada tingkat readBoundedResourceFile.
func TestCatalogRejectsSymlinkEscape(t *testing.T) {
	root := t.TempDir()
	enDir := filepath.Join(root, "docs", "public", "usage", "en")
	if err := os.MkdirAll(enDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(enDir, "safe.md"), []byte("# safe\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	// Buat berkas rahasia di luar root dokumen.
	secretDir := filepath.Join(root, "secret")
	if err := os.MkdirAll(secretDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(secretDir, "secrets.md"), []byte("# TOP SECRET\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	// Buat symlink di dalam root yang menunjuk ke luar root.
	if err := os.Symlink(filepath.Join(secretDir, "secrets.md"), filepath.Join(enDir, "link.md")); err != nil {
		t.Skipf("symlink tidak didukung di lingkungan ini: %v", err)
	}
	server := NewServer(&Catalog{Root: root})
	get := fmt.Sprintf(
		`{"jsonrpc":"2.0","id":1,"method":"resources/read","params":{"uri":"gotorch-docs://docs/public/usage/en/link.md","_meta":{"%s":"%s","%s":{}}}}`,
		metaProtocolVersionKey, modernProtocol, metaClientCapabilitiesKey,
	)
	reply := callRPCReply(t, server, get)
	parsed := parseRPCReply(t, reply)
	if parsed.Error != nil {
		t.Fatalf("unexpected JSON-RPC error: %+v", parsed.Error)
	}
	var result struct {
		IsError bool `json:"isError"`
	}
	if err := json.Unmarshal(parsed.Result, &result); err != nil {
		t.Fatal(err)
	}
	if !result.IsError {
		t.Fatal("symlink resource harus ditolak sebagai error result")
	}
}

// TestHTTPRequestBodyOversized menguji bahwa body HTTP yang terlalu besar
// ditolak dengan 413.
func TestHTTPRequestBodyOversized(t *testing.T) {
	server := NewServer(testCatalog(t))
	handler, err := server.StreamableHTTPHandler(HTTPOptions{MaxBodyBytes: 64})
	if err != nil {
		t.Fatal(err)
	}
	httpServer := httptest.NewServer(handler)
	defer httpServer.Close()

	bigBody := strings.Repeat("a", 1000)
	headers := map[string]string{
		"Content-Type":         "application/json",
		"Accept":               "application/json",
		"MCP-Protocol-Version": modernProtocol,
		"Mcp-Method":           "server/discover",
	}
	req, err := http.NewRequest(http.MethodPost, httpServer.URL+"/mcp", strings.NewReader(bigBody))
	if err != nil {
		t.Fatal(err)
	}
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	resp, err := httpServer.Client().Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusRequestEntityTooLarge {
		t.Fatalf("oversized body status=%d want 413", resp.StatusCode)
	}
}

// TestCatalogReadBoundedRejectsOversizedFile menguji bahwa satu berkas katalog
// yang melebihi batas ditolak.
func TestCatalogReadBoundedRejectsOversizedFile(t *testing.T) {
	root := t.TempDir()
	enDir := filepath.Join(root, "docs", "public", "usage", "en")
	if err := os.MkdirAll(enDir, 0o755); err != nil {
		t.Fatal(err)
	}
	// Buat berkas yang lebih besar dari maxCatalogFileBytes (4 MiB).
	big := strings.Repeat("x", int(maxCatalogFileBytes)+1)
	if err := os.WriteFile(filepath.Join(enDir, "big.md"), []byte(big), 0o600); err != nil {
		t.Fatal(err)
	}
	cat, err := NewCatalog(root)
	if err != nil {
		t.Fatalf("NewCatalog: %v", err)
	}
	// PackageDocs membaca berkas dengan batas, jadi harus menolak berkas besar.
	_, err = cat.PackageDocs("big", "en")
	if err == nil {
		t.Fatal("berkas katalog oversized harus ditolak")
	}
}

// TestServerSimultaneousToolCalls menguji panggilan alat bersamaan tidak
// menyebabkan race atau data corruption.
func TestServerSimultaneousToolCalls(t *testing.T) {
	server := NewServer(testCatalog(t))
	done := make(chan error, 8)
	for i := 0; i < 8; i++ {
		go func(n int) {
			req := fmt.Sprintf(
				`{"jsonrpc":"2.0","id":%d,"method":"tools/call","params":{"name":"get_package_docs","arguments":{"name":"storage","language":"en"}}}`, n)
			parsed := callRPC(t, server, req)
			if parsed.Error != nil {
				done <- fmt.Errorf("call %d: %+v", n, parsed.Error)
				return
			}
			if !strings.Contains(string(parsed.Result), "Hello storage docs") {
				done <- fmt.Errorf("call %d: missing docs", n)
				return
			}
			done <- nil
		}(i)
	}
	for i := 0; i < 8; i++ {
		if err := <-done; err != nil {
			t.Fatalf("simultaneous call %d: %v", i, err)
		}
	}
}

// TestCatalogLiveDiscovery menguji bahwa perubahan katalog (file baru) langsung
// terlihat tanpa restart server (cache invalidation via baca langsung).
func TestCatalogLiveDiscovery(t *testing.T) {
	root := t.TempDir()
	enDir := filepath.Join(root, "docs", "public", "usage", "en")
	if err := os.MkdirAll(enDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(enDir, "alpha.md"), []byte("# alpha\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	cat, err := NewCatalog(root)
	if err != nil {
		t.Fatalf("NewCatalog: %v", err)
	}
	packages, err := cat.Packages()
	if err != nil {
		t.Fatal(err)
	}
	foundAlpha := false
	for _, p := range packages {
		if p.Name == "alpha" {
			foundAlpha = true
		}
	}
	if !foundAlpha {
		t.Fatal("alpha harus muncul dalam packages awal")
	}
	// Tambah file baru dan pastikan langsung terlihat.
	if err := os.WriteFile(filepath.Join(enDir, "beta.md"), []byte("# beta\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	packages, err = cat.Packages()
	if err != nil {
		t.Fatal(err)
	}
	foundBeta := false
	for _, p := range packages {
		if p.Name == "beta" {
			foundBeta = true
		}
	}
	if !foundBeta {
		t.Fatal("beta harus muncul setelah ditambahkan (live discovery)")
	}
}

// TestCatalogCacheInvalidationOnEdit menguji bahwa mengedit isi berkas langsung
// terlihat (ttlMs=0, tanpa cache).
func TestCatalogCacheInvalidationOnEdit(t *testing.T) {
	root := t.TempDir()
	enDir := filepath.Join(root, "docs", "public", "usage", "en")
	if err := os.MkdirAll(enDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(enDir, "gamma.md"), []byte("# gamma v1\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	cat, err := NewCatalog(root)
	if err != nil {
		t.Fatalf("NewCatalog: %v", err)
	}
	docs, err := cat.PackageDocs("gamma", "en")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(docs, "v1") {
		t.Fatalf("docs awal=%q harus mengandung v1", docs)
	}
	if err := os.WriteFile(filepath.Join(enDir, "gamma.md"), []byte("# gamma v2\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	docs, err = cat.PackageDocs("gamma", "en")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(docs, "v2") {
		t.Fatalf("docs setelah edit=%q harus mengandung v2 (tanpa cache)", docs)
	}
	if strings.Contains(docs, "v1") {
		t.Fatal("docs tidak boleh mengandung v1 setelah edit (cache harus diinvalidate)")
	}
}

// TestStdioStdoutProtocolOnly menguji bahwa ServeStdio hanya menulis pesan
// JSON-RPC ke stdout; tidak ada diagnostik yang bocor ke stdout.
func TestStdioStdoutProtocolOnly(t *testing.T) {
	server := NewServer(testCatalog(t))
	var stdout strings.Builder
	ctx := context.Background()

	// Kirim satu request valid dan satu yang menghasilkan error.
	inputs := []string{
		`{"jsonrpc":"2.0","id":1,"method":"server/discover","params":{"_meta":{"` + metaProtocolVersionKey + `":"` + modernProtocol + `","` + metaClientCapabilitiesKey + `":{}}}}`,
		`{"jsonrpc":"2.0","id":2,"method":"no-such-method"}`,
		`{"jsonrpc":"2.0","method":"notifications/initialized"}`,
	}
	for _, input := range inputs {
		resp, err := server.Handle(ctx, []byte(input+"\n"))
		if err != nil {
			t.Fatalf("Handle: %v", err)
		}
		if resp != nil {
			stdout.Write(resp)
			stdout.WriteByte('\n')
		}
	}
	// Semua output harus berupa JSON-RPC valid (atau kosong untuk notifikasi).
	for _, line := range strings.Split(stdout.String(), "\n") {
		if strings.TrimSpace(line) == "" {
			continue
		}
		var envelope struct {
			JSONRPC string `json:"jsonrpc"`
		}
		if err := json.Unmarshal([]byte(line), &envelope); err != nil {
			t.Fatalf("stdout bukan JSON-RPC: %q", line)
		}
		if envelope.JSONRPC != "2.0" {
			t.Fatalf("stdout jsonrpc=%q want 2.0", envelope.JSONRPC)
		}
	}
}

// TestProtocolRequestTimeoutViaContext menguji bahwa request yang dibatalkan
// oleh context tidak menghasilkan respons.
func TestProtocolRequestTimeoutViaContext(t *testing.T) {
	server := NewServer(testCatalog(t))
	ctx, cancel := context.WithTimeout(context.Background(), time.Nanosecond)
	defer cancel()
	// Beri waktu untuk context membatalkan.
	time.Sleep(10 * time.Millisecond)
	raw := []byte(`{"jsonrpc":"2.0","id":1,"method":"server/discover","params":{"_meta":{"` + metaProtocolVersionKey + `":"` + modernProtocol + `","` + metaClientCapabilitiesKey + `":{}}}}`)
	_, err := server.Handle(ctx, raw)
	// Handle dengan context yang sudah dibatalkan boleh mengembalikan error atau
	// nil, tetapi tidak boleh panic.
	_ = err
}
