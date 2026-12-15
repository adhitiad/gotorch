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
)

func writeFixtureFile(t *testing.T, root, rel, content string) {
	t.Helper()
	path := filepath.Join(root, rel)
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
}

func testCatalog(t *testing.T) *Catalog {
	t.Helper()
	root := t.TempDir()
	writeFixtureFile(t, root, "docs/public/usage/en/storage.md", "# `storage` package\n\n> Status: `Implemented` · Import: x\n\nHello storage docs\n")
	writeFixtureFile(t, root, "docs/public/usage/id/storage.md", "# Paket `storage`\n\nHalo storage\n")
	writeFixtureFile(t, root, "docs/public/usage/en/workflow.md", "# `workflow` package\n\n> Status: `Implemented` · Import: y\n\nWorkflow docs\n")
	writeFixtureFile(t, root, "src/storage/doc.go", "package storage\n")
	writeFixtureFile(t, root, ".agents/skills/demo-skill/SKILL.md", "---\nname: demo-skill\ndescription: Demo skill untuk test\n---\n\n# Demo\n")
	catalog, err := NewCatalog(root)
	if err != nil {
		t.Fatalf("NewCatalog: %v", err)
	}
	return catalog
}

func TestCatalogPackagesAndDocs(t *testing.T) {
	catalog := testCatalog(t)
	packages, err := catalog.Packages()
	if err != nil {
		t.Fatal(err)
	}
	var storage *PackageInfo
	for i := range packages {
		if packages[i].Name == "storage" {
			storage = &packages[i]
		}
	}
	if storage == nil {
		t.Fatal("storage tidak ada di daftar packages")
	}
	if storage.ImportPath != "github.com/adhitiad/gotorch/src/storage" || !storage.SourceExists {
		t.Fatalf("storage info=%+v", storage)
	}
	if len(storage.Languages) != 2 || storage.Status != "Implemented" {
		t.Fatalf("storage languages/status=%v/%q want [en id]/Implemented", storage.Languages, storage.Status)
	}
	docs, err := catalog.PackageDocs("storage", "id")
	if err != nil || !strings.Contains(docs, "Halo storage") {
		t.Fatalf("PackageDocs id=%q err=%v", docs, err)
	}
	if _, err := catalog.PackageDocs("storage", "jp"); err == nil {
		t.Fatal("bahasa yang tidak ada harus error")
	}
	if _, err := catalog.PackageDocs("../secret", "en"); err == nil {
		t.Fatal("nama path traversal harus ditolak")
	}
}

func TestCatalogSearchAndSkills(t *testing.T) {
	catalog := testCatalog(t)
	hits, err := catalog.SearchDocs("hello", "en", 10)
	if err != nil {
		t.Fatal(err)
	}
	if len(hits) != 1 || hits[0].Package != "storage" {
		t.Fatalf("hits=%+v want 1 storage", hits)
	}
	skills, err := catalog.Skills()
	if err != nil {
		t.Fatal(err)
	}
	if len(skills) != 1 || skills[0].Name != "demo-skill" || !strings.Contains(skills[0].Description, "Demo skill") {
		t.Fatalf("skills=%+v", skills)
	}
	content, err := catalog.SkillDocs("demo-skill")
	if err != nil || !strings.Contains(content, "# Demo") {
		t.Fatalf("SkillDocs=%q err=%v", content, err)
	}
}

type rpcTestResponse struct {
	Result json.RawMessage `json:"result"`
	Error  *struct {
		Code    int             `json:"code"`
		Message string          `json:"message"`
		Data    json.RawMessage `json:"data"`
	} `json:"error"`
}

func callRPC(t *testing.T, server *Server, request string) rpcTestResponse {
	t.Helper()
	reply := callRPCReply(t, server, request)
	if reply == nil {
		t.Fatal("expected response, got nil")
	}
	return parseRPCReply(t, reply)
}

func callRPCReply(t *testing.T, server *Server, request string) *rpcReply {
	t.Helper()
	reply, err := server.handleMessage(context.Background(), []byte(request))
	if err != nil {
		t.Fatalf("handleMessage: %v", err)
	}
	return reply
}

func parseRPCReply(t *testing.T, reply *rpcReply) rpcTestResponse {
	t.Helper()
	if reply == nil {
		t.Fatal("expected reply, got notification")
	}
	var parsed rpcTestResponse
	if err := json.Unmarshal(reply.body, &parsed); err != nil {
		t.Fatalf("unmarshal response: %v (%s)", err, reply.body)
	}
	return parsed
}

func TestHTTPHandlerAuthAndHealth(t *testing.T) {
	server := NewServer(testCatalog(t))
	httpServer := httptest.NewServer(server.HTTPHandler("secret-token"))
	defer httpServer.Close()

	resp, err := http.Get(httpServer.URL + "/healthz")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("healthz status=%d want 200", resp.StatusCode)
	}

	body := `{"jsonrpc":"2.0","id":1,"method":"ping"}`
	req, _ := http.NewRequest(http.MethodPost, httpServer.URL+"/mcp", strings.NewReader(body))
	if resp2, err := http.DefaultClient.Do(req); err != nil || resp2.StatusCode != http.StatusUnauthorized {
		code := 0
		if resp2 != nil {
			code = resp2.StatusCode
			resp2.Body.Close()
		}
		t.Fatalf("unauthenticated status=%d err=%v want 401", code, err)
	}

	req, _ = http.NewRequest(http.MethodPost, httpServer.URL+"/mcp", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer secret-token")
	req.Header.Set("Content-Type", "application/json")
	resp3, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp3.Body.Close()
	if resp3.StatusCode != http.StatusOK {
		t.Fatalf("authenticated ping status=%d want 200", resp3.StatusCode)
	}
}

// TestCatalogFollowsFrameworkUpdates membuktikan isi MCP mengikuti update
// framework tanpa restart: package/skill baru muncul, konten berubah
// terlihat, dan halaman yang dihapus berubah statusnya menjadi
// undocumented (tetap terdaftar dari struktur src/).
func TestCatalogFollowsFrameworkUpdates(t *testing.T) {
	catalog := testCatalog(t)
	find := func() map[string]PackageInfo {
		t.Helper()
		packages, err := catalog.Packages()
		if err != nil {
			t.Fatal(err)
		}
		byName := make(map[string]PackageInfo, len(packages))
		for _, pkg := range packages {
			byName[pkg.Name] = pkg
		}
		return byName
	}
	if _, ok := find()["newpkg"]; ok {
		t.Fatal("newpkg sudah ada sebelum dibuat")
	}

	// Update framework: package baru dengan dokumen + source + skill.
	writeFixtureFile(t, catalog.Root, "src/newpkg/doc.go", "package newpkg\n")
	writeFixtureFile(t, catalog.Root, "docs/public/usage/en/newpkg.md", "# `newpkg` package\n\n> Status: `Implemented` · Import: x\n\nBrand new package docs\n")
	writeFixtureFile(t, catalog.Root, ".agents/skills/new-skill/SKILL.md", "---\nname: new-skill\ndescription: Skill baru\n---\n\n# New\n")

	byName := find()
	pkg, ok := byName["newpkg"]
	if !ok {
		t.Fatal("newpkg tidak muncul setelah ditambahkan ke framework")
	}
	if len(pkg.Languages) != 1 || pkg.Languages[0] != "en" || !pkg.SourceExists {
		t.Fatalf("newpkg=%+v want languages [en] dan source ada", pkg)
	}
	skills, err := catalog.Skills()
	if err != nil {
		t.Fatal(err)
	}
	foundSkill := false
	for _, skill := range skills {
		if skill.Name == "new-skill" {
			foundSkill = true
		}
	}
	if !foundSkill {
		t.Fatalf("skills=%+v want new-skill terdaftar", skills)
	}

	// Perubahan konten langsung terlihat tanpa membuat katalog baru.
	writeFixtureFile(t, catalog.Root, "docs/public/usage/en/storage.md", "# `storage` package\n\nUpdated storage content v2\n")
	docs, err := catalog.PackageDocs("storage", "en")
	if err != nil || !strings.Contains(docs, "Updated storage content v2") {
		t.Fatalf("docs=%q err=%v want konten terupdate", docs, err)
	}

	// Halaman dihapus: package tetap terdaftar (dari src/) sebagai
	// undocumented dengan languages kosong, dan docs tidak dapat dibaca.
	if err := os.Remove(filepath.Join(catalog.Root, "docs", "public", "usage", "en", "newpkg.md")); err != nil {
		t.Fatal(err)
	}
	byName = find()
	pkg, ok = byName["newpkg"]
	if !ok {
		t.Fatal("newpkg hilang dari daftar setelah halamannya dihapus (seharusnya tetap ada dari src/)")
	}
	if len(pkg.Languages) != 0 {
		t.Fatalf("languages=%v want kosong setelah halaman dihapus", pkg.Languages)
	}
	if _, err := catalog.PackageDocs("newpkg", "en"); err == nil {
		t.Fatal("PackageDocs untuk halaman yang dihapus harus error")
	}
}

// TestServerHandleToleratesBOM adalah regression test untuk bug yang
// ditemukan smoke test stdio: klien yang mengirim BOM UTF-8 di awal pesan
// (mis. pipeline PowerShell) sebelumnya gagal parse.
func TestServerHandleToleratesBOM(t *testing.T) {
	server := NewServer(testCatalog(t))
	raw := append([]byte{0xEF, 0xBB, 0xBF}, []byte(`{"jsonrpc":"2.0","id":7,"method":"ping"}`)...)
	resp, err := server.Handle(context.Background(), raw)
	if err != nil {
		t.Fatalf("Handle BOM: %v", err)
	}
	if resp == nil || !strings.Contains(string(resp), `"id":7`) {
		t.Fatalf("BOM ping resp=%s want respons dengan id 7", resp)
	}
	for _, tc := range []string{
		`{"jsonrpc":"2.0","id":8,"method":"tools/list"}`,
		`{"jsonrpc":"2.0","id":9,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}`,
	} {
		raw := append([]byte{0xEF, 0xBB, 0xBF}, []byte(tc)...)
		resp, err := server.Handle(context.Background(), raw)
		if err != nil || resp == nil || strings.Contains(string(resp), `"code":-32700`) {
			t.Fatalf("BOM request %s: resp=%s err=%v", tc, resp, err)
		}
	}
}

func toolErrorContent(t *testing.T, parsed rpcTestResponse) string {
	t.Helper()
	var result struct {
		IsError bool `json:"isError"`
		Content []struct {
			Text string `json:"text"`
		} `json:"content"`
	}
	if err := json.Unmarshal(parsed.Result, &result); err != nil {
		t.Fatalf("unmarshal tool result: %v result=%s", err, parsed.Result)
	}
	if !result.IsError || len(result.Content) == 0 {
		t.Fatalf("expected tool error result, got %s", parsed.Result)
	}
	return result.Content[0].Text
}

func TestServerToolsRejectUnknownArgumentField(t *testing.T) {
	server := NewServer(testCatalog(t))
	// get_package_docs deklarasikan hanya name dan language; field sembarang
	// harus ditolak.
	req := `{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"get_package_docs","arguments":{"name":"storage","bogus":1}}}`
	parsed := callRPC(t, server, req)
	text := toolErrorContent(t, parsed)
	if !strings.Contains(text, "bogus") {
		t.Fatalf("error message=%q should name the unknown field", text)
	}
}

func TestServerToolsRejectMissingRequiredArgument(t *testing.T) {
	server := NewServer(testCatalog(t))
	req := `{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"get_package_docs","arguments":{}}}`
	parsed := callRPC(t, server, req)
	text := toolErrorContent(t, parsed)
	if !strings.Contains(text, "name is required") {
		t.Fatalf("error message=%q should name the missing field", text)
	}
}

func TestServerToolsRejectBadLanguageEnum(t *testing.T) {
	server := NewServer(testCatalog(t))
	req := `{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"get_package_docs","arguments":{"name":"storage","language":"xx"}}}`
	parsed := callRPC(t, server, req)
	text := toolErrorContent(t, parsed)
	if !strings.Contains(text, "unsupported") {
		t.Fatalf("error message=%q should mention unsupported language", text)
	}
}

func TestServerToolsRejectOversizedArguments(t *testing.T) {
	server := NewServer(testCatalog(t))
	big := strings.Repeat("a", 100000)
	req := fmt.Sprintf(`{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"get_package_docs","arguments":{"name":"%s"}}}`, big)
	parsed := callRPC(t, server, req)
	toolErrorContent(t, parsed) // must be an error result
}

func TestServerToolsUnknownTool(t *testing.T) {
	server := NewServer(testCatalog(t))
	req := `{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"no-such-tool","arguments":{}}}`
	parsed := callRPC(t, server, req)
	toolErrorContent(t, parsed) // unknown tool is a tool-level error
}

func TestServerToolsAcceptsValidArguments(t *testing.T) {
	server := NewServer(testCatalog(t))
	req := `{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"get_package_docs","arguments":{"name":"storage","language":"en"}}}`
	parsed := callRPC(t, server, req)
	if parsed.Error != nil {
		t.Fatalf("valid args error=%+v want nil", parsed.Error)
	}
	if !strings.Contains(string(parsed.Result), "Hello storage docs") {
		t.Fatalf("valid args result=%q missing docs", string(parsed.Result))
	}
}
