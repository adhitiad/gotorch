package main

import (
	"context"
	"encoding/json"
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
		Code    int    `json:"code"`
		Message string `json:"message"`
	} `json:"error"`
}

func callRPC(t *testing.T, server *Server, request string) rpcTestResponse {
	t.Helper()
	resp, err := server.Handle(context.Background(), []byte(request))
	if err != nil {
		t.Fatalf("Handle: %v", err)
	}
	if resp == nil {
		t.Fatal("expected response, got nil")
	}
	var parsed rpcTestResponse
	if err := json.Unmarshal(resp, &parsed); err != nil {
		t.Fatalf("unmarshal response: %v (%s)", err, resp)
	}
	return parsed
}

func TestServerProtocol(t *testing.T) {
	server := NewServer(testCatalog(t))

	initResp := callRPC(t, server, `{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-01-01"}}`)
	var initResult struct {
		ProtocolVersion string `json:"protocolVersion"`
		ServerInfo      struct {
			Name string `json:"name"`
		} `json:"serverInfo"`
	}
	if err := json.Unmarshal(initResp.Result, &initResult); err != nil {
		t.Fatal(err)
	}
	if initResult.ProtocolVersion != "2025-01-01" || initResult.ServerInfo.Name != serverName {
		t.Fatalf("init=%+v", initResult)
	}

	listResp := callRPC(t, server, `{"jsonrpc":"2.0","id":2,"method":"tools/list"}`)
	var listResult struct {
		Tools []struct {
			Name string `json:"name"`
		} `json:"tools"`
	}
	if err := json.Unmarshal(listResp.Result, &listResult); err != nil {
		t.Fatal(err)
	}
	if len(listResult.Tools) != 5 {
		t.Fatalf("tools=%d want 5", len(listResult.Tools))
	}

	callResp := callRPC(t, server, `{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"get_package_docs","arguments":{"name":"storage","language":"en"}}}`)
	if !strings.Contains(string(callResp.Result), "Hello storage docs") {
		t.Fatalf("call result=%s", callResp.Result)
	}

	unknownTool := callRPC(t, server, `{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"nope","arguments":{}}}`)
	if !strings.Contains(string(unknownTool.Result), `"isError":true`) {
		t.Fatalf("unknown tool result=%s want isError", unknownTool.Result)
	}

	notif, err := server.Handle(context.Background(), []byte(`{"jsonrpc":"2.0","method":"notifications/initialized"}`))
	if err != nil || notif != nil {
		t.Fatalf("notification resp=%s err=%v want nil/nil", notif, err)
	}

	badMethod := callRPC(t, server, `{"jsonrpc":"2.0","id":5,"method":"resources/list"}`)
	if badMethod.Error == nil || badMethod.Error.Code != -32601 {
		t.Fatalf("bad method resp=%+v want -32601", badMethod)
	}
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
