package main

import (
	"os"
	"path/filepath"
	"testing"
)

// TestSearchDocsRejectsTraversalLanguage mempin perbaikan bug-hunt:
// parameter language SearchDocs divalidasi whitelist yang sama dengan
// PackageDocs sehingga nilai traversal tidak dapat keluar dari pohon
// usage.
func TestSearchDocsRejectsTraversalLanguage(t *testing.T) {
	root := t.TempDir()
	enDir := filepath.Join(root, "docs", "public", "usage", "en")
	if err := os.MkdirAll(enDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(enDir, "a.md"), []byte("hello secretword\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	cat, err := NewCatalog(root)
	if err != nil {
		t.Fatalf("NewCatalog: %v", err)
	}
	if _, err := cat.SearchDocs("secretword", "../../..", 10); err == nil {
		t.Fatal("SearchDocs menerima language traversal")
	}
	hits, err := cat.SearchDocs("secretword", "en", 10)
	if err != nil {
		t.Fatalf("SearchDocs en: %v", err)
	}
	if len(hits) != 1 {
		t.Fatalf("hits = %v, want 1", hits)
	}
}
