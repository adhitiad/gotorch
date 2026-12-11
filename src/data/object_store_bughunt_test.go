package data

import (
	"context"
	"os"
	"path/filepath"
	"testing"
)

// TestLocalObjectStoreRejectsSymlinkEscape mempin bug-hunt C2:
// symlink di dalam root yang menunjuk keluar root harus ditolak
// meskipun kunci lolos pemeriksaan leksikal.
func TestLocalObjectStoreRejectsSymlinkEscape(t *testing.T) {
	root := t.TempDir()
	outside := t.TempDir()
	if err := os.WriteFile(filepath.Join(outside, "secret.jsonl"), []byte("{}\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(root, "link")); err != nil {
		t.Skipf("symlink tidak dapat dibuat di lingkungan ini: %v", err)
	}
	store, err := NewLocalObjectStore(root)
	if err != nil {
		t.Fatal(err)
	}
	rc, err := store.Open(context.Background(), "link/secret.jsonl")
	if err == nil {
		_ = rc.Close()
		t.Fatal("Open melalui symlink keluar root harus ditolak")
	}
	// File biasa di dalam root tetap dapat dibuka.
	if err := os.WriteFile(filepath.Join(root, "ok.jsonl"), []byte("{}\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	rc, err = store.Open(context.Background(), "ok.jsonl")
	if err != nil {
		t.Fatalf("Open file biasa: %v", err)
	}
	_ = rc.Close()
}
