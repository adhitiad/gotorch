package data

import (
	"os"
	"path/filepath"
	"testing"
)

// Regresi C9: FromDirectory tidak boleh mengikuti symlink aset
// tokenizer yang keluar dari direktori sumber (direktori berasal dari
// artefak tak tepercaya).
func TestFromDirectoryRejectsEscapingSymlink(t *testing.T) {
	outsideDir := t.TempDir()
	secret := filepath.Join(outsideDir, "secret.json")
	if err := os.WriteFile(secret, []byte(`{"secret-token": 7}`), 0o600); err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	if err := os.Symlink(secret, filepath.Join(dir, VocabJSON)); err != nil {
		t.Skipf("symlink tidak dapat dibuat di platform ini: %v", err)
	}
	cfg, err := FromDirectory(dir)
	if err == nil {
		t.Fatalf("FromDirectory with escaping symlink succeeded (vocab=%v), want rejection", cfg.Vocab)
	}
	// Symlink yang tetap di dalam direktori sumber tetap dapat dimuat.
	realVocab := filepath.Join(dir, "real-vocab.json")
	if err := os.WriteFile(realVocab, []byte(`{"hello": 0}`), 0o600); err != nil {
		t.Fatal(err)
	}
	dir2 := t.TempDir()
	if err := os.Symlink(realVocab, filepath.Join(dir2, VocabJSON)); err != nil {
		t.Skipf("symlink tidak dapat dibuat di platform ini: %v", err)
	}
	// realVocab berada di dir, bukan dir2: ini tetap escape dari dir2
	// dan wajib ditolak.
	if _, err := FromDirectory(dir2); err == nil {
		t.Fatal("cross-directory symlink must be rejected")
	}
	insideTarget := filepath.Join(dir2, "vocab-real.json")
	if err := os.WriteFile(insideTarget, []byte(`{"hello": 0}`), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(filepath.Join(dir2, VocabJSON)); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(insideTarget, filepath.Join(dir2, VocabJSON)); err != nil {
		t.Skipf("symlink tidak dapat dibuat di platform ini: %v", err)
	}
	cfg2, err := FromDirectory(dir2)
	if err != nil {
		t.Fatalf("symlink inside source directory must load: %v", err)
	}
	if cfg2.Vocab["hello"] != 0 {
		t.Fatalf("vocab = %v, want hello token loaded", cfg2.Vocab)
	}
}
