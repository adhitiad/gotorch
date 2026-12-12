package main

import (
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/cli"
)

// Regresi D5-4: `registry cache-put` tidak boleh mengikuti symlink
// keluar dari direktori model ke CAS (konsisten dengan verify
// yang memakai containedPath).
func TestRegistryCachePutRejectsSymlinkEscape(t *testing.T) {
	root := t.TempDir()
	modelDir := filepath.Join(root, "model")
	outside := filepath.Join(root, "outside")
	if err := os.MkdirAll(modelDir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(outside, 0o700); err != nil {
		t.Fatal(err)
	}
	secret := []byte("outside-the-model-tree")
	if err := os.WriteFile(filepath.Join(outside, "secret.bin"), secret, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(modelDir, "link")); err != nil {
		t.Skipf("symlink tidak tersedia di lingkungan ini: %v", err)
	}
	sum := sha256.Sum256(secret)
	content := `{"schema_version":1,"entries":[{"name":"m","version":"1.0.0",` +
		`"directory":"model","description":"test","artifacts":[` +
		`{"path":"link/secret.bin","digest":"` + hex.EncodeToString(sum[:]) + `"}]}]}`
	regPath := filepath.Join(root, "models.json")
	if err := os.WriteFile(regPath, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
	casDir := filepath.Join(root, "cas")
	code, _, _ := execute("--format=json", "registry", "cache-put", "--file="+regPath, "--name=m", "--cas="+casDir)
	if code == cli.ExitOK {
		t.Fatalf("cache-put mengikuti symlink keluar direktori model (code=%d), want rejection", code)
	}
	if entries, err := os.ReadDir(filepath.Join(casDir, "sha256")); err == nil && len(entries) > 0 {
		t.Fatalf("CAS berisi %d entri dari jalur symlink escape, want kosong", len(entries))
	}
}
