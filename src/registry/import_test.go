package registry

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"testing"
)

func sha256Hex(b []byte) string { s := sha256.Sum256(b); return "sha256:" + hex.EncodeToString(s[:]) }

func TestImportLocalManifestSuccessAndAtomic(t *testing.T) {
	root := t.TempDir()
	src := t.TempDir()
	if err := os.WriteFile(filepath.Join(src, "w.bin"), []byte("hello"), 0o644); err != nil {
		t.Fatal(err)
	}
	p, err := NewLocalProvider(root, DefaultLimits())
	if err != nil {
		t.Fatal(err)
	}
	m := &ModelManifest{SchemaVersion: ModelManifestSchemaVersion, Model: ModelIdentity{Name: "demo-model"}, Revision: "rev1", Artifacts: []ManifestTensorFile{{Name: "weights", Path: "w.bin", Digest: sha256Hex([]byte("hello")), Size: 5, Format: "bin"}}, Architecture: ManifestArchitecture{Name: "demo"}, Status: ManifestStatusSupported}
	res, err := p.ImportLocalManifest(context.Background(), src, m, ImportPolicy{MaxFiles: 10, MaxFileBytes: 1024, MaxTotalBytes: 1024, AllowedOrigins: []string{"https://example.com"}})
	if err != nil {
		t.Fatalf("import: %v", err)
	}
	if res.Files != 1 || res.TotalBytes != 5 {
		t.Fatalf("res=%+v", res)
	}
	got, ok, err := p.Lookup(context.Background(), "demo-model")
	if err != nil || !ok || got.Revision != "rev1" {
		t.Fatalf("lookup got=%+v ok=%v err=%v", got, ok, err)
	}
	// staging cleaned
	entries, _ := os.ReadDir(filepath.Join(root, ".staging"))
	if len(entries) != 0 {
		t.Fatalf("staging not cleaned: %v", entries)
	}
}

func TestImportLocalManifestDigestMismatchNoPublish(t *testing.T) {
	root := t.TempDir()
	src := t.TempDir()
	if err := os.WriteFile(filepath.Join(src, "w.bin"), []byte("hello"), 0o644); err != nil {
		t.Fatal(err)
	}
	p, err := NewLocalProvider(root, DefaultLimits())
	if err != nil {
		t.Fatal(err)
	}
	m := &ModelManifest{SchemaVersion: ModelManifestSchemaVersion, Model: ModelIdentity{Name: "demo-model"}, Revision: "rev1", Artifacts: []ManifestTensorFile{{Name: "weights", Path: "w.bin", Digest: sha256Hex([]byte("WRONG")), Size: 5, Format: "bin"}}, Architecture: ManifestArchitecture{Name: "demo"}, Status: ManifestStatusSupported}
	if _, err := p.ImportLocalManifest(context.Background(), src, m, ImportPolicy{MaxFiles: 10, MaxFileBytes: 1024, MaxTotalBytes: 1024}); err == nil {
		t.Fatal("expected digest mismatch")
	}
	if _, ok, _ := p.Lookup(context.Background(), "demo-model"); ok {
		t.Fatal("model should not be published")
	}
	entries, _ := os.ReadDir(filepath.Join(root, ".staging"))
	if len(entries) != 0 {
		t.Fatalf("staging not cleaned: %v", entries)
	}
	if _, err := os.Stat(filepath.Join(root, "models", "demo-model", "rev1")); !os.IsNotExist(err) {
		t.Fatalf("final dir should not exist, err=%v", err)
	}
}

func TestImportLocalManifestBoundsAndDuplicateRevision(t *testing.T) {
	root := t.TempDir()
	src := t.TempDir()
	if err := os.WriteFile(filepath.Join(src, "w.bin"), []byte("hello"), 0o644); err != nil {
		t.Fatal(err)
	}
	p, err := NewLocalProvider(root, DefaultLimits())
	if err != nil {
		t.Fatal(err)
	}
	m := &ModelManifest{SchemaVersion: ModelManifestSchemaVersion, Model: ModelIdentity{Name: "demo-model"}, Revision: "rev1", Artifacts: []ManifestTensorFile{{Name: "weights", Path: "w.bin", Digest: sha256Hex([]byte("hello")), Size: 5, Format: "bin"}}, Architecture: ManifestArchitecture{Name: "demo"}, Status: ManifestStatusSupported}
	if _, err := p.ImportLocalManifest(context.Background(), src, m, ImportPolicy{MaxFiles: 10, MaxFileBytes: 4, MaxTotalBytes: 1024}); err == nil {
		t.Fatal("expected file size limit")
	}
	if _, err := p.ImportLocalManifest(context.Background(), src, m, ImportPolicy{MaxFiles: 0, MaxFileBytes: 1024, MaxTotalBytes: 4}); err == nil {
		t.Fatal("expected total size limit")
	}
	if _, err := p.ImportLocalManifest(context.Background(), src, m, ImportPolicy{MaxFiles: 10, MaxFileBytes: 1024, MaxTotalBytes: 1024}); err != nil {
		t.Fatalf("import: %v", err)
	}
	// duplicate revision
	m2 := *m
	m2.Model = ModelIdentity{Name: "demo-model2"}
	if _, err := p.ImportLocalManifest(context.Background(), src, &m2, ImportPolicy{MaxFiles: 10, MaxFileBytes: 1024, MaxTotalBytes: 1024}); err == nil {
		t.Fatal("expected duplicate revision")
	}
}

func TestEnforceOriginAllowlist(t *testing.T) {
	if err := EnforceOriginAllowlist("https://huggingface.co/org/model", []string{"https://huggingface.co"}); err != nil {
		t.Fatalf("expected allow: %v", err)
	}
	if err := EnforceOriginAllowlist("https://evil.com/x", []string{"https://huggingface.co"}); err == nil {
		t.Fatal("expected reject")
	}
	if err := EnforceOriginAllowlist("https://evil.com/x", nil); err == nil {
		t.Fatal("expected fail-closed")
	}
}
func TestImportLocalManifestPathEscapeAndSizeLimit(t *testing.T) {
	root := t.TempDir()
	src := t.TempDir()
	if err := os.WriteFile(filepath.Join(src, "w.bin"), []byte("hello"), 0o644); err != nil {
		t.Fatal(err)
	}
	p, err := NewLocalProvider(root, DefaultLimits())
	if err != nil {
		t.Fatal(err)
	}
	bad := &ModelManifest{SchemaVersion: ModelManifestSchemaVersion, Model: ModelIdentity{Name: "demo-model"}, Revision: "rev1", Artifacts: []ManifestTensorFile{{Name: "weights", Path: "../w.bin", Digest: sha256Hex([]byte("hello")), Size: 5, Format: "bin"}}, Architecture: ManifestArchitecture{Name: "demo"}, Status: ManifestStatusSupported}
	if _, err := p.ImportLocalManifest(context.Background(), src, bad, ImportPolicy{MaxFiles: 10, MaxFileBytes: 1024, MaxTotalBytes: 1024}); err == nil {
		t.Fatal("expected path escape rejection")
	}
	// total bytes limit
	if err := os.WriteFile(filepath.Join(src, "a.bin"), []byte("12345"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(src, "b.bin"), []byte("12345"), 0o644); err != nil {
		t.Fatal(err)
	}
	m := &ModelManifest{SchemaVersion: ModelManifestSchemaVersion, Model: ModelIdentity{Name: "demo-model2"}, Revision: "rev2", Artifacts: []ManifestTensorFile{{Name: "a", Path: "a.bin", Digest: sha256Hex([]byte("12345")), Size: 5, Format: "bin"}, {Name: "b", Path: "b.bin", Digest: sha256Hex([]byte("12345")), Size: 5, Format: "bin"}}, Architecture: ManifestArchitecture{Name: "demo"}, Status: ManifestStatusSupported}
	if _, err := p.ImportLocalManifest(context.Background(), src, m, ImportPolicy{MaxFiles: 10, MaxFileBytes: 1024, MaxTotalBytes: 6}); err == nil {
		t.Fatal("expected total bytes limit")
	}
}
