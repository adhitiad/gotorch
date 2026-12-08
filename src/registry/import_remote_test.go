package registry

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestImportRemoteManifestEndToEnd(t *testing.T) {
	root := t.TempDir()
	p, err := NewLocalProvider(root, DefaultLimits())
	if err != nil {
		t.Fatal(err)
	}
	content := []byte("hello-remote")
	digest := sha256Hex(content)
	m := &ModelManifest{SchemaVersion: ModelManifestSchemaVersion, Model: ModelIdentity{Name: "remote-model"}, Revision: "rev1", Artifacts: []ManifestTensorFile{{Name: "weights", Path: "w.bin", Digest: digest, Size: int64(len(content)), Format: "bin"}}, Architecture: ManifestArchitecture{Name: "demo"}, Source: ManifestSource{URL: "https://example.com/models/demo"}, Status: ManifestStatusSupported}
	dl := FuncBlobDownloader(func(ctx context.Context, sourceURL string, expectedDigest string, maxBytes int64, dst string) (int64, error) {
		if strings.TrimSpace(sourceURL) == "" {
			return 0, fmt.Errorf("missing url")
		}
		if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
			return 0, err
		}
		return int64(len(content)), os.WriteFile(dst, content, 0o644)
	})
	res, err := p.ImportRemoteManifest(context.Background(), map[string]string{"weights": "https://example.com/models/demo/w.bin"}, m, dl, ImportPolicy{MaxFiles: 10, MaxFileBytes: 1024, MaxTotalBytes: 1024, AllowedOrigins: []string{"https://example.com"}})
	if err != nil {
		t.Fatalf("import: %v", err)
	}
	if res.Files != 1 {
		t.Fatalf("res=%+v", res)
	}
	got, ok, err := p.Lookup(context.Background(), "remote-model")
	if err != nil || !ok || got.Revision != "rev1" {
		t.Fatalf("lookup=%+v ok=%v err=%v", got, ok, err)
	}

	// allowlist reject
	m2 := *m
	m2.Model = ModelIdentity{Name: "remote-model2"}
	m2.Revision = "rev2"
	_, err = p.ImportRemoteManifest(context.Background(), map[string]string{"weights": "https://evil.com/w.bin"}, &m2, dl, ImportPolicy{MaxFiles: 10, MaxFileBytes: 1024, MaxTotalBytes: 1024, AllowedOrigins: []string{"https://example.com"}})
	if err == nil {
		t.Fatal("expected allowlist rejection")
	}
}
