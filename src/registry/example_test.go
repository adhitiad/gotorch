package registry_test

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"

	"github.com/adhitiad/gotorch/src/registry"
)

func ExampleLocalProvider_importVerifyResolveRollback() {
	root, _ := os.MkdirTemp("", "gotorch-registry-")
	defer os.RemoveAll(root)
	src := filepath.Join(root, "src")
	_ = os.MkdirAll(src, 0o755)
	_ = os.WriteFile(filepath.Join(src, "w.bin"), []byte("hello"), 0o644)
	sum := sha256.Sum256([]byte("hello"))
	digest := "sha256:" + hex.EncodeToString(sum[:])

	p, _ := registry.NewLocalProvider(filepath.Join(root, "store"), registry.DefaultLimits())
	m := &registry.ModelManifest{
		SchemaVersion: registry.ModelManifestSchemaVersion,
		Model:         registry.ModelIdentity{Name: "demo-model"},
		Revision:      "rev1",
		Artifacts:     []registry.ManifestTensorFile{{Name: "weights", Path: "w.bin", Digest: digest, Size: 5, Format: "bin"}},
		Architecture:  registry.ManifestArchitecture{Name: "demo"},
		Status:        registry.ManifestStatusSupported,
		Runtime:       registry.ManifestRuntimeRequirements{RequiredOps: []string{"matmul"}},
	}
	_, err := p.ImportLocalManifest(context.Background(), src, m, registry.ImportPolicy{MaxFiles: 10, MaxFileBytes: 1024, MaxTotalBytes: 1024})
	fmt.Println("import err:", err)

	caps := registry.RuntimeCapabilities{Architectures: []string{"demo"}, Operators: []string{"matmul"}}
	res, _ := registry.ResolveManifest(m, caps)
	fmt.Println("resolve:", res.Status)

	_ = p.SetAlias(context.Background(), "stable", "demo-model")
	entry, ok, _ := p.Resolve(context.Background(), "stable")
	fmt.Println("alias ok:", ok, "name:", entry.Name)

	_ = p.PinRevision(context.Background(), "demo-model", "rev1")
	pins, _ := p.ListPins(context.Background())
	fmt.Println("pins:", len(pins))

	_ = p.RollbackAlias(context.Background(), "stable", "demo-model")
	entry2, _, _ := p.Resolve(context.Background(), "stable")
	fmt.Println("rollback name:", entry2.Name)

	// Output:
	// import err: <nil>
	// resolve: compatible
	// alias ok: true name: demo-model
	// pins: 1
	// rollback name: demo-model
}
