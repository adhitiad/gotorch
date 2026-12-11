package inference

import (
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/interop"
)

// TestMetadataStringArrayStrictRejectsNonString adalah regresi untuk
// pembacaan array metadata yang sebelumnya membuang elemen non-string
// diam-diam sehingga indeks token bergeser.
func TestMetadataStringArrayStrictRejectsNonString(t *testing.T) {
	b := newGGUFBuilder()
	b.addMetadata("tokenizer.ggml.tokens", interop.GGUFValueArray, func() {
		b.writeU32(uint32(interop.GGUFValueUint32))
		b.writeU64(1)
		b.writeU32(7)
	})
	data := b.build()
	path := filepath.Join(t.TempDir(), "bad-tokens.gguf")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatalf("write GGUF: %v", err)
	}
	file, err := interop.ParseGGUFFile(path, interop.DefaultGGUFLimits())
	if err != nil {
		t.Fatalf("ParseGGUFFile: %v", err)
	}
	defer file.Close()
	art := &ModelArtifact{Format: ModelFormatGGUF, Path: path}
	loader, err := NewGGUFModelLoader(art, file, LoadOptions{})
	if err != nil {
		t.Fatalf("NewGGUFModelLoader: %v", err)
	}
	if _, _, err := loader.metadataStringArrayStrict(ggufKeyTokenList); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("strict string array: got %v, want ErrInvalidSerialization", err)
	}
}
