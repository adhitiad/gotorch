package interop

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

// Regresi A10: writer atomik tidak boleh mengikuti symlink yang
// ditanam di path .tmp terprediksi; file temp harus dibuat eksklusif
// (os.CreateTemp) sehingga isi victim tidak tertimpa.
func TestWriteSafetensorsFileIgnoresPlantedTmpSymlink(t *testing.T) {
	dir := t.TempDir()
	victim := filepath.Join(dir, "victim.txt")
	if err := os.WriteFile(victim, []byte("precious"), 0o600); err != nil {
		t.Fatal(err)
	}
	dest := filepath.Join(dir, "model.safetensors")
	if err := os.Symlink(victim, dest+".tmp"); err != nil {
		t.Skipf("symlink tidak dapat dibuat di platform ini: %v", err)
	}
	tt, err := tensor.From([]float32{1, 2}, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer tt.Close()
	if err := WriteSafetensorsFile(dest, []SafetensorsWriteEntry{{Name: "w", Tensor: tt}}, nil, DefaultSafetensorsLimits()); err != nil {
		t.Fatalf("WriteSafetensorsFile: %v", err)
	}
	content, err := os.ReadFile(victim)
	if err != nil {
		t.Fatal(err)
	}
	if string(content) != "precious" {
		t.Fatalf("planted symlink target was clobbered: %q, want untouched victim", content)
	}
	if _, err := os.Stat(dest); err != nil {
		t.Fatalf("dest missing after write: %v", err)
	}
}
