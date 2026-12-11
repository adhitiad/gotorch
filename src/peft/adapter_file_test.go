package peft

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

var t35Identity = AdapterFileIdentity{
	BaseModelID:       "HuggingFaceTB/SmolLM2-135M-Instruct-test",
	BaseModelRevision: "rev-t35-1",
	Architecture:      "llama",
}

func t35Injected(t *testing.T, rank int64) (*transformer.DecoderOnlyModel, *Adapter) {
	t.Helper()
	model := tinyDecoderOnly(t)
	adapter, err := NewAdapter("adapter")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = adapter.Close() })
	if _, err := InjectLoRAIntoDecoderOnly(model, adapter, InjectLoRAOptions{
		Rank: rank, Alpha: 4, DType: dtype.Float32, RNG: nn.NewRNG(11),
	}); err != nil {
		t.Fatalf("InjectLoRA: %v", err)
	}
	return model, adapter
}

func t35PerturbB(t *testing.T, adapter *Adapter) {
	t.Helper()
	wrapper := adapter.Wrappers()[0]
	if err := wrapper.B.Update(func(values []float64) ([]float64, error) {
		for i := range values {
			values[i] += 0.05
		}
		return values, nil
	}); err != nil {
		t.Fatal(err)
	}
}

func t35BValues(t *testing.T, adapter *Adapter) []float32 {
	t.Helper()
	values, err := tensor.Read[float32](adapter.Wrappers()[0].B.Value())
	if err != nil {
		t.Fatal(err)
	}
	return append([]float32(nil), values...)
}

func TestAdapterFileRoundTrip(t *testing.T) {
	model, adapter := t35Injected(t, 2)
	defer model.Close()
	t35PerturbB(t, adapter)
	want := forwardTokens(t, model, []int64{1, 4, 2, 7})

	path := filepath.Join(t.TempDir(), "adapter.gtadapter")
	if err := SaveAdapterFile(path, adapter, t35Identity); err != nil {
		t.Fatalf("SaveAdapterFile: %v", err)
	}

	model2, adapter2 := t35Injected(t, 2)
	defer model2.Close()
	manifest, err := LoadAdapterFile(path, adapter2, t35Identity)
	if err != nil {
		t.Fatalf("LoadAdapterFile: %v", err)
	}
	if manifest.Version != AdapterFileVersion || manifest.BaseModelRevision != "rev-t35-1" {
		t.Fatalf("manifest = %+v", manifest)
	}
	if len(manifest.Targets) != 4 || len(manifest.Tensors) != 8 {
		t.Fatalf("targets=%d tensors=%d, want 4/8", len(manifest.Targets), len(manifest.Tensors))
	}
	if manifest.Merged || !manifest.Enabled {
		t.Fatalf("manifest merged=%v enabled=%v, want false/true", manifest.Merged, manifest.Enabled)
	}
	for _, entry := range manifest.Tensors {
		if len(entry.SHA256) != 64 {
			t.Fatalf("digest tensor %s panjang %d, want 64 hex", entry.Name, len(entry.SHA256))
		}
	}
	got := forwardTokens(t, model2, []int64{1, 4, 2, 7})
	assertCloseFloat32(t, "forward setelah load adapter", got, want)
}

func TestAdapterFileRejectsWrongRevisionAndRankWithoutMutation(t *testing.T) {
	model, adapter := t35Injected(t, 2)
	defer model.Close()
	t35PerturbB(t, adapter)
	path := filepath.Join(t.TempDir(), "adapter.gtadapter")
	if err := SaveAdapterFile(path, adapter, t35Identity); err != nil {
		t.Fatal(err)
	}

	wrongRevision := t35Identity
	wrongRevision.BaseModelRevision = "rev-lain"
	model2, adapter2 := t35Injected(t, 2)
	defer model2.Close()
	before := t35BValues(t, adapter2)
	if _, err := LoadAdapterFile(path, adapter2, wrongRevision); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("revision salah: %v, want ErrInvalidArgument", err)
	}
	after := t35BValues(t, adapter2)
	for i := range before {
		if before[i] != after[i] {
			t.Fatalf("B termutasi pada load yang ditolak: [%d]", i)
		}
	}

	model3, adapter3 := t35Injected(t, 3)
	defer model3.Close()
	if _, err := LoadAdapterFile(path, adapter3, t35Identity); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("rank salah: %v, want ErrInvalidArgument", err)
	}
	for _, value := range t35BValues(t, adapter3) {
		if value != 0 {
			t.Fatalf("B adapter rank-lain termutasi: %v", value)
		}
	}
}

func TestAdapterFileRejectsTamperedAndTruncated(t *testing.T) {
	model, adapter := t35Injected(t, 2)
	defer model.Close()
	t35PerturbB(t, adapter)
	path := filepath.Join(t.TempDir(), "adapter.gtadapter")
	if err := SaveAdapterFile(path, adapter, t35Identity); err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	tampered := append([]byte(nil), raw...)
	tampered[len(tampered)-40] ^= 0xFF
	tamperedPath := filepath.Join(t.TempDir(), "tampered.gtadapter")
	if err := os.WriteFile(tamperedPath, tampered, 0o644); err != nil {
		t.Fatal(err)
	}
	truncatedPath := filepath.Join(t.TempDir(), "truncated.gtadapter")
	if err := os.WriteFile(truncatedPath, raw[:len(raw)/2], 0o644); err != nil {
		t.Fatal(err)
	}

	for name, p := range map[string]string{"tampered": tamperedPath, "truncated": truncatedPath} {
		model2, adapter2 := t35Injected(t, 2)
		if _, err := LoadAdapterFile(p, adapter2, t35Identity); !errors.Is(err, errs.ErrInvalidSerialization) {
			t.Fatalf("%s: %v, want ErrInvalidSerialization", name, err)
		}
		model2.Close()
	}
}

func TestAdapterFileMergedAndDisabledRoundTrip(t *testing.T) {
	model, adapter := t35Injected(t, 2)
	defer model.Close()
	t35PerturbB(t, adapter)
	if err := adapter.Merge(); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "merged.gtadapter")
	if err := SaveAdapterFile(path, adapter, t35Identity); err != nil {
		t.Fatalf("Save merged: %v", err)
	}
	want := forwardTokens(t, model, []int64{1, 4, 2, 7})

	model2, adapter2 := t35Injected(t, 2)
	defer model2.Close()
	manifest, err := LoadAdapterFile(path, adapter2, t35Identity)
	if err != nil {
		t.Fatalf("Load merged: %v", err)
	}
	if !manifest.Merged {
		t.Fatal("manifest merged harus true")
	}
	for _, wrapper := range adapter2.Wrappers() {
		if !wrapper.IsMerged() {
			t.Fatalf("wrapper %s harus merged setelah load", wrapper.Name())
		}
	}
	got := forwardTokens(t, model2, []int64{1, 4, 2, 7})
	assertCloseFloat32(t, "forward merged setelah load", got, want)

	// Disabled: manifest membawa enabled=false dan load menerapkannya.
	model3, adapter3 := t35Injected(t, 2)
	defer model3.Close()
	t35PerturbB(t, adapter3)
	if err := adapter3.SetEnabled(false); err != nil {
		t.Fatal(err)
	}
	disabledPath := filepath.Join(t.TempDir(), "disabled.gtadapter")
	if err := SaveAdapterFile(disabledPath, adapter3, t35Identity); err != nil {
		t.Fatalf("Save disabled: %v", err)
	}
	model4, adapter4 := t35Injected(t, 2)
	defer model4.Close()
	manifest, err = LoadAdapterFile(disabledPath, adapter4, t35Identity)
	if err != nil {
		t.Fatalf("Load disabled: %v", err)
	}
	if manifest.Enabled {
		t.Fatal("manifest enabled harus false")
	}
	if adapter4.IsEnabled() {
		t.Fatal("adapter hasil load harus nonaktif")
	}
}

func TestAdapterFileRejectsEmptyAdapterAndMixedEnabled(t *testing.T) {
	empty, err := NewAdapter("kosong")
	if err != nil {
		t.Fatal(err)
	}
	defer empty.Close()
	path := filepath.Join(t.TempDir(), "empty.gtadapter")
	if err := SaveAdapterFile(path, empty, t35Identity); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("save adapter kosong: %v, want ErrInvalidArgument", err)
	}
	if _, statErr := os.Stat(path); !os.IsNotExist(statErr) {
		t.Fatalf("file tidak boleh tercipta untuk save yang ditolak: stat=%v", statErr)
	}

	model, adapter := t35Injected(t, 2)
	defer model.Close()
	if err := adapter.Wrappers()[0].SetEnabled(false); err != nil {
		t.Fatal(err)
	}
	mixedPath := filepath.Join(t.TempDir(), "mixed.gtadapter")
	err = SaveAdapterFile(mixedPath, adapter, t35Identity)
	if err == nil || !strings.Contains(err.Error(), "enabled") {
		t.Fatalf("save enabled campuran: %v, want error menyebut enabled", err)
	}
}
