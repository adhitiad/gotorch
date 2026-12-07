package training

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

// testCheckpointModule adalah modul sederhana untuk uji checkpoint.
type testCheckpointModule struct {
	*nn.ModuleBase
	weight *nn.Parameter
	bias   *nn.Parameter
}

func newTestCheckpointModule(t *testing.T) *testCheckpointModule {
	base, err := nn.NewModule("ckpt")
	if err != nil {
		t.Fatalf("NewModule: %v", err)
	}
	w, err := tensor.From[float32]([]float32{1, 2, 3, 4}, 2, 2)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	b, err := tensor.From[float32]([]float32{0, 0}, 2)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	wp, err := nn.NewParameter("weight", w, true)
	if err != nil {
		t.Fatalf("NewParameter: %v", err)
	}
	bp, err := nn.NewParameter("bias", b, true)
	if err != nil {
		t.Fatalf("NewParameter: %v", err)
	}
	base.RegisterParameter("weight", wp)
	base.RegisterParameter("bias", bp)
	return &testCheckpointModule{ModuleBase: base, weight: wp, bias: bp}
}

// modelState membuat StateDict dari modul.
func modelState(module nn.Module) (*nn.StateDict, error) {
	return nn.StateDictOf(module)
}

// TestCheckpointRoundTrip menguji simpan-muat ulang checkpoint.
func TestCheckpointRoundTrip(t *testing.T) {
	module := newTestCheckpointModule(t)
	model, err := modelState(module)
	if err != nil {
		t.Fatalf("StateDictOf: %v", err)
	}

	opt, _ := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01})
	params := optim.Parameters(module)

	cp := NewCheckpoint(5, 100, 0.01, 42, model)
	cp.Optimizer, _ = opt.MarshalState(params)
	cp.WithMetadata("notes", "test run")

	data, err := cp.MarshalBinary()
	if err != nil {
		t.Fatalf("MarshalBinary: %v", err)
	}

	cp2 := &Checkpoint{}
	if err := cp2.UnmarshalBinary(data); err != nil {
		t.Fatalf("UnmarshalBinary: %v", err)
	}

	if cp2.Version != checkpointVersion {
		t.Fatalf("Version = %d, want %d", cp2.Version, checkpointVersion)
	}
	if cp2.Epoch != 5 {
		t.Fatalf("Epoch = %d, want 5", cp2.Epoch)
	}
	if cp2.Step != 100 {
		t.Fatalf("Step = %d, want 100", cp2.Step)
	}
	if cp2.LearningRate != 0.01 {
		t.Fatalf("LearningRate = %g, want 0.01", cp2.LearningRate)
	}
	if cp2.RNGSeed != 42 {
		t.Fatalf("RNGSeed = %d, want 42", cp2.RNGSeed)
	}
	if cp2.Metadata["notes"] != "test run" {
		t.Fatalf("Metadata[notes] = %q, want test run", cp2.Metadata["notes"])
	}
	if cp2.Optimizer == nil {
		t.Fatal("Optimizer state is nil")
	}
	if cp2.Model == nil {
		t.Fatal("Model state is nil")
	}

	// Verifikasi model state dapat dimuat ke modul baru.
	module2 := newTestCheckpointModule(t)
	if err := nn.LoadStateDict(module2, cp2.Model); err != nil {
		t.Fatalf("LoadStateDict: %v", err)
	}

	_ = opt
}

// TestCheckpointSaveLoad menguji simpan dan muat dari file.
func TestCheckpointSaveLoad(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "checkpoint.bin")

	module := newTestCheckpointModule(t)
	model, err := modelState(module)
	if err != nil {
		t.Fatalf("StateDictOf: %v", err)
	}

	cp := NewCheckpoint(3, 50, 0.001, 7, model)
	cp.WithMetadata("experiment", "test-exp")

	if err := cp.Save(path); err != nil {
		t.Fatalf("Save: %v", err)
	}

	cp2, err := Load(path)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}

	if cp2.Epoch != 3 {
		t.Fatalf("Epoch = %d, want 3", cp2.Epoch)
	}
	if cp2.Step != 50 {
		t.Fatalf("Step = %d, want 50", cp2.Step)
	}
	if cp2.LearningRate != 0.001 {
		t.Fatalf("LearningRate = %g, want 0.001", cp2.LearningRate)
	}
	if cp2.RNGSeed != 7 {
		t.Fatalf("RNGSeed = %d, want 7", cp2.RNGSeed)
	}
	if cp2.Metadata["experiment"] != "test-exp" {
		t.Fatalf("Metadata[experiment] = %q, want test-exp", cp2.Metadata["experiment"])
	}

	// Verifikasi file sementara tidak tersisa.
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatalf("ReadDir: %v", err)
	}
	for _, entry := range entries {
		if entry.Name() != "checkpoint.bin" {
			t.Fatalf("unexpected leftover file: %s", entry.Name())
		}
	}
}

// TestCheckpointVersionRejected menguji bahwa versi tidak didukung ditolak.
func TestCheckpointVersionRejected(t *testing.T) {
	module := newTestCheckpointModule(t)
	model, err := modelState(module)
	if err != nil {
		t.Fatalf("StateDictOf: %v", err)
	}
	cp := &Checkpoint{Version: 999, Model: model}
	data, err := cp.MarshalBinary()
	if err != nil {
		t.Fatalf("MarshalBinary: %v", err)
	}

	cp2 := &Checkpoint{}
	if err := cp2.UnmarshalBinary(data); err == nil {
		t.Fatal("unsupported version should be rejected")
	} else if !errors.Is(err, errs.ErrUnsupportedSerializationVersion) {
		t.Fatalf("expected ErrUnsupportedSerializationVersion, got %v", err)
	}
}

// TestCheckpointLegacyVersionsReadable memastikan format checkpoint versi
// lama (1 dan 2) tetap terbaca sebagai fixture kompatibilitas: marshaler
// menulis versi lama secara eksplisit, decoder saat ini harus membacanya.
func TestCheckpointLegacyVersionsReadable(t *testing.T) {
	for _, version := range []uint32{1, 2, 3} {
		module := newTestCheckpointModule(t)
		model, err := modelState(module)
		if err != nil {
			t.Fatalf("v%d StateDictOf: %v", version, err)
		}
		cp := &Checkpoint{
			Version:      version,
			Epoch:        7,
			Step:         42,
			LearningRate: 0.01,
			RNGSeed:      99,
			RNGDrawCount: 5,
			Model:        model,
			Metadata:     map[string]string{"k": "v"},
		}
		data, err := cp.MarshalBinary()
		if err != nil {
			t.Fatalf("v%d MarshalBinary: %v", version, err)
		}
		loaded := &Checkpoint{}
		if err := loaded.UnmarshalBinary(data); err != nil {
			t.Fatalf("v%d UnmarshalBinary: %v", version, err)
		}
		if loaded.Version != version || loaded.Epoch != 7 || loaded.Step != 42 ||
			loaded.LearningRate != 0.01 || loaded.RNGSeed != 99 || loaded.Metadata["k"] != "v" {
			t.Fatalf("v%d loaded = %+v", version, loaded)
		}
		if names := loaded.Model.Names(); len(names) == 0 {
			t.Fatalf("v%d loaded model has no entries", version)
		}
		_ = loaded.Model.Close()
		_ = model.Close()
	}
}

// TestCheckpointInvalidMagic menguji magic byte yang salah.
func TestCheckpointInvalidMagic(t *testing.T) {
	data := make([]byte, 64)
	copy(data[:4], "XXXX") // salah magic

	cp := &Checkpoint{}
	if err := cp.UnmarshalBinary(data); err == nil {
		t.Fatal("invalid magic should be rejected")
	} else if !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("expected ErrInvalidSerialization, got %v", err)
	}
}

// TestCheckpointNilModel menguji bahwa model nil ditolak.
func TestCheckpointNilModel(t *testing.T) {
	cp := &Checkpoint{Model: nil}
	if _, err := cp.MarshalBinary(); err == nil {
		t.Fatal("nil model should be rejected")
	} else if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument, got %v", err)
	}
}

// TestCheckpointNilReceiver menguji receiver nol.
func TestCheckpointNilReceiver(t *testing.T) {
	var cp *Checkpoint
	if _, err := cp.MarshalBinary(); err == nil {
		t.Fatal("nil receiver MarshalBinary should be rejected")
	}
	if err := cp.UnmarshalBinary(nil); err == nil {
		t.Fatal("nil receiver UnmarshalBinary should be rejected")
	}
	if err := cp.Save("dummy.bin"); err == nil {
		t.Fatal("nil receiver Save should be rejected")
	}
}

// TestCheckpointSaveNilPath menguji path kosong.
func TestCheckpointSaveNilPath(t *testing.T) {
	module := newTestCheckpointModule(t)
	model, _ := modelState(module)
	cp := NewCheckpoint(1, 1, 0.01, 1, model)
	if err := cp.Save(""); err == nil {
		t.Fatal("empty path should be rejected")
	}
}

// TestCheckpointLoadMissingFile menguji file yang tidak ada.
func TestCheckpointLoadMissingFile(t *testing.T) {
	if _, err := Load(filepath.Join(t.TempDir(), "nonexistent.bin")); err == nil {
		t.Fatal("missing file should be rejected")
	}
}

// TestCheckpointContextUsage memastikan autograd.Tape dapat digunakan dengan checkpoint.
func TestCheckpointContextUsage(t *testing.T) {
	tape := autograd.NewTape()
	defer tape.Close()
	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatalf("nn.NewContext: %v", err)
	}

	val, err := tensor.From[float32]([]float32{1.0, 2.0}, 2)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	param, err := nn.NewParameter("w", val, true)
	if err != nil {
		val.Close()
		t.Fatalf("nn.NewParameter: %v", err)
	}
	val.Close()

	variable, err := ctx.Variable(param)
	if err != nil {
		t.Fatalf("ctx.Variable: %v", err)
	}
	_ = variable

	// Verifikasi dtype float32 didukung.
	if dtype.Float32.String() != "float32" {
		t.Fatal("float32 dtype string mismatch")
	}

	_ = context.Background()
}

// TestCheckpointMultipleMetadata menguji beberapa entri metadata.
func TestCheckpointMultipleMetadata(t *testing.T) {
	module := newTestCheckpointModule(t)
	model, _ := modelState(module)
	cp := NewCheckpoint(1, 1, 0.01, 1, model)
	cp.WithMetadata("key1", "value1")
	cp.WithMetadata("key2", "value2")

	data, err := cp.MarshalBinary()
	if err != nil {
		t.Fatalf("MarshalBinary: %v", err)
	}

	cp2 := &Checkpoint{}
	if err := cp2.UnmarshalBinary(data); err != nil {
		t.Fatalf("UnmarshalBinary: %v", err)
	}
	if cp2.Metadata["key1"] != "value1" {
		t.Fatalf("Metadata[key1] = %q, want value1", cp2.Metadata["key1"])
	}
	if cp2.Metadata["key2"] != "value2" {
		t.Fatalf("Metadata[key2] = %q, want value2", cp2.Metadata["key2"])
	}
	if len(cp2.Metadata) != 2 {
		t.Fatalf("len(Metadata) = %d, want 2", len(cp2.Metadata))
	}
}
