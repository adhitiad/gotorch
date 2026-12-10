package inference

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/memory"
)

// loadModelFromBytes menulis bytes GGUF ke file temp, mem-parse dan
// memuatnya; caller wajib memanggil cleanup yang dikembalikan.
func loadModelFromBytes(t *testing.T, data []byte, opts LoadOptions) (LoadedModel, func()) {
	t.Helper()
	dir := t.TempDir()
	path := filepath.Join(dir, "model.gguf")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatalf("write GGUF: %v", err)
	}
	file, err := interop.ParseGGUFFile(path, interop.DefaultGGUFLimits())
	if err != nil {
		t.Fatalf("ParseGGUFFile: %v", err)
	}
	tensorInfos := make([]TensorInfo, 0, len(file.TensorNames()))
	for _, name := range file.TensorNames() {
		info, ok := file.Tensor(name)
		if !ok {
			_ = file.Close()
			t.Fatalf("tensor %q not found", name)
		}
		dims := make([]int64, len(info.Dimensions))
		for i, d := range info.Dimensions {
			dims[i] = int64(d)
		}
		tensorInfos = append(tensorInfos, TensorInfo{Name: info.Name, DType: "F32", Dimensions: dims, ByteSize: info.ByteSize, QuantType: info.Type.String()})
	}
	art := &ModelArtifact{Format: ModelFormatGGUF, Path: path, TensorInfos: tensorInfos}
	loader, err := NewGGUFModelLoader(art, file, opts)
	if err != nil {
		_ = file.Close()
		t.Fatalf("NewGGUFModelLoader: %v", err)
	}
	model, err := loader.Load(context.Background())
	if err != nil {
		_ = file.Close()
		t.Fatalf("Load: %v", err)
	}
	return model, func() {
		_ = model.Close(context.Background())
		_ = file.Close()
	}
}

func parseGGUFBytes(t *testing.T, data []byte) error {
	t.Helper()
	dir := t.TempDir()
	path := filepath.Join(dir, "bad.gguf")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatalf("write: %v", err)
	}
	file, err := interop.ParseGGUFFile(path, interop.DefaultGGUFLimits())
	if err == nil {
		_ = file.Close()
	}
	return err
}

// TestT30MalformedCheckpointsRejected (T30.5): checkpoint rusak ditolak
// di parser/loader tanpa panic dan tanpa model parsial.
func TestT30MalformedCheckpointsRejected(t *testing.T) {
	valid := buildMinimalGGUF(t)

	t.Run("truncated", func(t *testing.T) {
		if err := parseGGUFBytes(t, valid[:len(valid)/2]); err == nil {
			t.Fatal("truncated GGUF must be rejected")
		}
	})
	t.Run("bad magic", func(t *testing.T) {
		corrupt := append([]byte(nil), valid...)
		corrupt[0] ^= 0xFF
		if err := parseGGUFBytes(t, corrupt); err == nil {
			t.Fatal("bad-magic GGUF must be rejected")
		}
	})
	t.Run("oversized tensor dims", func(t *testing.T) {
		b := newGGUFBuilder()
		b.addMetadata("general.architecture", interop.GGUFValueString, func() { b.writeString("llama") })
		// Dimensi mustahil dengan payload kecil: byte-range tensor
		// melampaui ukuran file dan harus ditolak parser.
		b.addTensor("token_embd.weight", []uint64{1 << 30, 1 << 30}, interop.GGMLTypeF32, make([]byte, 16))
		if err := parseGGUFBytes(t, b.build()); err == nil {
			t.Fatal("tensor with oversized dims must be rejected")
		}
	})
	t.Run("tensor size beyond file", func(t *testing.T) {
		b := newGGUFBuilder()
		b.addMetadata("general.architecture", interop.GGUFValueString, func() { b.writeString("llama") })
		// Payload jauh lebih kecil dari yang dinyatakan dimensi.
		b.addTensor("token_embd.weight", []uint64{8, 4}, interop.GGMLTypeF32, make([]byte, 4))
		if err := parseGGUFBytes(t, b.build()); err == nil {
			t.Fatal("tensor extending beyond file must be rejected")
		}
	})
	t.Run("empty file", func(t *testing.T) {
		if err := parseGGUFBytes(t, nil); err == nil {
			t.Fatal("empty file must be rejected")
		}
	})
}

// TestT30LoaderBudgetExhaustion: budget mapped yang lebih kecil dari
// ukuran file menggagalkan load sebelum materialisasi apa pun.
func TestT30LoaderBudgetExhaustion(t *testing.T) {
	data := buildMinimalGGUF(t)
	budget, err := memory.NewBudget(memory.BudgetConfig{Limits: memory.BudgetLimits{MappedVirtualBytes: 16, HeapBytes: 16}})
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	path := filepath.Join(dir, "model.gguf")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	file, err := interop.ParseGGUFFile(path, interop.DefaultGGUFLimits())
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	tensorInfos := make([]TensorInfo, 0, len(file.TensorNames()))
	for _, name := range file.TensorNames() {
		info, ok := file.Tensor(name)
		if !ok {
			t.Fatalf("tensor %q not found", name)
		}
		dims := make([]int64, len(info.Dimensions))
		for i, d := range info.Dimensions {
			dims[i] = int64(d)
		}
		tensorInfos = append(tensorInfos, TensorInfo{Name: info.Name, DType: "F32", Dimensions: dims, ByteSize: info.ByteSize, QuantType: "none"})
	}
	art := &ModelArtifact{Format: ModelFormatGGUF, Path: path, TensorInfos: tensorInfos}
	loader, err := NewGGUFModelLoader(art, file, LoadOptions{DType: "F32", Budget: budget})
	if err != nil {
		t.Fatal(err)
	}
	model, err := loader.Load(context.Background())
	if err == nil {
		_ = model.Close(context.Background())
		t.Fatal("load with tiny mapped budget must fail")
	}
	if !errors.Is(err, memory.ErrMemoryLimit) {
		t.Fatalf("load error = %v, want ErrMemoryLimit", err)
	}
	// Residual budget harus nol setelah kegagalan (tidak ada reservasi bocor).
	usage := budget.Stats().Usage
	if usage.MappedVirtualBytes != 0 || usage.HeapBytes != 0 {
		t.Fatalf("budget usage after failed load = %+v, want zero residuals", usage)
	}
}

// TestT30RepeatedLifecycle (T30.5): siklus berulang load/generate/
// cancel/close tidak membocorkan goroutine atau lease blok.
func TestT30RepeatedLifecycle(t *testing.T) {
	data := buildMinimalGGUF(t)
	alloc := generation.NewKVBlockAllocator(generation.KVBlockConfig{BlockTokens: 2, MaxBlocks: 128}, nil)
	defer alloc.Close()

	var baseline int
	for i := 0; i < 12; i++ {
		model, cleanup := loadModelFromBytes(t, data, LoadOptions{DType: "F32"})
		gen, err := NewGGUFGenerator(model, nil, GGUFGeneratorOptions{
			Limits:         TextLimits{MaxBatchSize: 1, MaxPromptTokens: 8, MaxNewTokens: 4, MaxTotalTokens: 8},
			Sampling:       defaultSampling(),
			BlockAllocator: alloc,
		})
		if err != nil {
			cleanup()
			t.Fatalf("iter %d NewGGUFGenerator: %v", i, err)
		}
		if i%3 == 2 {
			// Varian cancel: batalkan di emit pertama (client disconnect).
			ctx, cancel := context.WithCancel(context.Background())
			_, err := gen.GenerateStreamIDs(ctx, []int64{1, 2, 3}, func(generation.GenerationResult) error {
				cancel()
				return nil
			})
			if !errors.Is(err, context.Canceled) {
				t.Fatalf("iter %d cancel stream err = %v, want context.Canceled", i, err)
			}
		} else {
			if _, err := gen.GenerateIDs(context.Background(), []int64{1, 2, 3}); err != nil {
				t.Fatalf("iter %d GenerateIDs: %v", i, err)
			}
		}
		if err := gen.Close(); err != nil {
			t.Fatalf("iter %d gen Close: %v", i, err)
		}
		cleanup()
		if leased, _, _ := alloc.TensorBlockStats(); leased != 0 {
			t.Fatalf("iter %d leased blocks after close = %d, want 0", i, leased)
		}
		if i == 0 {
			time.Sleep(20 * time.Millisecond)
			baseline = runtime.NumGoroutine()
		}
	}
	time.Sleep(50 * time.Millisecond)
	if delta := runtime.NumGoroutine() - baseline; delta > 4 {
		t.Fatalf("goroutine delta after lifecycle loop = %d (baseline %d now %d), want <= 4", delta, baseline, runtime.NumGoroutine())
	}
}

// TestT30ConcurrentLifecycle (T30.5): banyak model dimuat/dijalankan/
// ditutup bersamaan; tidak ada error dan tidak ada lease yang tertinggal.
func TestT30ConcurrentLifecycle(t *testing.T) {
	data := buildMinimalGGUF(t)
	alloc := generation.NewKVBlockAllocator(generation.KVBlockConfig{BlockTokens: 2, MaxBlocks: 512}, nil)
	defer alloc.Close()

	var wg sync.WaitGroup
	errsList := make([]error, 4)
	for g := 0; g < 4; g++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			model, cleanup := loadModelFromBytes(t, data, LoadOptions{DType: "F32"})
			defer cleanup()
			gen, err := NewGGUFGenerator(model, nil, GGUFGeneratorOptions{
				Limits:         TextLimits{MaxBatchSize: 1, MaxPromptTokens: 8, MaxNewTokens: 4, MaxTotalTokens: 8},
				Sampling:       defaultSampling(),
				BlockAllocator: alloc,
			})
			if err != nil {
				errsList[idx] = err
				return
			}
			defer gen.Close()
			for run := 0; run < 3; run++ {
				if _, err := gen.GenerateIDs(context.Background(), []int64{1, 2, 3}); err != nil {
					errsList[idx] = err
					return
				}
			}
			_ = errs.ErrInvalidArgument
		}(g)
	}
	wg.Wait()
	for i, err := range errsList {
		if err != nil {
			t.Fatalf("goroutine %d: %v", i, err)
		}
	}
	if leased, _, _ := alloc.TensorBlockStats(); leased != 0 {
		t.Fatalf("leased after concurrent lifecycle = %d, want 0", leased)
	}
}
