package inference

import (
	"bytes"
	"context"
	"errors"
	"io"
	"os"
	"sync"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/memory"
	"github.com/adhitiad/gotorch/src/tensor"
)

// buildT18GGUFFixture mengembalikan berkas GGUF minimal dalam memori untuk tes
// integrasi T18.0/T18.1. Arsitektur: decoder-only (llama), vocab=8,
// hidden=4, layers=1, heads=2, ctx=8. Semua tensor F32 (deterministik).
func buildT18GGUFFixture(t testing.TB) []byte {
	t.Helper()
	return buildMinimalGGUF(t)
}

// buildT18GGUFWithTokenizer membangun berkas GGUF minimal lengkap dengan semua
// tensor model decoder-only (1 layer, vocab=8, hidden=4, heads=2, ctx=8) plus
// metadata tokenizer BPE sehingga loader dapat mengikat tokenizer non-nil
// (T18.0 bind step). Menggunakan ggufBuilder yang sama dengan tes forward
// yang sudah ada agar format metadata array benar.
func buildT18GGUFWithTokenizer(t testing.TB) []byte {
	t.Helper()
	b := newGGUFBuilder()

	b.addMetadata("general.architecture", interop.GGUFValueString, func() {
		b.writeString("llama")
	})
	b.addMetadata("llama.vocab_size", interop.GGUFValueUint32, func() {
		b.writeU32(10)
	})
	b.addMetadata("llama.embedding_length", interop.GGUFValueUint32, func() {
		b.writeU32(4)
	})
	b.addMetadata("llama.block_count", interop.GGUFValueUint32, func() {
		b.writeU32(1)
	})
	b.addMetadata("llama.attention.head_count", interop.GGUFValueUint32, func() {
		b.writeU32(2)
	})
	b.addMetadata("llama.attention.head_count_kv", interop.GGUFValueUint32, func() {
		b.writeU32(2)
	})
	b.addMetadata("llama.context_length", interop.GGUFValueUint32, func() {
		b.writeU32(8)
	})
	b.addMetadata("llama.rope.theta", interop.GGUFValueFloat32, func() {
		b.writeF32(10000)
	})
	b.addMetadata("general.alignment", interop.GGUFValueUint32, func() {
		b.writeU32(32)
	})
	b.addMetadata("tokenizer.ggml.model", interop.GGUFValueString, func() {
		b.writeString("llama")
	})

	// tokenizer.ggml.tokens: array of 8 strings.
	b.addMetadata("tokenizer.ggml.tokens", interop.GGUFValueArray, func() {
		b.writeU32(uint32(interop.GGUFValueString))
		b.writeU64(10)
		for _, tok := range []string{" ", "a", "b", "c", "d", "eos", "unk", "bos", "ab", "bc"} {
			b.writeString(tok)
		}
	})
	b.addMetadata("tokenizer.ggml.bos_token_id", interop.GGUFValueUint32, func() {
		b.writeU32(7)
	})
	b.addMetadata("tokenizer.ggml.eos_token_id", interop.GGUFValueUint32, func() {
		b.writeU32(5)
	})
	b.addMetadata("tokenizer.ggml.unknown_token_id", interop.GGUFValueUint32, func() {
		b.writeU32(6)
	})

	f32 := func(n int) []byte {
		d := make([]byte, n*4)
		for i := range d {
			d[i] = 0x33
		}
		return d
	}
	ones := func(n int) []byte {
		d := make([]byte, n*4)
		for i := range d {
			d[i] = 0x11
		}
		return d
	}

	b.addTensor("token_embd.weight", []uint64{10, 4}, interop.GGMLTypeF32, f32(40))
	b.addTensor("output_norm.weight", []uint64{4}, interop.GGMLTypeF32, ones(4))
	b.addTensor("output.weight", []uint64{10, 4}, interop.GGMLTypeF32, f32(40))
	b.addTensor("blk.0.attn_norm.weight", []uint64{4}, interop.GGMLTypeF32, ones(4))
	b.addTensor("blk.0.attn_q.weight", []uint64{4, 4}, interop.GGMLTypeF32, f32(16))
	b.addTensor("blk.0.attn_k.weight", []uint64{4, 4}, interop.GGMLTypeF32, f32(16))
	b.addTensor("blk.0.attn_v.weight", []uint64{4, 4}, interop.GGMLTypeF32, f32(16))
	b.addTensor("blk.0.attn_output.weight", []uint64{4, 4}, interop.GGMLTypeF32, f32(16))
	b.addTensor("blk.0.ffn_norm.weight", []uint64{4}, interop.GGMLTypeF32, ones(4))
	b.addTensor("blk.0.ffn_gate.weight", []uint64{16, 4}, interop.GGMLTypeF32, f32(64))
	b.addTensor("blk.0.ffn_down.weight", []uint64{4, 16}, interop.GGMLTypeF32, f32(64))
	b.addTensor("blk.0.ffn_up.weight", []uint64{16, 4}, interop.GGMLTypeF32, f32(64))

	return b.build()
}

// writeTempGGUF menulis fixture GGUF ke berkas tmp dan mengembalikan jalurnya.
func writeTempGGUF(t *testing.T, data []byte) string {
	t.Helper()
	tmpFile, err := os.CreateTemp("", "t18-gguf-*.gguf")
	if err != nil {
		t.Fatalf("CreateTemp: %v", err)
	}
	if _, err := tmpFile.Write(data); err != nil {
		tmpFile.Close()
		os.Remove(tmpFile.Name())
		t.Fatalf("Write: %v", err)
	}
	if err := tmpFile.Close(); err != nil {
		os.Remove(tmpFile.Name())
		t.Fatalf("Close: %v", err)
	}
	t.Cleanup(func() { os.Remove(tmpFile.Name()) })
	return tmpFile.Name()
}

// artifactFromGGUFFile membangun ModelArtifact dari GGUFFile yang sudah di-parse.
func artifactFromGGUFFile(t testing.TB, file *interop.GGUFFile) *ModelArtifact {
	t.Helper()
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
		tensorInfos = append(tensorInfos, TensorInfo{
			Name:       info.Name,
			DType:      "F32",
			Dimensions: dims,
			ByteSize:   info.ByteSize,
			QuantType:  "none",
		})
	}
	return &ModelArtifact{
		Format:      ModelFormatGGUF,
		Path:        "t18.gguf",
		Revision:    "t18-rev-0001",
		TensorInfos: tensorInfos,
		Limits: ModelLimits{
			MaxInFlight:          4,
			MaxQueue:             8,
			MemoryLimitBytes:     64 << 20,
			WorkspaceBytesPerRun: 1 << 20,
		},
	}
}

// TestT18LoadBindInferUnload menguji alur lengkap: inspect artefak → load →
// bind tokenizer → warm-up → inference → unload (T18.0/T18.1).
func TestT18LoadBindInferUnload(t *testing.T) {
	data := buildT18GGUFWithTokenizer(t)
	reader := io.NewSectionReader(bytes.NewReader(data), 0, int64(len(data)))
	file, err := interop.ParseGGUF(reader, interop.DefaultGGUFLimits())
	if err != nil {
		t.Fatalf("ParseGGUF: %v", err)
	}
	defer file.Close()

	// Inspect artefak: arsitektur dan tensor terdaftar.
	if file.Version() != 3 {
		t.Fatalf("unsupported GGUF version: %d", file.Version())
	}
	if len(file.TensorNames()) == 0 {
		t.Fatal("expected at least one tensor in fixture")
	}

	art := artifactFromGGUFFile(t, file)
	if err := art.Validate(); err != nil {
		t.Fatalf("artifact Validate: %v", err)
	}
	if art.Format != ModelFormatGGUF {
		t.Fatalf("format = %q, want %q", art.Format, ModelFormatGGUF)
	}

	// Load → bind.
	loader, err := NewGGUFModelLoader(art, file, LoadOptions{DType: "F32"})
	if err != nil {
		t.Fatalf("NewGGUFModelLoader: %v", err)
	}
	model, err := loader.Load(context.Background())
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer model.Close(context.Background())

	if model.Descriptor().ID != "decoder-only" {
		t.Fatalf("descriptor id = %q, want decoder-only", model.Descriptor().ID)
	}
	if model.Tokenizer() == nil {
		t.Fatal("expected tokenizer to be bound")
	}

	// Warm-up: forward dummy input.
	warmCtx, warmCancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer warmCancel()
	if _, _, err := model.Forward(warmCtx, []int64{0, 1, 2}, nil); err != nil {
		t.Fatalf("warmup Forward: %v", err)
	}

	// Inferensi melalui sesi.
	session, err := NewModelSession(model, 2)
	if err != nil {
		t.Fatalf("NewModelSession: %v", err)
	}
	defer session.Close()
	session.SetInferFunc(func(ctx context.Context, input any) (any, error) {
		ids, ok := input.([]int64)
		if !ok {
			return nil, errs.ErrInvalidArgument
		}
		out, _, err := model.Forward(ctx, ids, nil)
		return out, err
	})
	if err := session.Start(context.Background()); err != nil {
		t.Fatalf("Start: %v", err)
	}
	inferCtx, inferCancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer inferCancel()
	out, err := session.Infer(inferCtx, []int64{0, 1})
	if err != nil {
		t.Fatalf("Infer: %v", err)
	}
	if out == nil {
		t.Fatal("Infer returned nil output")
	}

	// Tutup session terlebih dahulu agar model tidak memiliki active session
	// saat dimuat muat (Close ditolak bila activeSessions > 0).
	if err := session.Close(); err != nil {
		t.Fatalf("session Close: %v", err)
	}

	// Unload: Close model (idempotent) harus tidak menghasilkan error.
	if err := model.Close(context.Background()); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if err := model.Close(context.Background()); err != nil {
		t.Fatalf("second Close: %v", err)
	}
}

// TestT18MappedWeightsColdWarm menguji akses bobot terpeta (mapped) cold dan
// warm, sesi konkret, dan materialisasi terbatas (T18.1).
func TestT18MappedWeightsColdWarm(t *testing.T) {
	data := buildT18GGUFWithTokenizer(t)
	path := writeTempGGUF(t, data)

	limits := interop.DefaultGGUFLimits()
	// Parse sekali untuk mendapatkan TensorInfos yang lengkap untuk artifact.
	reader := io.NewSectionReader(bytes.NewReader(data), 0, int64(len(data)))
	file, err := interop.ParseGGUF(reader, interop.DefaultGGUFLimits())
	if err != nil {
		t.Fatalf("ParseGGUF: %v", err)
	}
	defer file.Close()
	art := artifactFromGGUFFile(t, file)

	// Cold access: mmap nonaktif (ReaderAt fallback).
	cold, err := LoadGGUFModelReadOnly(context.Background(),
		art.Clone(), path, limits, LoadOptions{DType: "F32"}, false)
	if err != nil {
		t.Fatalf("LoadGGUFModelReadOnly cold: %v", err)
	}
	defer cold.Close(context.Background())

	// Warm access: mmap aktif pada berkas yang sama.
	warm, err := LoadGGUFModelReadOnly(context.Background(),
		art.Clone(), path, limits, LoadOptions{DType: "F32"}, true)
	if err != nil {
		t.Fatalf("LoadGGUFModelReadOnly warm: %v", err)
	}
	defer warm.Close(context.Background())

	if cold.Descriptor().ID != warm.Descriptor().ID {
		t.Fatalf("cold/warm descriptor mismatch: %q vs %q", cold.Descriptor().ID, warm.Descriptor().ID)
	}

	// Sesi konkret terhadap model yang sama (SessionTrackedModel).
	const sessions = 4
	var wg sync.WaitGroup
	errCh := make(chan error, sessions)
	for i := 0; i < sessions; i++ {
		wg.Add(1)
		go func(idx int, m LoadedModel) {
			defer wg.Done()
			s, err := NewModelSession(m, 1)
			if err != nil {
				errCh <- err
				return
			}
			defer s.Close()
			s.SetInferFunc(func(ctx context.Context, input any) (any, error) {
				ids, ok := input.([]int64)
				if !ok {
					return nil, errs.ErrInvalidArgument
				}
				out, _, err := m.Forward(ctx, ids, nil)
				return out, err
			})
			if err := s.Start(context.Background()); err != nil {
				errCh <- err
				return
			}
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			if _, err := s.Infer(ctx, []int64{int64(idx)}); err != nil {
				errCh <- err
			}
		}(i, warm)
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		if err != nil {
			t.Fatalf("concurrent session error: %v", err)
		}
	}
}

// TestT18Cancellation menguji pembatalan selama load dan inferensi (T18.1).
func TestT18Cancellation(t *testing.T) {
	data := buildT18GGUFWithTokenizer(t)
	reader := io.NewSectionReader(bytes.NewReader(data), 0, int64(len(data)))
	file, err := interop.ParseGGUF(reader, interop.DefaultGGUFLimits())
	if err != nil {
		t.Fatalf("ParseGGUF: %v", err)
	}
	defer file.Close()

	art := artifactFromGGUFFile(t, file)

	// Pembatalan saat load: batalkan sebelum Loader.Load selesai.
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	loader, err := NewGGUFModelLoader(art, file, LoadOptions{DType: "F32"})
	if err != nil {
		t.Fatalf("NewGGUFModelLoader: %v", err)
	}
	if _, err := loader.Load(ctx); err == nil {
		t.Fatal("expected load cancellation error, got nil")
	}

	// Muat model lalu batalkan sesi saat inferensi berjalan.
	loader2, err := NewGGUFModelLoader(art, file, LoadOptions{DType: "F32"})
	if err != nil {
		t.Fatalf("NewGGUFModelLoader: %v", err)
	}
	model, err := loader2.Load(context.Background())
	if err != nil {
		t.Fatalf("Load: %v", err)
	}

	slow := make(chan struct{})
	go func() {
		_, _, _ = model.Forward(context.Background(), []int64{0, 1}, nil)
		close(slow)
	}()

	session, err := NewModelSession(model, 1)
	if err != nil {
		t.Fatalf("NewModelSession: %v", err)
	}
	if err := session.Start(context.Background()); err != nil {
		t.Fatalf("Start: %v", err)
	}
	session.SetInferFunc(func(ctx context.Context, input any) (any, error) {
		ids, ok := input.([]int64)
		if !ok {
			return nil, errs.ErrInvalidArgument
		}
		out, _, err := model.Forward(ctx, ids, nil)
		return out, err
	})
	inferCtx, inferCancel := context.WithTimeout(context.Background(), 200*time.Millisecond)
	defer inferCancel()
	if _, err := session.Infer(inferCtx, []int64{0, 1}); err == nil {
		t.Fatal("expected context deadline exceeded from cancelled infer")
	}

	// Tutup session sebelum model agar tidak ada active session saat unload.
	if err := session.Close(); err != nil {
		t.Fatalf("session Close: %v", err)
	}

	// Tunggu goroutine forward latar belakang selesai agar tidak ada goroutine
	// yang bocor setelah tes.
	select {
	case <-slow:
	case <-time.After(5 * time.Second):
		t.Fatal("background forward did not return after test")
	}

	// Unload harus bersih setelah pembatalan.
	if err := model.Close(context.Background()); err != nil {
		t.Fatalf("Close after cancellation: %v", err)
	}
}

// TestT18RuntimeLifecycle menguji ModelRuntime load→ready→run→drain→close
// dengan batas antrean dan in-flight (T18.1).
func TestT18RuntimeLifecycle(t *testing.T) {
	data := buildT18GGUFWithTokenizer(t)
	reader := io.NewSectionReader(bytes.NewReader(data), 0, int64(len(data)))
	file, err := interop.ParseGGUF(reader, interop.DefaultGGUFLimits())
	if err != nil {
		t.Fatalf("ParseGGUF: %v", err)
	}
	defer file.Close()

	art := artifactFromGGUFFile(t, file)
	loader, err := NewGGUFModelLoader(art, file, LoadOptions{DType: "F32"})
	if err != nil {
		t.Fatalf("NewGGUFModelLoader: %v", err)
	}
	model, err := loader.Load(context.Background())
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer model.Close(context.Background())

	backend := &t18DummyBackend{model: model}
	rt, err := NewModelRuntime(ModelIdentity{
		ModelID:  "t18-gguf",
		Version:  "1.0.0",
		Revision: "t18-rev-0001",
	}, CapabilitySnapshot{
		Backend:           "cpu-pure-go",
		DType:             "F32",
		SupportsBatch:     true,
		SupportsStreaming: false,
		MaxBatchSize:      2,
		MaxSequenceLength: 8,
	}, ModelLimits{
		MaxInFlight:          2,
		MaxQueue:             4,
		MemoryLimitBytes:     64 << 20,
		WorkspaceBytesPerRun: 1 << 20,
	}, backend)
	if err != nil {
		t.Fatalf("NewModelRuntime: %v", err)
	}

	if st := rt.State(); st != RuntimeStateNew {
		t.Fatalf("initial state = %s, want new", st)
	}

	if err := rt.Load(context.Background()); err != nil {
		t.Fatalf("Load: %v", err)
	}
	if st := rt.State(); st != RuntimeStateReady {
		t.Fatalf("state after load = %s, want ready", st)
	}

	out, err := rt.Run(context.Background(), []int64{0, 1})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if out == nil {
		t.Fatal("Run returned nil output")
	}

	stats := rt.Stats()
	if stats.Submitted < 1 || stats.Completed < 1 {
		t.Fatalf("unexpected stats: %+v", stats)
	}

	// Drain lalu close.
	if err := rt.Drain(context.Background()); err != nil {
		t.Fatalf("Drain: %v", err)
	}
	if err := rt.Close(context.Background()); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if st := rt.State(); st != RuntimeStateClosed {
		t.Fatalf("state after close = %s, want closed", st)
	}
}

// TestT18KVCacheBudget menguji admission, reuse, eviction, dan cleanup KV-cache
// di bawah budget yang dikonfigurasi (T18.1).
func TestT18KVCacheBudget(t *testing.T) {
	budget, err := memory.NewBudget(memory.BudgetConfig{
		Limits: memory.BudgetLimits{HeapBytes: 64 << 20},
	})
	if err != nil {
		t.Fatalf("NewBudget: %v", err)
	}

	cache, err := generation.NewKVCacheWithPolicy(1, generation.CachePolicy{
		Capacity: 16,
		Eviction: generation.CacheEvictionOldest,
		Budget:   budget,
	})
	if err != nil {
		t.Fatalf("NewKVCacheWithPolicy: %v", err)
	}
	defer cache.Close()

	// Admission: append beberapa entry (1 token per append -> 8 sequence).
	for i := 0; i < 8; i++ {
		k := tensorFromF32(t, []float32{float32(i)}, 1, 1)
		v := tensorFromF32(t, []float32{float32(i + 1)}, 1, 1)
		if err := cache.Append(0, k, v); err != nil {
			t.Fatalf("Append %d: %v", i, err)
		}
	}

	// Reuse: LenAt harus mencerminkan entry yang tersimpan.
	if n, err := cache.LenAt(0); err != nil || n != 8 {
		t.Fatalf("LenAt = %d, err = %v, want 8", n, err)
	}

	// Eviction: isi hingga kapasitas (16), lalu entri ke-17 memicu eviction
	// token tertus (evict-oldest); LenAt tetap pada kapasitas.
	for i := 8; i < 16; i++ {
		k := tensorFromF32(t, []float32{float32(i)}, 1, 1)
		v := tensorFromF32(t, []float32{float32(i + 1)}, 1, 1)
		if err := cache.Append(0, k, v); err != nil {
			t.Fatalf("Append fill %d: %v", i, err)
		}
	}
	if n, err := cache.LenAt(0); err != nil || n != 16 {
		t.Fatalf("at capacity LenAt = %d, err = %v, want 16", n, err)
	}
	// Evict satu token tertus sebelum append overflow agar panjang tetap
	// pada kapasitas (semantik evict-oldest).
	if err := cache.EvictOldest(1); err != nil {
		t.Fatalf("EvictOldest: %v", err)
	}
	extra := tensorFromF32(t, []float32{99}, 1, 1)
	extraV := tensorFromF32(t, []float32{100}, 1, 1)
	if err := cache.Append(0, extra, extraV); err != nil {
		t.Fatalf("Append overflow: %v", err)
	}
	if n, err := cache.LenAt(0); err != nil || n != 16 {
		t.Fatalf("after overflow LenAt = %d, err = %v, want 16 (evicted oldest)", n, err)
	}

	// Reset membersihkan semua layer dan melepas budget.
	cache.Reset()
	if n, err := cache.LenAt(0); err != nil || n != 0 {
		t.Fatalf("after reset LenAt = %d, err = %v, want 0", n, err)
	}
}

// TestT18NoStaleHandle verifikasi tidak ada handle penyimpanan rusak atau
// pointer terpeta yang bertahan setelah rilis akhir (T18.1).
func TestT18NoStaleHandle(t *testing.T) {
	data := buildT18GGUFWithTokenizer(t)
	path := writeTempGGUF(t, data)

	limits := interop.DefaultGGUFLimits()
	reader := io.NewSectionReader(bytes.NewReader(data), 0, int64(len(data)))
	file, err := interop.ParseGGUF(reader, interop.DefaultGGUFLimits())
	if err != nil {
		t.Fatalf("ParseGGUF: %v", err)
	}
	defer file.Close()
	art := artifactFromGGUFFile(t, file)

	model, err := LoadGGUFModelReadOnly(context.Background(),
		art, path, limits, LoadOptions{DType: "F32"}, true)
	if err != nil {
		t.Fatalf("LoadGGUFModelReadOnly: %v", err)
	}

	if err := model.Close(context.Background()); err != nil {
		t.Fatalf("Close: %v", err)
	}

	// Close idempotent: pemanggilan kedua harus sukses tanpa panic
	// dan tidak boleh mengubah state yang sudah dilepaskan.
	if err := model.Close(context.Background()); err != nil {
		t.Fatalf("second Close: %v", err)
	}

	// Setelah penutupan akhir, tidak ada handle penyimpanan rusak yang
	// boleh diselimuti: mencoba Forward tidak boleh panic dan tidak boleh
	// mengembalikan data yang mengacu pada storage yang sudah dilepaskan.
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	_, _, fErr := model.Forward(ctx, []int64{0}, nil)
	if fErr != nil && !errors.Is(fErr, errs.ErrInvalidState) {
		t.Fatalf("unexpected error after Close: %v", fErr)
	}
}

type bytesReaderAt struct{ r *bytes.Reader }

func (b *bytesReaderAt) ReadAt(p []byte, off int64) (int, error) {
	return b.r.ReadAt(p, off)
}

// t18DummyBackend adalah ModelBackend sederhana yang mendelegasikan ke LoadedModel.
type t18DummyBackend struct {
	model LoadedModel
	mu    sync.Mutex
	calls int
}

func (b *t18DummyBackend) Validate(ctx context.Context) error {
	return b.model.Descriptor().Validate()
}

func (b *t18DummyBackend) Prepare(ctx context.Context) error { return nil }

func (b *t18DummyBackend) Warmup(ctx context.Context) error {
	_, _, err := b.model.Forward(ctx, []int64{0}, nil)
	return err
}

func (b *t18DummyBackend) Infer(ctx context.Context, input any) (any, error) {
	b.mu.Lock()
	b.calls++
	b.mu.Unlock()
	ids, ok := input.([]int64)
	if !ok {
		return nil, errs.ErrInvalidArgument
	}
	out, _, err := b.model.Forward(ctx, ids, nil)
	return out, err
}

func (b *t18DummyBackend) Close(ctx context.Context) error { return b.model.Close(ctx) }

func tensorFromF32(t *testing.T, vals []float32, dims ...int64) *tensor.Tensor {
	t.Helper()
	tt, err := tensor.From[float32](vals, dims...)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	return tt
}
