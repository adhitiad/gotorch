package inference

import (
	"bytes"
	"context"
	"io"
	"os"
	"sync"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/interop"
)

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
