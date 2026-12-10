package inference

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/generation"
)

// TestGGUFChunkedPrefillMatchesUnchunked memverifikasi wiring T30.3:
// PrefillChunkSize pada GGUFGenerator diteruskan ke Generator dan hasil
// token identik dengan prefill sekaligus, termasuk pada mode blok.
func TestGGUFChunkedPrefillMatchesUnchunked(t *testing.T) {
	model := loadMinimalGGUFModelForKV(t)
	prompt := []int64{1, 2, 3, 4}
	ctx := context.Background()

	genWith := func(chunk int, alloc *generation.KVBlockAllocator) *GGUFGenerator {
		gen, err := NewGGUFGenerator(model, nil, GGUFGeneratorOptions{
			Limits:           TextLimits{MaxBatchSize: 1, MaxPromptTokens: 8, MaxNewTokens: 4, MaxTotalTokens: 8},
			Sampling:         defaultSampling(),
			PrefillChunkSize: chunk,
			BlockAllocator:   alloc,
		})
		if err != nil {
			t.Fatalf("NewGGUFGenerator chunk=%d: %v", chunk, err)
		}
		t.Cleanup(func() { _ = gen.Close() })
		return gen
	}

	reference, err := genWith(0, nil).GenerateIDs(ctx, prompt)
	if err != nil {
		t.Fatalf("unchunked GenerateIDs: %v", err)
	}
	for _, chunk := range []int{1, 2, 3, 100} {
		got, err := genWith(chunk, nil).GenerateIDs(ctx, prompt)
		if err != nil {
			t.Fatalf("chunk %d GenerateIDs: %v", chunk, err)
		}
		if len(got.GeneratedIDs) != len(reference.GeneratedIDs) {
			t.Fatalf("chunk %d generated %v, want %v", chunk, got.GeneratedIDs, reference.GeneratedIDs)
		}
		for i := range reference.GeneratedIDs {
			if got.GeneratedIDs[i] != reference.GeneratedIDs[i] {
				t.Fatalf("chunk %d token %d = %d, want %d (all got %v ref %v)", chunk, i, got.GeneratedIDs[i], reference.GeneratedIDs[i], got.GeneratedIDs, reference.GeneratedIDs)
			}
		}
	}

	// Mode blok + chunked prefill: delta mirror per chunk tetap menghasilkan
	// token yang sama.
	alloc := generation.NewKVBlockAllocator(generation.KVBlockConfig{BlockTokens: 2, MaxBlocks: 64}, nil)
	defer alloc.Close()
	gotBlock, err := genWith(2, alloc).GenerateIDs(ctx, prompt)
	if err != nil {
		t.Fatalf("chunked block GenerateIDs: %v", err)
	}
	for i := range reference.GeneratedIDs {
		if gotBlock.GeneratedIDs[i] != reference.GeneratedIDs[i] {
			t.Fatalf("chunked block token %d = %d, want %d", i, gotBlock.GeneratedIDs[i], reference.GeneratedIDs[i])
		}
	}

	// Chunk negatif ditolak.
	negGen := genWith(-1, nil)
	if _, err := negGen.GenerateIDs(ctx, prompt); err == nil {
		t.Fatal("negative PrefillChunkSize must be rejected")
	}
}

// TestGGUFStreamEmitAbortReleasesBlockLeases memeriksa streaming +
// backpressure (T30.3): emit sinkron yang gagal (analog client disconnect)
// menghentikan generation, token yang sudah ter-emit tetap terlihat, dan
// lease blok stream yang batal terlepas seluruhnya.
func TestGGUFStreamEmitAbortReleasesBlockLeases(t *testing.T) {
	model := loadMinimalGGUFModelForKV(t)
	alloc := generation.NewKVBlockAllocator(generation.KVBlockConfig{BlockTokens: 2, MaxBlocks: 64}, nil)
	defer alloc.Close()
	gen, err := NewGGUFGenerator(model, nil, GGUFGeneratorOptions{
		Limits:         TextLimits{MaxBatchSize: 1, MaxPromptTokens: 8, MaxNewTokens: 4, MaxTotalTokens: 8},
		Sampling:       defaultSampling(),
		BlockAllocator: alloc,
	})
	if err != nil {
		t.Fatalf("NewGGUFGenerator: %v", err)
	}
	defer gen.Close()

	emitted := 0
	emitErr := errors.New("client disconnected")
	_, err = gen.GenerateStreamIDs(context.Background(), []int64{1, 2, 3}, func(r generation.GenerationResult) error {
		emitted++
		if emitted == 2 {
			return emitErr
		}
		return nil
	})
	if !errors.Is(err, emitErr) {
		t.Fatalf("stream abort err = %v, want wrapped emit error", err)
	}
	if emitted != 2 {
		t.Fatalf("emitted = %d, want 2 (abort at failing emit)", emitted)
	}
	if leased, _, _ := alloc.TensorBlockStats(); leased != 0 {
		t.Fatalf("leased blocks after stream abort = %d, want 0", leased)
	}
}

// TestTextChunkedPrefillMatchesUnchunked memeriksa jalur bundle yang sama
// lewat TextGenerator.PrefillChunkSize.
func TestTextChunkedPrefillMatchesUnchunked(t *testing.T) {
	dir, _ := writeTextBundle(t)
	bundle, err := LoadTextModelBundle(context.Background(), dir, TextBundleOptions{
		TokenizerAlgorithm: data.TokenizerAlgorithmByte,
	})
	if err != nil {
		t.Fatalf("LoadTextModelBundle: %v", err)
	}
	defer bundle.Close()
	ctx := context.Background()
	req := TextRequest{PromptIDs: []int64{5, 6, 7, 8, 9}, MaxNewTokens: 3}

	bundle.Generator.PrefillChunkSize = 0
	reference, err := bundle.Generator.Generate(ctx, req)
	if err != nil {
		t.Fatalf("unchunked bundle Generate: %v", err)
	}
	for _, chunk := range []int{1, 2} {
		bundle.Generator.PrefillChunkSize = chunk
		got, err := bundle.Generator.Generate(ctx, req)
		if err != nil {
			t.Fatalf("chunk %d bundle Generate: %v", chunk, err)
		}
		if len(got.GeneratedIDs) != len(reference.GeneratedIDs) {
			t.Fatalf("chunk %d generated %v, want %v", chunk, got.GeneratedIDs, reference.GeneratedIDs)
		}
		for i := range reference.GeneratedIDs {
			if got.GeneratedIDs[i] != reference.GeneratedIDs[i] {
				t.Fatalf("chunk %d token %d = %d, want %d", chunk, i, got.GeneratedIDs[i], reference.GeneratedIDs[i])
			}
		}
	}
}
