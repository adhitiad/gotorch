package data

import (
	"context"
	"errors"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

// Regression sesi bug-hunt 2026-12-12 (batch data/storage).

type fakeLenDataset struct {
	n      int64
	sample Sample
}

func (d *fakeLenDataset) Len() int64 { return d.n }

func (d *fakeLenDataset) At(ctx context.Context, index int64) (Sample, error) {
	if index < 0 || index >= d.n {
		return Sample{}, errFakeIndex
	}
	return d.sample, nil
}

func (d *fakeLenDataset) Close() error { return nil }

var errFakeIndex = errors.New("fake dataset index out of range")

func TestManifestCatalogSymlinkEscapeRejected(t *testing.T) {
	root := t.TempDir()
	outside := t.TempDir()
	if err := os.Symlink(outside, filepath.Join(root, "demo-ds")); err != nil {
		t.Skipf("symlink tidak tersedia di host ini: %v", err)
	}
	cat, err := NewLocalDatasetCatalog(root)
	if err != nil {
		t.Fatalf("NewLocalDatasetCatalog: %v", err)
	}
	if err := cat.Put(context.Background(), sampleManifest()); err == nil {
		t.Fatal("Put melalui symlink keluar root harus ditolak")
	}
	if _, err := os.Stat(filepath.Join(outside, "v1.0.0.manifest.json")); !os.IsNotExist(err) {
		t.Fatalf("file tidak boleh dibuat di luar root, stat err=%v", err)
	}
}

func TestWordPieceLongWordCompletesAndHonorsCancel(t *testing.T) {
	tok, err := NewWordPieceTokenizerWithVocab(map[string]int64{UNKName: 0, "a": 1}, map[string]int64{UNKName: 0})
	if err != nil {
		t.Fatalf("NewWordPieceTokenizerWithVocab: %v", err)
	}
	enc, err := tok.Encode(context.Background(), strings.Repeat("a", 20000))
	if err != nil {
		t.Fatalf("Encode kata panjang: %v", err)
	}
	if len(enc.IDs()) != 20000 {
		t.Fatalf("ids=%d, want 20000", len(enc.IDs()))
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := tok.Encode(ctx, strings.Repeat("a", 20000)); !errors.Is(err, context.Canceled) {
		t.Fatalf("Encode ctx batal err=%v, ingin context.Canceled", err)
	}
}

func TestUnigramLongWordCompletes(t *testing.T) {
	tok, err := NewUnigramTokenizerWithVocab(
		map[string]int64{UNKName: 0, "a": 1},
		map[int64]float64{0: 0, 1: -0.1},
		map[string]int64{UNKName: 0},
	)
	if err != nil {
		t.Fatalf("NewUnigramTokenizerWithVocab: %v", err)
	}
	enc, err := tok.Encode(context.Background(), strings.Repeat("a", 20000))
	if err != nil {
		t.Fatalf("Encode kata panjang: %v", err)
	}
	if len(enc.IDs()) != 20000 {
		t.Fatalf("ids=%d, want 20000", len(enc.IDs()))
	}
}

func TestBPEApplyMergesHonorsCancel(t *testing.T) {
	tok := &BPETokenizer{merges: []mergeRule{{left: 1, right: 2, id: 3}}}
	units := []bpeUnitSpan{{id: 1, start: 0, end: 1}, {id: 2, start: 1, end: 2}}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := tok.applyMergesSpans(ctx, units); !errors.Is(err, context.Canceled) {
		t.Fatalf("applyMergesSpans ctx batal err=%v, ingin context.Canceled", err)
	}
}

func TestHFSplitAddedTokensHonorsCancel(t *testing.T) {
	tok := &HuggingFaceByteLevelTokenizer{addedTokens: []hfAddedToken{{Content: "<special>"}}}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := tok.splitAddedTokens(ctx, strings.Repeat("x", 10000)); !errors.Is(err, context.Canceled) {
		t.Fatalf("splitAddedTokens ctx batal err=%v, ingin context.Canceled", err)
	}
}

func TestDatasetCapHintBoundsHugeLen(t *testing.T) {
	ds := &fakeLenDataset{n: math.MaxInt64}
	if got := datasetCapHint(ds); got != 4096 {
		t.Fatalf("datasetCapHint(MaxInt64)=%d, want 4096", got)
	}
	if got := datasetCapHint(&fakeLenDataset{n: -5}); got != 0 {
		t.Fatalf("datasetCapHint(negatif)=%d, want 0", got)
	}
}

func TestNormalizerConcurrentUse(t *testing.T) {
	n, err := NewDatasetNormalizer(None, nil)
	if err != nil {
		t.Fatalf("NewDatasetNormalizer: %v", err)
	}
	sample, err := NewSample(map[string]any{"x": float64(1)})
	if err != nil {
		t.Fatalf("NewSample: %v", err)
	}
	ds := &fakeLenDataset{n: 3, sample: sample}
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 20; j++ {
				_, _ = n.NormalizeDataset(context.Background(), ds)
				_ = n.Stats()
				_ = n.Fields()
			}
		}()
	}
	wg.Wait()
}

func TestFormatterConcurrentRegister(t *testing.T) {
	f, err := NewDatasetFormatter([]string{"a", "b"}, nil)
	if err != nil {
		t.Fatalf("NewDatasetFormatter: %v", err)
	}
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func(k int) {
			defer wg.Done()
			field := "a"
			if k%2 == 1 {
				field = "b"
			}
			for j := 0; j < 50; j++ {
				_ = f.RegisterTextField(field)
				_ = f.RegisterNumericField(field)
			}
		}(i)
	}
	wg.Wait()
}

func TestPackedTensorBatchConcurrentClose(t *testing.T) {
	b := &PackedTensorBatch{}
	var wg sync.WaitGroup
	for i := 0; i < 16; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if err := b.Close(); err != nil {
				t.Errorf("Close konkuren: %v", err)
			}
		}()
	}
	wg.Wait()
}

type failingTargetTokenizer struct{}

var errTestEncode = errors.New("encode target gagal")

func (failingTargetTokenizer) Encode(ctx context.Context, text string) (*Encoding, error) {
	if text == "chosen-text" || text == "rejected-text" {
		return nil, errTestEncode
	}
	return NewEncoding([]int64{1, 2}, []string{"a", "b"}, [][2]int64{{0, 1}, {1, 2}}, []bool{false, false})
}

func (failingTargetTokenizer) EncodeBatch(ctx context.Context, texts []string) ([]*Encoding, error) {
	out := make([]*Encoding, len(texts))
	for i, text := range texts {
		enc, err := failingTargetTokenizer{}.Encode(ctx, text)
		if err != nil {
			return nil, err
		}
		out[i] = enc
	}
	return out, nil
}

func (failingTargetTokenizer) Decode(ctx context.Context, ids []int64) (string, error) {
	return "", errTestEncode
}

func (failingTargetTokenizer) VocabSize() int64 { return 3 }

func (failingTargetTokenizer) SpecialTokens() map[string]int64 {
	return map[string]int64{PADName: 0}
}

func (failingTargetTokenizer) ID(token string) int64 { return -1 }

func (failingTargetTokenizer) Token(id int64) string { return "" }

func TestDPOCollatePropagatesLossMaskEncodeError(t *testing.T) {
	collate, err := NewDPOCollate(failingTargetTokenizer{}, 16, TruncateEnd)
	if err != nil {
		t.Fatalf("NewDPOCollate: %v", err)
	}
	sample, err := NewSample(map[string]any{
		"prompt":   "p",
		"chosen":   "chosen-text",
		"rejected": "rejected-text",
	})
	if err != nil {
		t.Fatalf("NewSample: %v", err)
	}
	if _, err := collate.Collate(context.Background(), []Sample{sample}, []int64{0}); !errors.Is(err, errTestEncode) {
		t.Fatalf("Collate err=%v, ingin error encode loss-mask diteruskan", err)
	}
}
