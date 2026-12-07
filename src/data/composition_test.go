package data

import (
	"context"
	"errors"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

type idDataset struct {
	ids    []string
	reads  atomic.Int64
	closes atomic.Int32
	closed atomic.Bool
}

func (d *idDataset) Len() int64 { return int64(len(d.ids)) }

func (d *idDataset) At(ctx context.Context, index int64) (Sample, error) {
	if err := checkContext(ctx); err != nil {
		return Sample{}, err
	}
	if d.closed.Load() {
		return Sample{}, errs.ErrInvalidState
	}
	if err := checkPosition(int64(len(d.ids)), index, "id dataset index"); err != nil {
		return Sample{}, err
	}
	d.reads.Add(1)
	return NewSample(map[string]any{"id": d.ids[index]})
}

func (d *idDataset) Close() error {
	d.closes.Add(1)
	d.closed.Store(true)
	return nil
}

// DatasetIdentity memberi helper test identitas berbasis isi agar derivasi
// komposisi dapat dibedakan antar anak.
func (d *idDataset) DatasetIdentity() DatasetIdentity {
	return DatasetIdentity{Name: "id-dataset", Version: strings.Join(d.ids, "+")}
}

func collectIDs(t *testing.T, dataset Dataset, count int64) []string {
	t.Helper()
	out := make([]string, 0, count)
	for i := int64(0); i < count; i++ {
		sample, err := dataset.At(context.Background(), i)
		if err != nil {
			t.Fatalf("At(%d): %v", i, err)
		}
		value, _ := sample.Value("id")
		text, _ := value.(string)
		out = append(out, text)
	}
	return out
}

func equalStrings(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func TestConcatDataset(t *testing.T) {
	first := &idDataset{ids: []string{"a0", "a1"}}
	empty := &idDataset{}
	last := &idDataset{ids: []string{"c0", "c1", "c2"}}
	concat, err := NewConcatDataset([]Dataset{first, empty, last})
	if err != nil {
		t.Fatalf("NewConcatDataset: %v", err)
	}
	if concat.Len() != 5 {
		t.Fatalf("Len = %d, want 5", concat.Len())
	}
	if first.reads.Load()+empty.reads.Load()+last.reads.Load() != 0 {
		t.Fatal("konstruktor concat tidak boleh membaca sampel (lazy)")
	}
	got := collectIDs(t, concat, 5)
	want := []string{"a0", "a1", "c0", "c1", "c2"}
	if !equalStrings(got, want) {
		t.Fatalf("urutan concat = %v, want %v", got, want)
	}
	if _, err := concat.At(context.Background(), 5); !errors.Is(err, errs.ErrOutOfBounds) {
		t.Fatalf("At di luar batas = %v, want ErrOutOfBounds", err)
	}

	// Shard-aware: satu shard per anak termasuk yang kosong.
	var shardAware ShardAwareDataset = concat
	if shardAware.NumShards() != 3 {
		t.Fatalf("NumShards = %d, want 3", shardAware.NumShards())
	}
	shard, err := shardAware.OpenShard(context.Background(), 1)
	if err != nil || shard.Len() != 0 {
		t.Fatalf("OpenShard kosong = %v, %v", shard, err)
	}
	if _, err := shardAware.OpenShard(context.Background(), 3); !errors.Is(err, errs.ErrOutOfBounds) {
		t.Fatalf("OpenShard di luar batas = %v", err)
	}

	// Integrasi Batcher: batch pertama berisi dua sampel pertama.
	batcher := testBatcher(t, 2)
	sampler := fixedSampler{indices: []int64{0, 1, 2, 3, 4}}
	batch, err := batcher.Batch(context.Background(), concat, sampler, 0)
	if err != nil {
		t.Fatalf("Batcher.Batch atas concat: %v", err)
	}
	if value, _ := batch.Samples()[0].Value("id"); value != "a0" {
		t.Fatalf("batch pertama sampel 0 id = %v, want a0", value)
	}

	if err := concat.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if first.closes.Load() != 1 || last.closes.Load() != 1 {
		t.Fatalf("anak harus tertutup tepat sekali: first=%d last=%d", first.closes.Load(), last.closes.Load())
	}
	if err := concat.Close(); err != nil {
		t.Fatalf("Close kedua: %v", err)
	}
	if first.closes.Load() != 1 {
		t.Fatalf("Close kedua menutup anak lagi: %d", first.closes.Load())
	}
	if _, err := concat.At(context.Background(), 0); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("At setelah Close = %v, want ErrInvalidState", err)
	}
	if _, err := NewConcatDataset(nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("concat tanpa anak = %v, want ErrInvalidArgument", err)
	}
	if _, err := NewConcatDataset([]Dataset{nil}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("concat anak nil = %v, want ErrInvalidArgument", err)
	}
}

func TestSubsetAndFilterDatasets(t *testing.T) {
	parent := &idDataset{ids: []string{"a", "b", "c", "d"}}
	subset, err := NewSubsetDataset(parent, []int64{2, 0, 2})
	if err != nil {
		t.Fatalf("NewSubsetDataset: %v", err)
	}
	if got := collectIDs(t, subset, 3); !equalStrings(got, []string{"c", "a", "c"}) {
		t.Fatalf("subset = %v, want [c a c] (duplikat diizinkan)", got)
	}
	if _, err := NewSubsetDataset(parent, []int64{4}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("subset indeks liar = %v, want ErrInvalidArgument", err)
	}
	if err := subset.Close(); err != nil {
		t.Fatalf("subset Close: %v", err)
	}

	filterParent := &idDataset{ids: []string{"a", "b", "c", "d"}}
	filtered, err := NewFilteredDataset(context.Background(), filterParent, func(ctx context.Context, index int64, sample Sample) (bool, error) {
		return index%2 == 0, nil
	})
	if err != nil {
		t.Fatalf("NewFilteredDataset: %v", err)
	}
	if got := collectIDs(t, filtered, 2); !equalStrings(got, []string{"a", "c"}) {
		t.Fatalf("filtered = %v, want [a c]", got)
	}
	if got := filterParent.reads.Load(); got < 4 {
		t.Fatalf("filter harus memindai induk sekali konstruksi, reads=%d", got)
	}
	if err := filtered.Close(); err != nil {
		t.Fatalf("filtered Close: %v", err)
	}

	boom := errors.New("predicate boom")
	if _, err := NewFilteredDataset(context.Background(), &idDataset{ids: []string{"x"}}, func(ctx context.Context, index int64, s Sample) (bool, error) {
		return false, boom
	}); !errors.Is(err, boom) {
		t.Fatalf("predicate error = %v, want sentinel predikat", err)
	}
}

func TestMappedAndInterleaveRepeatDatasets(t *testing.T) {
	parent := &idDataset{ids: []string{"a", "b"}}
	var transformCalls atomic.Int32
	upper := TransformFunc(func(ctx context.Context, sample Sample) (Sample, error) {
		transformCalls.Add(1)
		value, _ := sample.Value("id")
		text, _ := value.(string)
		return NewSample(map[string]any{"id": strings.ToUpper(text)})
	})
	mapped, err := NewMappedDataset(parent, upper)
	if err != nil {
		t.Fatalf("NewMappedDataset: %v", err)
	}
	if transformCalls.Load() != 0 {
		t.Fatal("konstruktor map tidak boleh menjalankan transform (lazy)")
	}
	if got := collectIDs(t, mapped, 2); !equalStrings(got, []string{"A", "B"}) {
		t.Fatalf("mapped = %v, want [A B]", got)
	}
	if err := mapped.Close(); err != nil {
		t.Fatalf("mapped Close: %v", err)
	}
	if _, err := NewMappedDataset(parent, nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("transform nil = %v, want ErrInvalidArgument", err)
	}

	a := &idDataset{ids: []string{"A0", "A1", "A2"}}
	b := &idDataset{ids: []string{"B0"}}
	c := &idDataset{ids: []string{"C0", "C1"}}
	interleaved, err := NewInterleaveDataset([]Dataset{a, b, c})
	if err != nil {
		t.Fatalf("NewInterleaveDataset: %v", err)
	}
	want := []string{"A0", "B0", "C0", "A1", "C1", "A2"}
	if got := collectIDs(t, interleaved, 6); !equalStrings(got, want) {
		t.Fatalf("interleave = %v, want %v", got, want)
	}
	if err := interleaved.Close(); err != nil {
		t.Fatalf("interleave Close: %v", err)
	}

	repeatParent := &idDataset{ids: []string{"x", "y"}}
	repeated, err := NewRepeatedDataset(repeatParent, 3)
	if err != nil {
		t.Fatalf("NewRepeatedDataset: %v", err)
	}
	if repeated.Len() != 6 {
		t.Fatalf("Len repeat = %d, want 6", repeated.Len())
	}
	if got := collectIDs(t, repeated, 6); !equalStrings(got, []string{"x", "y", "x", "y", "x", "y"}) {
		t.Fatalf("repeat = %v", got)
	}
	if err := repeated.Close(); err != nil {
		t.Fatalf("repeat Close: %v", err)
	}
	if _, err := NewRepeatedDataset(repeatParent, 0); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("times 0 = %v, want ErrInvalidArgument", err)
	}
	big := &countingDataset{length: 1 << 62}
	if _, err := NewRepeatedDataset(big, 4); err == nil {
		t.Fatal("repeat overflow harus ditolak saat konstruksi")
	}
}

func TestDatasetIdentityDerivation(t *testing.T) {
	a := &idDataset{ids: []string{"a"}}
	b := &idDataset{ids: []string{"b"}}
	concat1, err := NewConcatDataset([]Dataset{a, b})
	if err != nil {
		t.Fatalf("NewConcatDataset: %v", err)
	}
	concat2, err := NewConcatDataset([]Dataset{a, b})
	if err != nil {
		t.Fatalf("NewConcatDataset kedua: %v", err)
	}
	concatReversed, err := NewConcatDataset([]Dataset{b, a})
	if err != nil {
		t.Fatalf("NewConcatDataset terbalik: %v", err)
	}
	id1 := DatasetIdentityOf(concat1)
	if !id1.Valid() || id1.Name != "concat" {
		t.Fatalf("identitas concat = %+v", id1)
	}
	if DatasetIdentityOf(concat2) != id1 {
		t.Fatal("identitas concat identik harus stabil antar konstruksi")
	}
	if DatasetIdentityOf(concatReversed) == id1 {
		t.Fatal("urutan anak berbeda harus menghasilkan identitas berbeda")
	}
	// Fallback untuk dataset tanpa identitas: berbasis tipe, tetap valid bentuknya.
	fallback := DatasetIdentityOf(a)
	if fallback.Name == "" || fallback.Version == "" {
		t.Fatalf("fallback identitas = %+v", fallback)
	}

	// Mapped dengan transform berversi vs tak berversi menghasilkan identitas berbeda.
	described, err := WithDescriptor(TransformFunc(func(ctx context.Context, s Sample) (Sample, error) { return s, nil }), TransformDescriptor{Name: "upper", Version: 2, Deterministic: true})
	if err != nil {
		t.Fatalf("WithDescriptor: %v", err)
	}
	mappedDescribed, err := NewMappedDataset(a, described)
	if err != nil {
		t.Fatalf("NewMappedDataset berdeskriptor: %v", err)
	}
	mappedPlain, err := NewMappedDataset(a, TransformFunc(func(ctx context.Context, s Sample) (Sample, error) { return s, nil }))
	if err != nil {
		t.Fatalf("NewMappedDataset polos: %v", err)
	}
	if DatasetIdentityOf(mappedDescribed) == DatasetIdentityOf(mappedPlain) {
		t.Fatal("transform berdeskriptor vs polos harus berbeda identitas")
	}
}

func TestSourceLengthSemantics(t *testing.T) {
	slice := NewSliceSource([]Sample{
		sampleWithFields(t, map[string]any{"id": "0"}),
		sampleWithFields(t, map[string]any{"id": "1"}),
	})
	length, known := SourceLength(slice)
	if !known || length != 2 {
		t.Fatalf("SourceLength slice awal = %d, %v", length, known)
	}
	if _, err := slice.Next(context.Background()); err != nil {
		t.Fatalf("Next slice: %v", err)
	}
	length, known = SourceLength(slice)
	if !known || length != 1 {
		t.Fatalf("SourceLength slice tersisa = %d, %v, want 1 remaining", length, known)
	}

	jsonl := NewJSONLSourceFromReader(strings.NewReader("{\"id\":1}\n"))
	defer jsonl.Close()
	if length, known := SourceLength(jsonl); known || length != 0 {
		t.Fatalf("SourceLength JSONL = %d, %v, want tidak diketahui", length, known)
	}
}
