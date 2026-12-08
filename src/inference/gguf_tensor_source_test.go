package inference

import (
	"context"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"

	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/memory"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestTensorMaterializationCacheRefcount(t *testing.T) {
	data := buildMinimalGGUF(t)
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

	info, ok := file.Tensor("token_embd.weight")
	if !ok {
		t.Fatal("missing tensor")
	}
	dims := make([]int64, len(info.Dimensions))
	for i, d := range info.Dimensions {
		dims[i] = int64(d)
	}
	src, err := NewGGUFTensorSource(file, TensorInfo{Name: info.Name, DType: "F32", Dimensions: dims, QuantType: "none"})
	if err != nil {
		t.Fatal(err)
	}
	if src.Name() != "token_embd.weight" || src.QuantType() != "none" {
		t.Fatalf("metadata mismatch")
	}

	cache := NewTensorMaterializationCache()
	v1, err := cache.Acquire(context.Background(), src)
	if err != nil {
		t.Fatal(err)
	}
	v2, err := cache.Acquire(context.Background(), src)
	if err != nil {
		t.Fatal(err)
	}
	if v1 == nil || v2 == nil || cache.Len() != 1 {
		t.Fatalf("unexpected cache state len=%d", cache.Len())
	}
	if err := cache.Release(src.Name()); err != nil {
		t.Fatal(err)
	}
	if cache.Len() != 1 {
		t.Fatalf("cache len after first release=%d", cache.Len())
	}
	if err := cache.Release(src.Name()); err != nil {
		t.Fatal(err)
	}
	if cache.Len() != 0 {
		t.Fatalf("cache len after final release=%d", cache.Len())
	}
}

func TestGGUFTensorSourcePackedDot(t *testing.T) {
	data := buildMinimalGGUF(t)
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
	info, ok := file.Tensor("token_embd.weight")
	if !ok {
		t.Fatal("missing tensor")
	}
	dims := make([]int64, len(info.Dimensions))
	for i, d := range info.Dimensions {
		dims[i] = int64(d)
	}
	src, err := NewGGUFTensorSource(file, TensorInfo{Name: info.Name, DType: "F32", Dimensions: dims, QuantType: "none"})
	if err != nil {
		t.Fatal(err)
	}
	values, err := file.TensorFloat32("token_embd.weight")
	if err != nil {
		t.Fatal(err)
	}
	input := make([]float32, len(values))
	for i := range input {
		input[i] = float32(i + 1)
	}
	var want float64
	for i, v := range values {
		want += float64(input[i]) * float64(v)
	}
	got, usedPacked, err := src.DotPackedFloat32(context.Background(), input)
	if err != nil {
		t.Fatalf("DotPackedFloat32: %v", err)
	}
	if !usedPacked {
		t.Fatalf("expected packed path used")
	}
	if got != want {
		t.Fatalf("dot mismatch got=%v want=%v", got, want)
	}
}

func q4BlockBytes(scaleBits uint16, firstByte byte) []byte {
	block := make([]byte, 0, 18)
	var scaleBuf [2]byte
	binary.LittleEndian.PutUint16(scaleBuf[:], scaleBits)
	block = append(block, scaleBuf[:]...)
	block = append(block, firstByte)
	for i := 0; i < 15; i++ {
		block = append(block, 0x88) // kedua nibble 8 -> nilai 0 pada skala berapa pun
	}
	return block
}

func TestGGUFTensorSourcePackedMatVecQ4(t *testing.T) {
	// Tensor rank-2 Q4_0: dims GGUF [in=32, out=2], satu blok Q4_0 per baris.
	payload := append(q4BlockBytes(0x4000, 0x21), q4BlockBytes(0x3c00, 0x11)...)
	builder := newGGUFBuilder()
	builder.addTensor("w.q4", []uint64{32, 2}, interop.GGMLTypeQ4_0, payload)
	builder.addTensor("v.q4", []uint64{32}, interop.GGMLTypeQ4_0, q4BlockBytes(0x4000, 0x21))
	data := builder.build()

	dir := t.TempDir()
	path := filepath.Join(dir, "packed.gguf")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	file, err := interop.ParseGGUFFile(path, interop.DefaultGGUFLimits())
	if err != nil {
		t.Fatalf("ParseGGUFFile: %v", err)
	}
	defer file.Close()

	info, ok := file.Tensor("w.q4")
	if !ok {
		t.Fatal("tensor w.q4 tidak ditemukan")
	}
	dims := make([]int64, len(info.Dimensions))
	for i, d := range info.Dimensions {
		dims[i] = int64(d)
	}
	src, err := NewGGUFTensorSource(file, TensorInfo{Name: info.Name, DType: "Q4_0", Dimensions: dims, QuantType: "ggml_q4_0"})
	if err != nil {
		t.Fatal(err)
	}

	input := make([]float32, 32)
	for i := range input {
		input[i] = float32(i%5 - 2)
	}
	got, usedPacked, err := src.MatVecPackedFloat32(context.Background(), input)
	if err != nil {
		t.Fatalf("MatVecPackedFloat32: %v", err)
	}
	if !usedPacked {
		t.Fatal("expected packed path used")
	}

	// Referensi: dekuantisasi penuh hanya di test untuk verifikasi numerik.
	values, err := file.TensorFloat32("w.q4")
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 {
		t.Fatalf("output len=%d want 2", len(got))
	}
	for row := 0; row < 2; row++ {
		var want float64
		for i := 0; i < 32; i++ {
			want += float64(input[i]) * float64(values[row*32+i])
		}
		if diff := math.Abs(float64(got[row]) - want); diff > 1e-4 {
			t.Fatalf("row %d got=%v want=%v diff=%v", row, got[row], want, diff)
		}
	}

	// Fallback eksplisit: rank-1 dan ukuran input salah harus melaporkan
	// usedPacked=false beserta error, bukan diam-diam materialisasi.
	rank1Info, ok := file.Tensor("v.q4")
	if !ok {
		t.Fatal("tensor v.q4 tidak ditemukan")
	}
	rank1Dims := []int64{int64(rank1Info.Dimensions[0])}
	rank1Src, err := NewGGUFTensorSource(file, TensorInfo{Name: rank1Info.Name, DType: "Q4_0", Dimensions: rank1Dims, QuantType: "ggml_q4_0"})
	if err != nil {
		t.Fatal(err)
	}
	if _, used, err := rank1Src.MatVecPackedFloat32(context.Background(), input); used || err == nil {
		t.Fatalf("rank-1 matvec used=%v err=%v, want false+error", used, err)
	}
	if _, used, err := src.MatVecPackedFloat32(context.Background(), input[:3]); used || err == nil {
		t.Fatalf("shape mismatch matvec used=%v err=%v, want false+error", used, err)
	}
}

func TestTensorMaterializationCacheBudgetRetentionAndSessionPin(t *testing.T) {
	ctx := context.Background()
	budget, err := memory.NewBudget(memory.BudgetConfig{Limits: memory.BudgetLimits{CacheBytes: 16}})
	if err != nil {
		t.Fatal(err)
	}
	cache, err := NewTensorMaterializationCacheWithConfig(TensorMaterializationCacheConfig{
		MaxIdleBytes: 64, Budget: budget, BudgetCategory: memory.MemoryCache,
	})
	if err != nil {
		t.Fatal(err)
	}
	a := &countingTensorSource{name: "a", shape: []int64{4}} // 16 byte
	b := &countingTensorSource{name: "b", shape: []int64{4}}

	mustAcquire := func(src TensorSource) {
		t.Helper()
		if _, err := cache.Acquire(ctx, src); err != nil {
			t.Fatalf("Acquire %s: %v", src.Name(), err)
		}
	}
	mustRelease := func(name string) {
		t.Helper()
		if err := cache.Release(name); err != nil {
			t.Fatalf("Release %s: %v", name, err)
		}
	}

	// a menjadi idle dan ditahan: budget cache terreservasi 16.
	mustAcquire(a)
	mustRelease("a")
	if got := budget.Stats().Usage.CacheBytes; got != 16 {
		t.Fatalf("cache usage=%d want 16 (retensi idle a)", got)
	}
	// b tidak dapat ditahan dalam budget yang sama: ditutup, bukan idle.
	mustAcquire(b)
	mustRelease("b")
	if cache.Len() != 1 || cache.IdleBytes() != 16 {
		t.Fatalf("len=%d idle=%d want 1/16 (hanya a)", cache.Len(), cache.IdleBytes())
	}
	if budget.Stats().Usage.CacheBytes != 16 {
		t.Fatalf("usage=%d want 16", budget.Stats().Usage.CacheBytes)
	}
	// Pin sesi pada a: Trim tidak boleh meng-evict entry aktif.
	mustAcquire(a)
	if a.Calls() != 1 {
		t.Fatalf("a calls=%d want 1 (idle dipakai ulang, reservasi idle dilepas)", a.Calls())
	}
	cache.Trim()
	if cache.Len() != 1 {
		t.Fatalf("len setelah Trim saat a ter-pin=%d want 1 (aktif selamat)", cache.Len())
	}
	mustRelease("a")
	if budget.Stats().Usage.CacheBytes != 16 {
		t.Fatalf("usage setelah release ulang=%d want 16 (idle lagi)", budget.Stats().Usage.CacheBytes)
	}
	cache.Trim()
	if cache.Len() != 0 || budget.Stats().Usage.CacheBytes != 0 {
		t.Fatalf("setelah Trim final len=%d usage=%d want 0/0", cache.Len(), budget.Stats().Usage.CacheBytes)
	}
}

// countingTensorSource menghitung panggilan Materialize untuk membuktikan
// kapan materialisasi benar-benar terjadi (cache hit tidak mematerialisasi).
type countingTensorSource struct {
	name  string
	shape []int64
	calls int64
}

func (s *countingTensorSource) Name() string      { return s.name }
func (s *countingTensorSource) Shape() []int64    { return append([]int64(nil), s.shape...) }
func (s *countingTensorSource) DType() string     { return "F32" }
func (s *countingTensorSource) QuantType() string { return "none" }

func (s *countingTensorSource) Materialize(_ context.Context) (*tensor.Tensor, error) {
	atomic.AddInt64(&s.calls, 1)
	n := 1
	for _, d := range s.shape {
		n *= int(d)
	}
	return tensor.From(make([]float32, n), s.shape...)
}

func (s *countingTensorSource) Calls() int64 { return atomic.LoadInt64(&s.calls) }

func TestTensorMaterializationCacheEvictsIdleLRU(t *testing.T) {
	cache, err := NewTensorMaterializationCacheWithConfig(TensorMaterializationCacheConfig{MaxIdleBytes: 16})
	if err != nil {
		t.Fatal(err)
	}
	a := &countingTensorSource{name: "a", shape: []int64{4}} // 16 byte
	b := &countingTensorSource{name: "b", shape: []int64{4}}

	mustAcquire := func(src TensorSource) {
		t.Helper()
		if _, err := cache.Acquire(context.Background(), src); err != nil {
			t.Fatalf("Acquire %s: %v", src.Name(), err)
		}
	}
	mustRelease := func(name string) {
		t.Helper()
		if err := cache.Release(name); err != nil {
			t.Fatalf("Release %s: %v", name, err)
		}
	}

	mustAcquire(a)
	mustAcquire(a)
	if a.Calls() != 1 {
		t.Fatalf("materialisasi a=%d want 1 (cache hit aktif)", a.Calls())
	}
	mustRelease("a")
	mustRelease("a") // refcount nol -> idle ditahan, bukan ditutup
	if cache.Len() != 1 || cache.IdleBytes() != 16 {
		t.Fatalf("setelah idle len=%d idleBytes=%d want 1/16", cache.Len(), cache.IdleBytes())
	}

	mustAcquire(a) // pakai ulang entry idle
	if a.Calls() != 1 {
		t.Fatalf("materialisasi a=%d want 1 (idle dipakai ulang)", a.Calls())
	}
	mustRelease("a")

	mustAcquire(b)
	mustRelease("b") // idle a+b = 32 > 16 -> evict idle terlama (a)
	if b.Calls() != 1 {
		t.Fatalf("materialisasi b=%d want 1", b.Calls())
	}
	if cache.Len() != 1 || cache.IdleBytes() != 16 {
		t.Fatalf("setelah eviksi a len=%d idleBytes=%d want 1/16 (hanya b)", cache.Len(), cache.IdleBytes())
	}

	mustAcquire(a) // a sudah di-evict -> materialisasi ulang
	if a.Calls() != 2 {
		t.Fatalf("materialisasi a=%d want 2 setelah eviksi", a.Calls())
	}
	mustRelease("a") // idle b+a > 16 -> evict b
	if cache.Len() != 1 {
		t.Fatalf("setelah eviksi b len=%d want 1 (hanya a)", cache.Len())
	}

	cache.Trim()
	if cache.Len() != 0 || cache.IdleBytes() != 0 {
		t.Fatalf("setelah Trim len=%d idleBytes=%d want 0/0", cache.Len(), cache.IdleBytes())
	}
}

func TestTensorMaterializationCacheNeverEvictsActiveEntry(t *testing.T) {
	cache, err := NewTensorMaterializationCacheWithConfig(TensorMaterializationCacheConfig{MaxIdleBytes: 32})
	if err != nil {
		t.Fatal(err)
	}
	a := &countingTensorSource{name: "a", shape: []int64{4}} // 16 byte, tetap aktif
	b := &countingTensorSource{name: "b", shape: []int64{8}} // 32 byte
	c := &countingTensorSource{name: "c", shape: []int64{8}} // 32 byte

	mustAcquire := func(src TensorSource) {
		t.Helper()
		if _, err := cache.Acquire(context.Background(), src); err != nil {
			t.Fatalf("Acquire %s: %v", src.Name(), err)
		}
	}
	mustRelease := func(name string) {
		t.Helper()
		if err := cache.Release(name); err != nil {
			t.Fatalf("Release %s: %v", name, err)
		}
	}

	mustAcquire(a) // aktif sepanjang tekanan idle di bawah
	mustAcquire(b)
	mustRelease("b") // idle b = 32 byte (penuh), a aktif tidak disentuh
	if cache.Len() != 2 {
		t.Fatalf("len=%d want 2 (a aktif + b idle)", cache.Len())
	}
	mustAcquire(c)
	mustRelease("c") // idle b+c = 64 > 32 -> evict b (idle terlama), a tetap aktif
	if cache.Len() != 2 || cache.IdleBytes() != 32 {
		t.Fatalf("len=%d idleBytes=%d want 2/32 (a aktif + c idle)", cache.Len(), cache.IdleBytes())
	}

	mustAcquire(a) // bukti a tidak pernah di-evict: masih cache hit
	if a.Calls() != 1 {
		t.Fatalf("materialisasi a=%d want 1 (entry aktif selamat dari eviction)", a.Calls())
	}
	mustRelease("a")
	mustRelease("a") // sekarang idle: evict c yang terlama
	if cache.Len() != 1 || cache.IdleBytes() != 16 {
		t.Fatalf("len=%d idleBytes=%d want 1/16 (hanya a idle)", cache.Len(), cache.IdleBytes())
	}
}
