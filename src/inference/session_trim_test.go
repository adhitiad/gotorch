package inference

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

// fakeTensorSource adalah TensorSource minimal untuk tes cache.
type fakeTensorSource struct {
	name string
	dims []int64
}

func (f fakeTensorSource) Name() string      { return f.name }
func (f fakeTensorSource) Shape() []int64    { return f.dims }
func (f fakeTensorSource) DType() string     { return "F32" }
func (f fakeTensorSource) QuantType() string { return "none" }
func (f fakeTensorSource) Materialize(context.Context) (*tensor.Tensor, error) {
	numel := int64(1)
	for _, d := range f.dims {
		numel *= d
	}
	values := make([]float32, numel)
	for i := range values {
		values[i] = float32(i)
	}
	return tensor.From(values, f.dims...)
}

// TestReleaseSessionTrimsOnlyIdleMaterialization membuktikan R3 (T49.11):
// pelepasan sesi terakhir memicu Trim, tetapi entry yang masih aktif (dipakai
// KV sesi berjalan) tidak pernah dievict; hanya entry idle yang dibuang.
func TestReleaseSessionTrimsOnlyIdleMaterialization(t *testing.T) {
	cache, err := NewTensorMaterializationCacheWithConfig(TensorMaterializationCacheConfig{MaxIdleBytes: 1 << 20})
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	src := fakeTensorSource{name: "w", dims: []int64{4}}
	if _, err := cache.Acquire(ctx, src); err != nil {
		t.Fatal(err)
	}
	model := &ggufLoadedModel{matCache: cache, activeSessions: 2}

	// Sesi belum nol: tidak ada Trim, entry tetap.
	if err := cache.Release("w"); err != nil {
		t.Fatal(err)
	}
	if err := model.ReleaseSession(); err != nil {
		t.Fatal(err)
	}
	cache.mu.Lock()
	_, survived := cache.items["w"]
	cache.mu.Unlock()
	if !survived {
		t.Fatal("idle entry trimmed before the last session ended")
	}

	// Entry aktif kembali dipin sesi; Trim saat sesi terakhir tidak boleh
	// mengevict entry aktif.
	if _, err := cache.Acquire(ctx, src); err != nil {
		t.Fatal(err)
	}
	if err := model.ReleaseSession(); err != nil {
		t.Fatal(err)
	}
	cache.mu.Lock()
	_, active := cache.items["w"]
	cache.mu.Unlock()
	if !active {
		t.Fatal("active entry was evicted by session-release Trim")
	}

	// Setelah pemakaian dilepas (idle), sesi berikutnya memangkasnya.
	if err := cache.Release("w"); err != nil {
		t.Fatal(err)
	}
	model.activeSessions = 1
	if err := model.ReleaseSession(); err != nil {
		t.Fatal(err)
	}
	cache.mu.Lock()
	_, still := cache.items["w"]
	cache.mu.Unlock()
	if still {
		t.Fatal("idle entry survived the last session's Trim")
	}

	// Underflow tetap ditolak.
	if err := model.ReleaseSession(); err == nil {
		t.Fatal("release below zero should be rejected")
	}
}
