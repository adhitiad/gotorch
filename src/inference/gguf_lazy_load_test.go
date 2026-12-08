package inference

import (
	"context"
	"os"
	"path/filepath"
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

func writeMinimalGGUFForLazyTest(t testing.TB) (*ModelArtifact, string) {
	t.Helper()
	data := buildMinimalGGUF(t)
	dir := t.TempDir()
	path := filepath.Join(dir, "model.gguf")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
	file, err := interop.ParseGGUFFile(path, interop.DefaultGGUFLimits())
	if err != nil {
		t.Fatalf("ParseGGUFFile: %v", err)
	}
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
	_ = file.Close()
	return &ModelArtifact{Format: ModelFormatGGUF, Path: path, TensorInfos: tensorInfos}, path
}

func forwardValues(t *testing.T, m LoadedModel) []float32 {
	t.Helper()
	outRaw, _, err := m.Forward(context.Background(), []int64{0, 1, 2}, nil)
	if err != nil {
		t.Fatalf("Forward: %v", err)
	}
	out, ok := outRaw.(*tensor.Tensor)
	if !ok {
		t.Fatalf("Forward output type %T, want *tensor.Tensor", outRaw)
	}
	defer out.Close()
	values, err := tensor.Read[float32](out)
	if err != nil {
		t.Fatalf("Read output: %v", err)
	}
	return values
}

func TestGGUFLoadLazyDefersMaterializationUntilForward(t *testing.T) {
	art, path := writeMinimalGGUFForLazyTest(t)

	eager, err := LoadGGUFModelReadOnly(context.Background(), art, path, interop.DefaultGGUFLimits(), LoadOptions{DType: "F32"}, true)
	if err != nil {
		t.Fatalf("eager load: %v", err)
	}
	defer eager.Close(context.Background())

	lazy, err := LoadGGUFModelReadOnly(context.Background(), art, path, interop.DefaultGGUFLimits(), LoadOptions{DType: "F32", Materialization: MaterializeLazy}, true)
	if err != nil {
		t.Fatalf("lazy load: %v", err)
	}
	defer lazy.Close(context.Background())

	lm := lazy.(*ggufLoadedModel)
	if !lm.bound {
		t.Fatal("lazy F32 harus terikat via lazy storage attach saat load")
	}
	if lm.matCache.Len() != 0 {
		t.Fatalf("lazy load mematerialisasi %d tensor di cache, want 0", lm.matCache.Len())
	}
	// Bukti inti lazy storage: tidak ada parameter yang termaterialisasi
	// sebelum akses baca pertama dari forward.
	assertParamsMaterialized(t, lm, false)

	want := forwardValues(t, eager)

	// Forward pertama konkuren: bind lazy harus terjadi tepat sekali dan
	// semua panggilan menghasilkan output yang sama dengan eager.
	const concurrent = 4
	type result struct {
		out *tensor.Tensor
		err error
	}
	results := make(chan result, concurrent)
	var wg sync.WaitGroup
	for i := 0; i < concurrent; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			outRaw, _, err := lazy.Forward(context.Background(), []int64{0, 1, 2}, nil)
			if err != nil {
				results <- result{err: err}
				return
			}
			out, ok := outRaw.(*tensor.Tensor)
			if !ok {
				results <- result{err: os.ErrInvalid}
				return
			}
			results <- result{out: out}
		}()
	}
	wg.Wait()
	close(results)
	for r := range results {
		if r.err != nil {
			t.Fatalf("concurrent lazy Forward: %v", r.err)
		}
		got, err := tensor.Read[float32](r.out)
		_ = r.out.Close()
		if err != nil {
			t.Fatalf("Read output: %v", err)
		}
		if len(got) != len(want) {
			t.Fatalf("output len got=%d want=%d", len(got), len(want))
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("output[%d] got=%v want=%v", i, got[i], want[i])
			}
		}
	}
	if !lm.bound {
		t.Fatal("lazy model belum terikat setelah Forward pertama")
	}
	if lm.matCache.Len() != 0 {
		t.Fatalf("cache setelah bind berisi %d entry, want 0", lm.matCache.Len())
	}
	// Setelah forward pertama, semua parameter lazy termaterialisasi.
	assertParamsMaterialized(t, lm, true)
}

func assertParamsMaterialized(t *testing.T, m *ggufLoadedModel, want bool) {
	t.Helper()
	params := m.model.Parameters()
	if len(params) == 0 {
		t.Fatal("model tidak memiliki parameter")
	}
	for _, named := range params {
		st, _, err := named.Parameter.Value().Storage()
		if err != nil {
			t.Fatalf("Storage %q: %v", named.Name, err)
		}
		got, err := storage.LazyMaterialized(st)
		if err != nil {
			t.Fatalf("parameter %q bukan lazy storage: %v", named.Name, err)
		}
		if got != want {
			t.Fatalf("parameter %q materialized=%v want %v", named.Name, got, want)
		}
	}
}

func TestGGUFLoadLazyPrefetchSequentialMaterializesAtLoad(t *testing.T) {
	art, path := writeMinimalGGUFForLazyTest(t)

	model, err := LoadGGUFModelReadOnly(context.Background(), art, path, interop.DefaultGGUFLimits(), LoadOptions{DType: "F32", Materialization: MaterializeLazy, Prefetch: PrefetchSequential}, true)
	if err != nil {
		t.Fatalf("lazy+prefetch load: %v", err)
	}
	defer model.Close(context.Background())

	pm := model.(*ggufLoadedModel)
	if !pm.bound {
		t.Fatal("lazy+prefetch model harus terikat via lazy storage")
	}
	// Prefetch sekuensial menyentuh setiap parameter saat load, sehingga
	// semuanya sudah termaterialisasi sebelum Forward pertama.
	assertParamsMaterialized(t, pm, true)
	if pm.matCache.Len() != 0 {
		t.Fatalf("cache berisi %d entry, want 0 (jalur lazy storage tidak memakai cache)", pm.matCache.Len())
	}

	_ = forwardValues(t, model)
	assertParamsMaterialized(t, pm, true)
}

// TestGGUFLoadLazyParamsAreReadOnly membuktikan kontrak interaksi mapped
// weights: parameter lazy tidak dapat ditulis (storage baca-saja), sama
// seperti parameter berbasis mmap.
func TestGGUFLoadLazyParamsAreReadOnly(t *testing.T) {
	art, path := writeMinimalGGUFForLazyTest(t)
	lazy, err := LoadGGUFModelReadOnly(context.Background(), art, path, interop.DefaultGGUFLimits(), LoadOptions{DType: "F32", Materialization: MaterializeLazy}, true)
	if err != nil {
		t.Fatalf("lazy load: %v", err)
	}
	defer lazy.Close(context.Background())

	lm := lazy.(*ggufLoadedModel)
	checked := 0
	for _, named := range lm.model.Parameters() {
		target := named.Parameter.Value()
		meta, err := target.Metadata()
		if err != nil {
			t.Fatal(err)
		}
		numel, err := meta.Numel()
		if err != nil {
			t.Fatal(err)
		}
		if err := tensor.Write(target, make([]float32, numel)); err == nil {
			t.Fatalf("parameter %q dapat ditulis, want read-only lazy storage", named.Name)
		}
		checked++
	}
	if checked == 0 {
		t.Fatal("model tidak memiliki parameter untuk diperiksa")
	}
}
