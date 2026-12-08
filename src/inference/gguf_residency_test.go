package inference

import (
	"context"
	"os"
	"path/filepath"
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/interop"
)

func TestGGUFLoadUnloadReloadConcurrentInference(t *testing.T) {
	data := buildMinimalGGUF(t)
	dir := t.TempDir()
	path := filepath.Join(dir, "model.gguf")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}

	// Parse sekali untuk mendapatkan tensor infos/artifact metadata.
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
	if err := file.Close(); err != nil {
		t.Fatalf("Close file: %v", err)
	}
	art := &ModelArtifact{Format: ModelFormatGGUF, Path: path, TensorInfos: tensorInfos}

	for i := 0; i < 2; i++ { // load/unload/reload
		model, err := LoadGGUFModelReadOnly(context.Background(), art, path, interop.DefaultGGUFLimits(), LoadOptions{DType: "F32"}, true)
		if err != nil {
			t.Fatalf("LoadGGUFModelReadOnly iter %d: %v", i, err)
		}
		var wg sync.WaitGroup
		errCh := make(chan error, 4)
		for w := 0; w < 4; w++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				out, _, err := model.Forward(context.Background(), []int64{0, 1, 2}, nil)
				if err != nil {
					errCh <- err
					return
				}
				if out == nil {
					errCh <- os.ErrInvalid
				}
			}()
		}
		wg.Wait()
		close(errCh)
		for err := range errCh {
			t.Fatalf("concurrent forward iter %d: %v", i, err)
		}
		if err := model.Close(context.Background()); err != nil {
			t.Fatalf("Close iter %d: %v", i, err)
		}
	}
}

func TestGGUFUnloadKeepsRetainedStorageHandle(t *testing.T) {
	data := buildMinimalGGUF(t)
	dir := t.TempDir()
	path := filepath.Join(dir, "model.gguf")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
	file, residency, err := interop.ParseGGUFFileReadOnly(context.Background(), path, interop.DefaultGGUFLimits(), true)
	if err != nil {
		t.Fatalf("ParseGGUFFileReadOnly: %v", err)
	}
	h, err := residency.Acquire()
	if err != nil {
		t.Fatalf("Acquire: %v", err)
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
	art := &ModelArtifact{Format: ModelFormatGGUF, Path: path, TensorInfos: tensorInfos}
	loader, err := NewGGUFModelLoader(art, file, LoadOptions{DType: "F32"})
	if err != nil {
		t.Fatalf("NewGGUFModelLoader: %v", err)
	}
	model, err := loader.Load(context.Background())
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	m := model.(*ggufLoadedModel)
	m.residency = residency

	// Unload model (menutup file+residency base handle) saat handle aktif masih ada.
	if err := model.Close(context.Background()); err != nil {
		t.Fatalf("Close model: %v", err)
	}
	buf := make([]byte, 4)
	n, err := h.ReadAt(buf, 0)
	if err != nil || n != 4 {
		t.Fatalf("ReadAt retained handle after unload: n=%d err=%v", n, err)
	}
	if err := h.Release(); err != nil {
		t.Fatalf("Release retained handle: %v", err)
	}
}

func TestGGUFModelSessionActiveInferenceAndReload(t *testing.T) {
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
	art := &ModelArtifact{Format: ModelFormatGGUF, Path: path, TensorInfos: tensorInfos}

	for i := 0; i < 2; i++ {
		model, err := LoadGGUFModelReadOnly(context.Background(), art, path, interop.DefaultGGUFLimits(), LoadOptions{DType: "F32"}, true)
		if err != nil {
			t.Fatalf("load iter %d: %v", i, err)
		}
		sess, err := NewModelSession(model, 1)
		if err != nil {
			t.Fatalf("NewModelSession: %v", err)
		}
		if err := sess.SetInferFunc(func(ctx context.Context, input any) (any, error) {
			ids := input.([]int64)
			out, _, err := model.Forward(ctx, ids, nil)
			return out, err
		}); err != nil {
			t.Fatalf("SetInferFunc: %v", err)
		}
		if err := sess.Start(context.Background()); err != nil {
			t.Fatalf("Start: %v", err)
		}

		var wg sync.WaitGroup
		errCh := make(chan error, 4)
		for w := 0; w < 4; w++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				out, err := sess.Infer(context.Background(), []int64{0, 1, 2})
				if err != nil {
					errCh <- err
					return
				}
				if out == nil {
					errCh <- os.ErrInvalid
				}
			}()
		}
		wg.Wait()
		close(errCh)
		for err := range errCh {
			t.Fatalf("infer iter %d: %v", i, err)
		}
		if err := sess.Close(); err != nil {
			t.Fatalf("session close: %v", err)
		}
		if err := model.Close(context.Background()); err != nil {
			t.Fatalf("model close: %v", err)
		}
	}
}

// TestGGUFLoadUnloadParallelInferenceStress adalah stress test terbatas
// (skala CI) untuk siklus load/unload GGUF berulang dengan inferensi paralel.
func TestGGUFLoadUnloadParallelInferenceStress(t *testing.T) {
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
	art := &ModelArtifact{Format: ModelFormatGGUF, Path: path, TensorInfos: tensorInfos}

	const iterations = 12
	const workers = 4
	const callsPerWorker = 5

	for iter := 0; iter < iterations; iter++ {
		model, err := LoadGGUFModelReadOnly(context.Background(), art, path, interop.DefaultGGUFLimits(), LoadOptions{DType: "F32"}, true)
		if err != nil {
			t.Fatalf("iter %d load: %v", iter, err)
		}
		sess, err := NewModelSession(model, 1)
		if err != nil {
			t.Fatalf("iter %d NewModelSession: %v", iter, err)
		}
		if err := sess.SetInferFunc(func(ctx context.Context, input any) (any, error) {
			ids := input.([]int64)
			out, _, err := model.Forward(ctx, ids, nil)
			return out, err
		}); err != nil {
			t.Fatalf("iter %d SetInferFunc: %v", iter, err)
		}
		if err := sess.Start(context.Background()); err != nil {
			t.Fatalf("iter %d Start: %v", iter, err)
		}

		var wg sync.WaitGroup
		errCh := make(chan error, workers)
		for w := 0; w < workers; w++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for c := 0; c < callsPerWorker; c++ {
					out, err := sess.Infer(context.Background(), []int64{0, 1, 2})
					if err != nil {
						errCh <- err
						return
					}
					if out == nil {
						errCh <- os.ErrInvalid
						return
					}
					if closer, ok := out.(interface{ Close() error }); ok {
						if err := closer.Close(); err != nil {
							errCh <- err
							return
						}
					}
				}
			}()
		}
		wg.Wait()
		close(errCh)
		for err := range errCh {
			t.Fatalf("iter %d infer: %v", iter, err)
		}
		if err := sess.Close(); err != nil {
			t.Fatalf("iter %d session close: %v", iter, err)
		}
		if err := model.Close(context.Background()); err != nil {
			t.Fatalf("iter %d model close: %v", iter, err)
		}
	}
}

func TestGGUFModelCloseRejectedWhileSessionActive(t *testing.T) {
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
	art := &ModelArtifact{Format: ModelFormatGGUF, Path: path, TensorInfos: tensorInfos}
	model, err := LoadGGUFModelReadOnly(context.Background(), art, path, interop.DefaultGGUFLimits(), LoadOptions{DType: "F32", Materialization: MaterializeLazy}, true)
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	sess, err := NewModelSession(model, 1)
	if err != nil {
		t.Fatalf("NewModelSession: %v", err)
	}
	if err := sess.SetInferFunc(func(ctx context.Context, input any) (any, error) {
		ids := input.([]int64)
		out, _, err := model.Forward(ctx, ids, nil)
		return out, err
	}); err != nil {
		t.Fatalf("SetInferFunc: %v", err)
	}
	if err := sess.Start(context.Background()); err != nil {
		t.Fatalf("Start: %v", err)
	}
	if err := model.Close(context.Background()); err == nil {
		t.Fatal("expected model close to fail while session active")
	}
	if _, err := sess.Infer(context.Background(), []int64{0, 1, 2}); err != nil {
		t.Fatalf("Infer: %v", err)
	}
	if err := sess.Close(); err != nil {
		t.Fatalf("session close: %v", err)
	}
	if err := model.Close(context.Background()); err != nil {
		t.Fatalf("model close after session close: %v", err)
	}
}
func TestGGUFSourceMappedPackedBytesView(t *testing.T) {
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
	defer file.Close()
	info, ok := file.Tensor("blk.0.attn_q.weight")
	if !ok {
		t.Fatal("tensor missing")
	}
	view, mapped, err := file.MappedTensorBytes("blk.0.attn_q.weight")
	if err != nil {
		t.Fatalf("MappedTensorBytes: %v", err)
	}
	if !mapped {
		t.Skip("mmap view not available on this platform/source")
	}
	if int64(len(view)) != info.ByteSize {
		t.Fatalf("len=%d want=%d", len(view), info.ByteSize)
	}
	copied, err := file.TensorBytes("blk.0.attn_q.weight")
	if err != nil {
		t.Fatalf("TensorBytes: %v", err)
	}
	if string(view) != string(copied) {
		t.Fatal("mapped view differs from copied bytes")
	}
}
