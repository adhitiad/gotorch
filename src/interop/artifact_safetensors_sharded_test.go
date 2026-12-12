package interop

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

const (
	shardedFile1 = "model-00001-of-00002.safetensors"
	shardedFile2 = "model-00002-of-00002.safetensors"
)

// writeShardedSafetensorsFixture menulis checkpoint dua shard plus
// safetensors.index.json yang otoritatif (TASK_32 ResolveCheckpointIndex).
func writeShardedSafetensorsFixture(t *testing.T, dir string, duplicateInSecond bool) {
	t.Helper()
	a := mustTensor(t, []float32{1, 2, 3, 4}, 2, 2)
	defer a.Close()
	b := mustTensor(t, []float32{5, 6}, 2)
	defer b.Close()
	c := mustTensor(t, []int32{7, 8, 9}, 3)
	defer c.Close()
	if err := WriteSafetensorsFile(filepath.Join(dir, shardedFile1), []SafetensorsWriteEntry{
		{Name: "a.weight", Tensor: a},
		{Name: "b.weight", Tensor: b},
	}, nil, DefaultSafetensorsLimits()); err != nil {
		t.Fatal(err)
	}
	second := []SafetensorsWriteEntry{{Name: "c.weight", Tensor: c}}
	if duplicateInSecond {
		second = append(second, SafetensorsWriteEntry{Name: "a.weight", Tensor: a})
	}
	if err := WriteSafetensorsFile(filepath.Join(dir, shardedFile2), second, nil, DefaultSafetensorsLimits()); err != nil {
		t.Fatal(err)
	}
	index := fmt.Sprintf(`{"metadata":{"total_size":%d},"weight_map":{"a.weight":%q,"b.weight":%q,"c.weight":%q}}`,
		16+8+12, shardedFile1, shardedFile1, shardedFile2)
	if err := os.WriteFile(filepath.Join(dir, SafetensorsIndexFileName), []byte(index), 0o600); err != nil {
		t.Fatal(err)
	}
}

func TestSafetensorsArtifactAdapterShardedDirectoryLifecycle(t *testing.T) {
	dir := t.TempDir()
	writeShardedSafetensorsFixture(t, dir, false)
	registry, err := NewDefaultArtifactAdapterRegistry()
	if err != nil {
		t.Fatal(err)
	}
	limits := DefaultArtifactContractLimits()
	insp, err := InspectArtifact(context.Background(), registry, ArtifactLocator{Path: dir}, limits)
	if err != nil {
		t.Fatalf("InspectArtifact(directory): %v", err)
	}
	if insp.Detection.Format != ArtifactFormatSafetensors || insp.Detection.Version != 1 {
		t.Fatalf("detection = %+v, want safetensors v1", insp.Detection)
	}
	if insp.TensorManifest == nil || len(insp.TensorManifest.Tensors) != 3 || len(insp.TensorManifest.Files) != 2 {
		t.Fatalf("tensor manifest = %+v", insp.TensorManifest)
	}
	wantNames := []string{"a.weight", "b.weight", "c.weight"}
	wantFiles := []string{shardedFile1, shardedFile1, shardedFile2}
	for i := range wantNames {
		if insp.TensorManifest.Tensors[i].Name != wantNames[i] || insp.TensorManifest.Tensors[i].File != wantFiles[i] {
			t.Fatalf("tensor[%d] = %s in %s, want %s in %s (deterministic order)", i, insp.TensorManifest.Tensors[i].Name, insp.TensorManifest.Tensors[i].File, wantNames[i], wantFiles[i])
		}
	}
	if insp.Capabilities.LoadingMode != ArtifactLoadingOnDemand {
		t.Fatalf("loading mode = %q, want on-demand", insp.Capabilities.LoadingMode)
	}

	for cycle := 0; cycle < 2; cycle++ {
		handle, err := OpenArtifact(context.Background(), registry, ArtifactLocator{Path: dir}, limits)
		if err != nil {
			t.Fatalf("cycle %d OpenArtifact(directory): %v", cycle, err)
		}
		storageHandle := handle.(StorageArtifactHandle)
		gotA, err := storageHandle.ReadTensor(context.Background(), "a.weight")
		if err != nil {
			t.Fatal(err)
		}
		gotC, err := storageHandle.ReadTensor(context.Background(), "c.weight")
		if err != nil {
			t.Fatal(err)
		}
		// Baca konkuren dari kedua shard.
		errCh := make(chan error, 4)
		var wg sync.WaitGroup
		for i := 0; i < 4; i++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				v, err := storageHandle.ReadTensor(context.Background(), "b.weight")
				if err != nil {
					errCh <- err
					return
				}
				_ = v.Close()
			}()
		}
		wg.Wait()
		close(errCh)
		for err := range errCh {
			t.Fatalf("cycle %d concurrent read: %v", cycle, err)
		}
		cValues, err := tensor.Read[int32](gotC)
		if err != nil {
			t.Fatal(err)
		}
		if cValues[0] != 7 || cValues[2] != 9 {
			t.Fatalf("c values = %v, want [7 8 9] from shard 2", cValues)
		}
		_ = gotC.Close()
		if err := handle.Close(); err != nil {
			t.Fatal(err)
		}
		if err := handle.Close(); err != nil {
			t.Fatal(err)
		}
		// Tensor owned dari shard 1 tetap sah setelah handle ditutup.
		aValues, err := tensor.Read[float32](gotA)
		if err != nil {
			t.Fatal(err)
		}
		if aValues[3] != 4 {
			t.Fatalf("retained a values = %v, want ending 4", aValues)
		}
		_ = gotA.Close()
	}

	// Locator berkas indeks langsung juga diterima (dengan override
	// eksplisit, karena JSON indeks generik bukan bukti konten).
	indexPath := filepath.Join(dir, SafetensorsIndexFileName)
	indexHandle, err := OpenArtifact(context.Background(), registry, ArtifactLocator{Path: indexPath, FormatOverride: ArtifactFormatSafetensors}, limits)
	if err != nil {
		t.Fatalf("OpenArtifact(index file): %v", err)
	}
	defer indexHandle.Close()
	gotB, err := indexHandle.(StorageArtifactHandle).ReadTensor(context.Background(), "b.weight")
	if err != nil {
		t.Fatal(err)
	}
	defer gotB.Close()
	bValues, err := tensor.Read[float32](gotB)
	if err != nil {
		t.Fatal(err)
	}
	if bValues[0] != 5 || bValues[1] != 6 {
		t.Fatalf("b values = %v, want [5 6]", bValues)
	}
}

// Regresi A4: symlink shard yang menunjuk keluar direktori checkpoint
// wajib ditolak resolver dan loader, walau nama shard-nya polos dan
// kontennya cocok dengan indeks.
func TestShardedCheckpointRejectsEscapingSymlink(t *testing.T) {
	dir := t.TempDir()
	writeShardedSafetensorsFixture(t, dir, false)
	outsideDir := t.TempDir()
	shard2Path := filepath.Join(dir, shardedFile2)
	content, err := os.ReadFile(shard2Path)
	if err != nil {
		t.Fatal(err)
	}
	outsidePath := filepath.Join(outsideDir, "escaped.safetensors")
	if err := os.WriteFile(outsidePath, content, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(shard2Path); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outsidePath, shard2Path); err != nil {
		t.Skipf("symlink tidak dapat dibuat di platform ini: %v", err)
	}
	adapter, err := NewDefaultSafetensorsArtifactAdapter()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := adapter.Inspect(context.Background(), ArtifactLocator{Path: dir}); err == nil {
		t.Fatal("sharded checkpoint with escaping symlink shard must be rejected")
	}
	index, err := ReadSafetensorsIndexFile(filepath.Join(dir, SafetensorsIndexFileName), DefaultSafetensorsIndexLimits())
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := LoadSafetensorsWeights(context.Background(), dir, index, SafetensorsLoadOptions{}, DefaultSafetensorsLoadLimits()); err == nil {
		t.Fatal("LoadSafetensorsWeights with escaping symlink shard must be rejected")
	}
}

func TestSafetensorsArtifactAdapterShardedRejections(t *testing.T) {
	adapter, err := NewDefaultSafetensorsArtifactAdapter()
	if err != nil {
		t.Fatal(err)
	}
	// Duplikat antar-shard: shard 2 memuat a.weight yang oleh indeks
	// dimiliki shard 1. Himpunan nama header shard 2 tidak sama persis
	// dengan indeks -> ditolak ResolveCheckpointIndex TASK_32.
	dupDir := t.TempDir()
	writeShardedSafetensorsFixture(t, dupDir, true)
	if _, err := adapter.Inspect(context.Background(), ArtifactLocator{Path: dupDir}); err == nil {
		t.Fatal("duplicate tensor across shards must be rejected")
	}
	// Shard yang dirujuk hilang.
	missingDir := t.TempDir()
	writeShardedSafetensorsFixture(t, missingDir, false)
	if err := os.Remove(filepath.Join(missingDir, shardedFile2)); err != nil {
		t.Fatal(err)
	}
	if _, err := adapter.Inspect(context.Background(), ArtifactLocator{Path: missingDir}); err == nil {
		t.Fatal("missing shard must be rejected")
	}
	// Kedua tata letak sekaligus ambigu.
	ambigDir := t.TempDir()
	writeShardedSafetensorsFixture(t, ambigDir, false)
	single := mustTensor(t, []float32{1}, 1)
	defer single.Close()
	if err := WriteSafetensorsFile(filepath.Join(ambigDir, ModelBundleWeightsFile), []SafetensorsWriteEntry{{Name: "x", Tensor: single}}, nil, DefaultSafetensorsLimits()); err != nil {
		t.Fatal(err)
	}
	if _, err := adapter.Inspect(context.Background(), ArtifactLocator{Path: ambigDir}); err == nil {
		t.Fatal("both layouts in one directory must be rejected")
	}
	if _, err := adapter.Open(context.Background(), ArtifactLocator{Path: ambigDir}); err == nil {
		t.Fatal("both layouts must fail Open as well")
	}
	// Direktori kosong bukan checkpoint.
	emptyDir := t.TempDir()
	if _, err := adapter.Inspect(context.Background(), ArtifactLocator{Path: emptyDir}); !errors.Is(err, errs.ErrMissingWeights) && err == nil {
		t.Fatalf("empty directory error = %v, want rejection", err)
	}
}
