package interop

import (
	"context"
	"encoding/binary"
	"errors"
	"math"
	"os"
	"path/filepath"
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

// Regresi A12: GGUFFile.Close membaca/menulis field closer tanpa
// sinkronisasi; Close konkuren dapat menutup file yang sama dua kali
// (jendela fd-reuse) dan terdeteksi sebagai data race. Tepat satu
// pemenang menutup sumber; sisanya menerima nil.
func TestGGUFFileConcurrentClose(t *testing.T) {
	data := buildGGUF(t, 3, []ggufTestTensor{
		{name: "a.f32", dims: []uint64{2}, typ: GGMLTypeF32, payload: ggufF32Payload(1, 2)},
	}, nil)
	path := filepath.Join(t.TempDir(), "close-race.gguf")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	file, err := ParseGGUFFile(path, DefaultGGUFLimits())
	if err != nil {
		t.Fatal(err)
	}
	const callers = 16
	errsCh := make(chan error, callers)
	var wg sync.WaitGroup
	for i := 0; i < callers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			errsCh <- file.Close()
		}()
	}
	wg.Wait()
	close(errsCh)
	for err := range errsCh {
		if err != nil {
			t.Fatalf("concurrent Close err = %v, want nil for every caller", err)
		}
	}
}

// Regression A9 (interop half): DotGGMLTensorFloat32Context memeriksa
// ctx per blok dan menolak ctx nil; hasil sukses identik dengan
// varian tanpa konteks.
func TestDotGGMLTensorFloat32Context(t *testing.T) {
	packed := make([]byte, 8)
	binary.LittleEndian.PutUint32(packed[0:], math.Float32bits(3))
	binary.LittleEndian.PutUint32(packed[4:], math.Float32bits(4))
	input := []float32{1, 2}

	want, err := DotGGMLTensorFloat32(input, GGMLTypeF32, packed)
	if err != nil {
		t.Fatal(err)
	}
	got, err := DotGGMLTensorFloat32Context(context.Background(), input, GGMLTypeF32, packed)
	if err != nil || got != want || want != 11 {
		t.Fatalf("context dot = %v/%v, want %v", got, err, want)
	}
	if _, err := DotGGMLTensorFloat32Context(nil, input, GGMLTypeF32, packed); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil ctx err = %v, want ErrInvalidArgument", err)
	}
	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := DotGGMLTensorFloat32Context(cancelled, input, GGMLTypeF32, packed); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled ctx err = %v, want context.Canceled", err)
	}
}
