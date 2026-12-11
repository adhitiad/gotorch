package compute

import (
	"context"
	"encoding/binary"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/shape"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

// hideDirectStorage menyembunyikan DirectAccess dengan membenamkan interface
// Storage saja, sehingga kernel jatuh ke jalur ReadAt/WriteAt lama untuk
// perbandingan A/B yang setara.
type hideDirectStorage struct {
	storage.Storage
}

func hideDirect(arg Argument) Argument {
	arg.Storage = hideDirectStorage{arg.Storage}
	return arg
}

func assertExact(t *testing.T, label string, got, want []float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len=%d want=%d (got=%v)", label, len(got), len(want), got)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("%s[%d]=%v want=%v (got=%v)", label, i, got[i], want[i], got)
		}
	}
}

// TestDirectStagedParityVsCopyPath membuktikan jalur langsung menghasilkan
// hasil yang sama persis dengan jalur salin ReadAt/WriteAt pada operasi
// contiguous terstage (mul elementwise dan matmul).
func TestDirectStagedParityVsCopyPath(t *testing.T) {
	backend := NewReferenceCPUBackend()
	ctx := context.Background()

	a := floatArg(t, []float64{1, 2, 3}, 3)
	b := floatArg(t, []float64{4, 5, 6}, 3)
	outDirect := outputArg(t, 3)
	spec := KernelSpec{Operation: OpMul, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
	if err := Run(ctx, backend, spec, Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{outDirect}}); err != nil {
		t.Fatal(err)
	}
	assertExact(t, "mul direct", readFixture(t, outDirect, 3), []float64{4, 10, 18})

	outCopy := outputArg(t, 3)
	if err := Run(ctx, backend, spec, Invocation{Inputs: []Argument{hideDirect(a), hideDirect(b)}, Outputs: []Argument{hideDirect(outCopy)}}); err != nil {
		t.Fatal(err)
	}
	assertExact(t, "mul copy", readFixture(t, outCopy, 3), []float64{4, 10, 18})

	x := floatArg(t, []float64{1, 2, 3, 4}, 2, 2)
	y := floatArg(t, []float64{5, 6, 7, 8}, 2, 2)
	mmOut := outputArg(t, 2, 2)
	mmSpec := KernelSpec{Operation: OpMatMul, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
	if err := Run(ctx, backend, mmSpec, Invocation{Inputs: []Argument{x, y}, Outputs: []Argument{mmOut}}); err != nil {
		t.Fatal(err)
	}
	assertExact(t, "matmul direct", readFixture(t, mmOut, 4), []float64{19, 22, 43, 50})
}

// TestDirectElementwiseInPlaceBroadcastAliasing membuktikan penjaga aliasing:
// output yang berbagi storage dengan input broadcast (skalar [1] -> [4])
// tetap menghasilkan semantik jalur salin lama ({11,21,31,41}), bukan hasil
// rusak akibat tertimpa saat penulisan langsung.
func TestDirectElementwiseInPlaceBroadcastAliasing(t *testing.T) {
	backend := NewReferenceCPUBackend()

	shared, err := storage.NewHeapAllocator().Allocate(context.Background(), 4*8)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = shared.Release() })
	raw := make([]byte, 8)
	binary.LittleEndian.PutUint64(raw, math.Float64bits(1))
	if n, e := shared.WriteAt(raw, 0); e != nil || n != 8 {
		t.Fatalf("write fixture: %d %v", n, e)
	}
	scalarShape, err := shape.New(1)
	if err != nil {
		t.Fatal(err)
	}
	scalarMeta, err := tensor.NewMetadata(dtype.Float64, scalarShape)
	if err != nil {
		t.Fatal(err)
	}
	in := Argument{Metadata: scalarMeta, Storage: shared}
	other := floatArg(t, []float64{10, 20, 30, 40}, 4)
	outShape, err := shape.New(4)
	if err != nil {
		t.Fatal(err)
	}
	outMeta, err := tensor.NewMetadata(dtype.Float64, outShape)
	if err != nil {
		t.Fatal(err)
	}
	out := Argument{Metadata: outMeta, Storage: shared}

	spec := KernelSpec{Operation: OpAdd, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
	if err := Run(context.Background(), backend, spec, Invocation{Inputs: []Argument{in, other}, Outputs: []Argument{out}}); err != nil {
		t.Fatal(err)
	}
	assertExact(t, "in-place broadcast", readFixture(t, out, 4), []float64{11, 21, 31, 41})
}

// TestDirectGenericTransposeParity membuktikan jalur generik per-elemen
// (transpose berstrides lewat readFloatAt/writeFloatAt) identik antara
// storage langsung dan storage tersembunyi.
func TestDirectGenericTransposeParity(t *testing.T) {
	backend := NewReferenceCPUBackend()
	ctx := context.Background()
	in := floatArg(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	spec := KernelSpec{Operation: OpTranspose, DType: dtype.Float64, Layout: tensor.LayoutContiguous, Axes: []int{1, 0}}

	outDirect := outputArg(t, 3, 2)
	if err := Run(ctx, backend, spec, Invocation{Inputs: []Argument{in}, Outputs: []Argument{outDirect}}); err != nil {
		t.Fatal(err)
	}
	assertExact(t, "transpose direct", readFixture(t, outDirect, 6), []float64{1, 4, 2, 5, 3, 6})

	outCopy := outputArg(t, 3, 2)
	if err := Run(ctx, backend, spec, Invocation{Inputs: []Argument{hideDirect(in)}, Outputs: []Argument{hideDirect(outCopy)}}); err != nil {
		t.Fatal(err)
	}
	assertExact(t, "transpose copy", readFixture(t, outCopy, 6), []float64{1, 4, 2, 5, 3, 6})
}

// TestDirectReleasedStorageErrors membuktikan storage yang sudah dilepas
// membuat kernel gagal eksplisit (jalur validasi/ReadAt), bukan hasil diam-diam.
func TestDirectReleasedStorageErrors(t *testing.T) {
	backend := NewReferenceCPUBackend()
	released := floatArg(t, []float64{1, 2, 3}, 3)
	if err := released.Storage.Release(); err != nil {
		t.Fatal(err)
	}
	out := outputArg(t, 3)
	spec := KernelSpec{Operation: OpMul, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
	err := Run(context.Background(), backend, spec, Invocation{Inputs: []Argument{released, released}, Outputs: []Argument{out}})
	if err == nil {
		t.Fatalf("kernel dengan storage terlepas harus gagal")
	}
}

// TestDirectRetainSiblingAliasing adalah regresi hunt 2026-12-11: output
// elementwise sebagai handle retain-saudara dari storage input (alokasi
// sama, handle berbeda) harus memakai jalur salin — penjaga identitas
// handle saja melewatkannya dan penulisan langsung menimpa input
// broadcast yang belum dibaca ([11 31 41 51] alih-alih [11 21 31 41]).
func TestDirectRetainSiblingAliasing(t *testing.T) {
	backend := NewReferenceCPUBackend()

	backing, err := storage.NewHeapAllocator().Allocate(context.Background(), 4*8)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = backing.Release() })
	raw := make([]byte, 8)
	binary.LittleEndian.PutUint64(raw, math.Float64bits(1))
	if n, e := backing.WriteAt(raw, 0); e != nil || n != 8 {
		t.Fatalf("write fixture: %d %v", n, e)
	}
	// Handle saudara: retain BARU atas alokasi yang sama untuk output.
	outHandle, err := backing.Retain()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = outHandle.Release() })

	scalarShape, err := shape.New(1)
	if err != nil {
		t.Fatal(err)
	}
	scalarMeta, err := tensor.NewMetadata(dtype.Float64, scalarShape)
	if err != nil {
		t.Fatal(err)
	}
	in := Argument{Metadata: scalarMeta, Storage: backing}
	other := floatArg(t, []float64{10, 20, 30, 40}, 4)
	outShape, err := shape.New(4)
	if err != nil {
		t.Fatal(err)
	}
	outMeta, err := tensor.NewMetadata(dtype.Float64, outShape)
	if err != nil {
		t.Fatal(err)
	}
	out := Argument{Metadata: outMeta, Storage: outHandle}

	spec := KernelSpec{Operation: OpAdd, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
	if err := Run(context.Background(), backend, spec, Invocation{Inputs: []Argument{in, other}, Outputs: []Argument{out}}); err != nil {
		t.Fatal(err)
	}
	assertExact(t, "sibling-handle in-place broadcast", readFixture(t, out, 4), []float64{11, 21, 31, 41})
}
