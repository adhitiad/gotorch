package nn

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/storage"
)

// --- D4-1: jalur WeightStorage NewLinear tidak membocorkan handle ---

type countingStorage struct {
	storage.Storage
	live     *int
	released bool
}

func (s *countingStorage) Retain() (storage.Storage, error) {
	retained, err := s.Storage.Retain()
	if err != nil {
		return nil, err
	}
	*s.live++
	return &countingStorage{Storage: retained, live: s.live}, nil
}

func (s *countingStorage) Release() error {
	if s.released {
		return s.Storage.Release()
	}
	s.released = true
	*s.live--
	return s.Storage.Release()
}

func TestNewLinearWeightStorageNoRetainedLeak(t *testing.T) {
	raw, err := storage.NewHeapAllocator().Allocate(context.Background(), 16)
	if err != nil {
		t.Fatal(err)
	}
	live := 1
	wrapped := &countingStorage{Storage: raw, live: &live}
	linear, err := NewLinear("lin", LinearConfig{
		In:            2,
		Out:           2,
		DType:         dtype.Float32,
		WeightStorage: wrapped,
	})
	if err != nil {
		t.Fatal(err)
	}
	if live != 0 {
		t.Fatalf("live storage handles after NewLinear(WeightStorage) = %d, want 0 (value handle leaked)", live)
	}
	if err := linear.Close(); err != nil {
		t.Fatal(err)
	}
	if live != 0 {
		t.Fatalf("live storage handles after Close = %d, want 0", live)
	}
}

// --- D4-3: satu modul anak hanya boleh punya satu parent ---

func TestModuleSingleParentEnforced(t *testing.T) {
	p1, err := NewModule("p1")
	if err != nil {
		t.Fatal(err)
	}
	defer p1.Close()
	p2, err := NewModule("p2")
	if err != nil {
		t.Fatal(err)
	}
	defer p2.Close()
	child, err := NewLinear("child", LinearConfig{In: 2, Out: 2, DType: dtype.Float64})
	if err != nil {
		t.Fatal(err)
	}
	if err := p1.RegisterModule(child); err != nil {
		t.Fatal(err)
	}
	if err := p2.RegisterModule(child); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("second parent RegisterModule err = %v, want ErrInvalidArgument", err)
	}
	if got := len(p1.Parameters()); got == 0 {
		t.Fatal("p1.Parameters() empty after registration")
	}
}

// --- D4-4: op gagal validasi tidak meninggalkan node yatim di tape ---

func TestFailedNNOpLeavesNoOrphanNodes(t *testing.T) {
	cases := []struct {
		name  string
		setup func(t *testing.T, ctx *Context, tapeNodeCount int) int
		run   func(t *testing.T, ctx *Context) error
	}{
		{
			name: "reshape",
			run: func(t *testing.T, ctx *Context) error {
				in := variableOf(t, ctx.Tape, newTestTensor(t, dtype.Float64, []int64{2, 2}, []float64{1, 2, 3, 4}), false)
				_, err := Reshape(ctx, in, 3, 3)
				return err
			},
		},
		{
			name: "transpose",
			run: func(t *testing.T, ctx *Context) error {
				in := variableOf(t, ctx.Tape, newTestTensor(t, dtype.Float64, []int64{2, 2}, []float64{1, 2, 3, 4}), false)
				_, err := Transpose(ctx, in, 0, 0)
				return err
			},
		},
		{
			name: "conv_rank2_input",
			run: func(t *testing.T, ctx *Context) error {
				layer, err := NewConv2D("conv", Conv2DConfig{InChannels: 1, OutChannels: 1, KernelH: 3, KernelW: 3, Stride: 1, DType: dtype.Float64})
				if err != nil {
					t.Fatal(err)
				}
				defer layer.Close()
				in := variableOf(t, ctx.Tape, newTestTensor(t, dtype.Float64, []int64{2, 2}, []float64{1, 2, 3, 4}), false)
				_, err = layer.Forward(ctx, in)
				return err
			},
		},
		{
			name: "pool_kernel_too_large",
			run: func(t *testing.T, ctx *Context) error {
				layer, err := NewAvgPool2D("pool", Pool2DConfig{KernelH: 5, KernelW: 5, Stride: 2})
				if err != nil {
					t.Fatal(err)
				}
				defer layer.Close()
				vals := make([]float64, 16)
				for i := range vals {
					vals[i] = float64(i + 1)
				}
				in := variableOf(t, ctx.Tape, newTestTensor(t, dtype.Float64, []int64{1, 1, 4, 4}, vals), false)
				_, err = layer.Forward(ctx, in)
				return err
			},
		},
		{
			name: "layernorm_feature_mismatch",
			run: func(t *testing.T, ctx *Context) error {
				layer, err := NewLayerNorm("ln", LayerNormConfig{Features: 4, DType: dtype.Float64})
				if err != nil {
					t.Fatal(err)
				}
				defer layer.Close()
				in := variableOf(t, ctx.Tape, newTestTensor(t, dtype.Float64, []int64{2, 2}, []float64{1, 2, 3, 4}), false)
				_, err = layer.Forward(ctx, in)
				return err
			},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			tape, ctx := newTestContext(t)
			defer tape.Close()
			before := tape.NodeCount()
			// Input dibuat di dalam run; basis banding diukur setelah
			// input ada dengan menjalankan op yang gagal pada input
			// yang sama: ukur dari NodeCount sebelum run dikurangi
			// node input yang dibuat run itu sendiri tidak tersedia,
			// jadi bandingkan dengan menjalankan run dua kali dan
			// memastikan NodeCount hanya naik dari input pertama.
			_ = tc.setup
			if err := tc.run(t, ctx); err == nil {
				t.Fatalf("%s: expected validation error", tc.name)
			}
			mid := tape.NodeCount()
			if err := tc.run(t, ctx); err == nil {
				t.Fatalf("%s: expected validation error on retry", tc.name)
			}
			after := tape.NodeCount()
			// Setiap run membuat tepat satu node input; node yatim
			// dari op gagal akan membuat kenaikan > 1 per run.
			if mid-before != 1 {
				t.Fatalf("%s: first failed run added %d nodes, want 1 (input only)", tc.name, mid-before)
			}
			if after-mid != 1 {
				t.Fatalf("%s: second failed run added %d nodes, want 1 (input only); orphan control/binding nodes leaked", tc.name, after-mid)
			}
		})
	}
}

// --- D4-6: modul stateless menolak pemakaian sesudah Close ---

func TestStatelessModulesRejectUseAfterClose(t *testing.T) {
	tape, ctx := newTestContext(t)
	defer tape.Close()
	in := variableOf(t, tape, newTestTensor(t, dtype.Float64, []int64{2}, []float64{1, -2}), false)
	in4 := variableOf(t, tape, newTestTensor(t, dtype.Float64, []int64{1, 1, 2, 2}, []float64{1, 2, 3, 4}), false)

	relu, err := NewReLU("relu")
	if err != nil {
		t.Fatal(err)
	}
	if err := relu.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := relu.Forward(ctx, in); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Activation.Forward after Close err = %v, want ErrInvalidState", err)
	}

	drop, err := NewDropout("drop", DropoutConfig{Probability: 0.5})
	if err != nil {
		t.Fatal(err)
	}
	if err := drop.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := drop.Forward(ctx, in); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Dropout.Forward after Close err = %v, want ErrInvalidState", err)
	}

	pool, err := NewAvgPool2D("pool", Pool2DConfig{KernelH: 2, KernelW: 2, Stride: 1})
	if err != nil {
		t.Fatal(err)
	}
	if err := pool.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := pool.Forward(ctx, in4); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Pool2D.Forward after Close err = %v, want ErrInvalidState", err)
	}

	mse, err := NewMSELoss("mse", ReductionMean)
	if err != nil {
		t.Fatal(err)
	}
	if err := mse.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := mse.Forward(ctx, in, in); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("MSELoss.Forward after Close err = %v, want ErrInvalidState", err)
	}

	// Train pada modul tertutup tidak boleh mengubah mode.
	mod, err := NewReLU("relu2")
	if err != nil {
		t.Fatal(err)
	}
	mod.Train(true)
	if err := mod.Close(); err != nil {
		t.Fatal(err)
	}
	mod.Train(false)
	if mod.IsTraining() != true {
		t.Fatal("Train(false) after Close changed IsTraining to false on closed module")
	}
}
