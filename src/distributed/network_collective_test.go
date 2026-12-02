package distributed

import (
	"context"
	"fmt"
	"testing"
)

func TestNetworkCollectiveLoopAllOps(t *testing.T) {
	for _, world := range []int{2, 3} {
		world := world
		t.Run(fmt.Sprintf("world=%d", world), func(t *testing.T) {
			limits := DefaultResourceLimits()
			runLoopCollectiveRanks(t, world, limits, func(ctx context.Context, rank uint32, engine *NetworkCollectiveEngine) error {
				const vector = 24
				const steps = 3
				for step := 0; step < steps; step++ {
					root := uint32(step % world)
					value := func(r uint32) float64 {
						return float64(r+1) + 0.25*float64(step)
					}
					local := make([]float64, vector)
					for i := range local {
						local[i] = value(rank) * float64(i+1)
					}

					var broadcastInput *Tensor
					if rank == root {
						broadcastInput = float64Tensor(local)
					}
					broadcast, err := engine.Broadcast(ctx, broadcastInput, root)
					if err != nil {
						return fmt.Errorf("broadcast step %d: %w", step, err)
					}
					wantBroadcast := make([]float64, vector)
					for i := range wantBroadcast {
						wantBroadcast[i] = value(root) * float64(i+1)
					}
					if err := checkFloat64s("broadcast", bytesToFloat64s(broadcast.Data), wantBroadcast, 1e-9); err != nil {
						return fmt.Errorf("step %d: %w", step, err)
					}

					reduced, err := engine.AllReduce(ctx, float64Tensor(local))
					if err != nil {
						return fmt.Errorf("all-reduce step %d: %w", step, err)
					}
					summedValue := 0.0
					for r := uint32(0); r < uint32(world); r++ {
						summedValue += value(r)
					}
					wantReduced := make([]float64, vector)
					for i := range wantReduced {
						wantReduced[i] = summedValue * float64(i+1)
					}
					if err := checkFloat64s("all-reduce", bytesToFloat64s(reduced.Data), wantReduced, 1e-9); err != nil {
						return fmt.Errorf("step %d: %w", step, err)
					}

					gathered, err := engine.AllGather(ctx, float64Tensor(local))
					if err != nil {
						return fmt.Errorf("all-gather step %d: %w", step, err)
					}
					wantGathered := make([]float64, 0, vector*world)
					for r := uint32(0); r < uint32(world); r++ {
						for i := 0; i < vector; i++ {
							wantGathered = append(wantGathered, value(r)*float64(i+1))
						}
					}
					if err := checkFloat64s("all-gather", bytesToFloat64s(gathered.Data), wantGathered, 1e-9); err != nil {
						return fmt.Errorf("step %d: %w", step, err)
					}

					scattered, err := engine.ReduceScatter(ctx, float64Tensor(local))
					if err != nil {
						return fmt.Errorf("reduce-scatter step %d: %w", step, err)
					}
					segment := vector / world
					wantScattered := make([]float64, segment)
					for i := 0; i < segment; i++ {
						index := int(rank)*segment + i
						for r := uint32(0); r < uint32(world); r++ {
							wantScattered[i] += value(r) * float64(index+1)
						}
					}
					if err := checkFloat64s("reduce-scatter", bytesToFloat64s(scattered.Data), wantScattered, 1e-9); err != nil {
						return fmt.Errorf("step %d: %w", step, err)
					}
				}
				return nil
			})
		})
	}
}

func TestNetworkCollectiveLoopChunked(t *testing.T) {
	limits := DefaultResourceLimits()
	limits.MaxMessageSize = 100
	runLoopCollectiveRanks(t, 3, limits, func(ctx context.Context, rank uint32, engine *NetworkCollectiveEngine) error {
		const vector = 200
		local := make([]float64, vector)
		for i := range local {
			local[i] = float64(rank+1) * float64(i+1)
		}
		reduced, err := engine.AllReduce(ctx, float64Tensor(local))
		if err != nil {
			return fmt.Errorf("all-reduce: %w", err)
		}
		want := make([]float64, vector)
		for i := range want {
			want[i] = 6 * float64(i+1)
		}
		return checkFloat64s("chunked all-reduce", bytesToFloat64s(reduced.Data), want, 1e-9)
	})
}

func TestNetworkCollectiveLoopEmptyTensor(t *testing.T) {
	limits := DefaultResourceLimits()
	runLoopCollectiveRanks(t, 2, limits, func(ctx context.Context, rank uint32, engine *NetworkCollectiveEngine) error {
		empty := float64Tensor([]float64{})
		reduced, err := engine.AllReduce(ctx, empty)
		if err != nil {
			return fmt.Errorf("all-reduce empty: %w", err)
		}
		if len(reduced.Data) != 0 || len(reduced.Shape) != 1 || reduced.Shape[0] != 0 {
			return fmt.Errorf("all-reduce empty menghasilkan %d byte, shape %v", len(reduced.Data), reduced.Shape)
		}
		gathered, err := engine.AllGather(ctx, empty)
		if err != nil {
			return fmt.Errorf("all-gather empty: %w", err)
		}
		if len(gathered.Data) != 0 || gathered.Shape[0] != 0 {
			return fmt.Errorf("all-gather empty menghasilkan %d byte, shape %v", len(gathered.Data), gathered.Shape)
		}
		scattered, err := engine.ReduceScatter(ctx, empty)
		if err != nil {
			return fmt.Errorf("reduce-scatter empty: %w", err)
		}
		if len(scattered.Data) != 0 || scattered.Shape[0] != 0 {
			return fmt.Errorf("reduce-scatter empty menghasilkan %d byte, shape %v", len(scattered.Data), scattered.Shape)
		}
		return nil
	})
}

func TestNewNetworkCollectiveEngineValidation(t *testing.T) {
	workers := []WorkerID{"w0", "w1"}
	valid := func() NetworkCollectiveConfig {
		return NetworkCollectiveConfig{
			Self:      "w0",
			Rank:      0,
			WorldSize: 2,
			Workers:   workers,
			RunID:     "validation-test",
			Epoch:     1,
			Limits:    DefaultResourceLimits(),
			Transport: newLoopHub(workers, 1).transport("w0"),
		}
	}
	cases := []struct {
		name   string
		mutate func(*NetworkCollectiveConfig)
	}{
		{"nil transport", func(c *NetworkCollectiveConfig) { c.Transport = nil }},
		{"empty run", func(c *NetworkCollectiveConfig) { c.RunID = "" }},
		{"zero world", func(c *NetworkCollectiveConfig) { c.WorldSize = 0 }},
		{"rank outside world", func(c *NetworkCollectiveConfig) { c.Rank = 2 }},
		{"workers length", func(c *NetworkCollectiveConfig) { c.Workers = workers[:1] }},
		{"duplicate worker", func(c *NetworkCollectiveConfig) { c.Workers = []WorkerID{"w0", "w0"} }},
		{"self mismatch", func(c *NetworkCollectiveConfig) { c.Self = "w1" }},
		{"world limit", func(c *NetworkCollectiveConfig) { c.Limits.MaxWorldSize = 1 }},
		{"message below header", func(c *NetworkCollectiveConfig) { c.Limits.MaxMessageSize = collectiveHeaderBytes }},
		{"tensor bytes exceed wire", func(c *NetworkCollectiveConfig) { c.Limits.MaxTensorBytes = 1 << 32 }},
	}
	for _, testCase := range cases {
		t.Run(testCase.name, func(t *testing.T) {
			cfg := valid()
			testCase.mutate(&cfg)
			if _, err := NewNetworkCollectiveEngine(cfg); err == nil {
				t.Fatal("NewNetworkCollectiveEngine harus menolak konfigurasi tidak valid")
			}
		})
	}
	if _, err := NewNetworkCollectiveEngine(valid()); err != nil {
		t.Fatalf("konfigurasi valid ditolak: %v", err)
	}
}

func TestNetworkCollectiveRejectsInvalidInput(t *testing.T) {
	workers := []WorkerID{"w0", "w1"}
	transport := newLoopHub(workers, 8).transport("w0")
	engine, err := NewNetworkCollectiveEngine(NetworkCollectiveConfig{
		Self: "w0", Rank: 0, WorldSize: 2, Workers: workers,
		RunID: "invalid-input-test", Epoch: 1, Limits: DefaultResourceLimits(), Transport: transport,
	})
	if err != nil {
		t.Fatalf("NewNetworkCollectiveEngine: %v", err)
	}
	ctx := context.Background()

	if _, err := engine.Broadcast(ctx, float64Tensor([]float64{1}), 2); err == nil {
		t.Fatal("broadcast root di luar world harus gagal")
	}
	if _, err := engine.AllReduce(ctx, &Tensor{Data: []byte{1, 2}, DType: "raw", Shape: []int64{2}}); err == nil {
		t.Fatal("all-reduce dtype raw harus gagal")
	}
	if _, err := engine.AllReduce(ctx, &Tensor{Data: []byte{1, 2}, DType: "float64", Shape: []int64{1}}); err == nil {
		t.Fatal("tensor dengan shape tidak konsisten harus gagal")
	}
	if _, err := engine.AllGather(ctx, &Tensor{Data: []byte{1, 2, 3, 4}, DType: "float64", Shape: []int64{1, 1}}); err == nil {
		t.Fatal("all-gather tensor 2-D harus gagal")
	}
	if _, err := engine.ReduceScatter(ctx, float64Tensor([]float64{1, 2, 3})); err == nil {
		t.Fatal("reduce-scatter dengan panjang tidak habis dibagi world harus gagal")
	}

	limits := DefaultResourceLimits()
	limits.MaxTensorBytes = 8
	limited, err := NewNetworkCollectiveEngine(NetworkCollectiveConfig{
		Self: "w0", Rank: 0, WorldSize: 2, Workers: workers,
		RunID: "invalid-input-test", Epoch: 1, Limits: limits, Transport: newLoopHub(workers, 1).transport("w0"),
	})
	if err != nil {
		t.Fatalf("NewNetworkCollectiveEngine limited: %v", err)
	}
	_, err = limited.AllReduce(ctx, float64Tensor([]float64{1, 2}))
	if !IsResourceLimit(err) {
		t.Fatalf("all-reduce melebihi MaxTensorBytes harus ResourceLimitError, got %v", err)
	}
}

func TestNetworkCollectiveAllGatherUint8DType(t *testing.T) {
	limits := DefaultResourceLimits()
	runLoopCollectiveRanks(t, 2, limits, func(ctx context.Context, rank uint32, engine *NetworkCollectiveEngine) error {
		local := &Tensor{Data: []byte{byte(rank), byte(rank + 10)}, DType: "uint8", Shape: []int64{2}}
		gathered, err := engine.AllGather(ctx, local)
		if err != nil {
			return fmt.Errorf("all-gather uint8: %w", err)
		}
		if gathered.DType != "uint8" {
			return fmt.Errorf("dtype hasil = %q, want uint8", gathered.DType)
		}
		want := []byte{0, 10, 1, 11}
		if len(gathered.Data) != len(want) {
			return fmt.Errorf("panjang hasil %d, want %d", len(gathered.Data), len(want))
		}
		for i := range want {
			if gathered.Data[i] != want[i] {
				return fmt.Errorf("elemen %d = %d, want %d", i, gathered.Data[i], want[i])
			}
		}
		return nil
	})
}

func TestNetworkCollectiveAccumulationPrecision(t *testing.T) {
	// Penjumlahan float32 harus deterministik dan mengikuti urutan rank.
	values := []float32{1e7, 1, -1e7}
	want := make([]float32, len(values))
	for rank := 0; rank < 3; rank++ {
		for i, value := range values {
			want[i] += value
		}
	}
	limits := DefaultResourceLimits()
	runLoopCollectiveRanks(t, 3, limits, func(ctx context.Context, rank uint32, engine *NetworkCollectiveEngine) error {
		input := &Tensor{Data: float32sToBytes(values), DType: "float32", Shape: []int64{3}}
		reduced, err := engine.AllReduce(ctx, input)
		if err != nil {
			return fmt.Errorf("all-reduce float32: %w", err)
		}
		got := bytesToFloat32s(reduced.Data)
		for i := range want {
			if got[i] != want[i] {
				return fmt.Errorf("elemen %d = %v, want %v", i, got[i], want[i])
			}
		}
		return nil
	})
}
