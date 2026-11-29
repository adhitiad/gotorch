package distributed

import (
	"context"
	"fmt"
	"testing"
)

// BenchmarkCollectiveEngineBroadcast mengukur performa broadcast collective.
func BenchmarkCollectiveEngineBroadcast(b *testing.B) {
	limits := DefaultResourceLimits()
	engine := NewCollectiveEngine(0, 4, limits)

	tensor := &Tensor{
		Data:  make([]byte, 1024),
		DType: "float32",
		Shape: []int64{256},
	}

	ctx := context.Background()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := engine.Broadcast(ctx, tensor, 0); err != nil {
			b.Fatalf("broadcast: %v", err)
		}
	}
}

// BenchmarkCollectiveEngineBroadcastLarge mengukur performa broadcast dengan tensor besar.
func BenchmarkCollectiveEngineBroadcastLarge(b *testing.B) {
	limits := DefaultResourceLimits()
	engine := NewCollectiveEngine(0, 4, limits)

	tensor := &Tensor{
		Data:  make([]byte, 1024*1024), // 1 MB
		DType: "float32",
		Shape: []int64{256 * 1024},
	}

	ctx := context.Background()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := engine.Broadcast(ctx, tensor, 0); err != nil {
			b.Fatalf("broadcast: %v", err)
		}
	}
}

// BenchmarkCollectiveEngineAllReduce mengukur performa all-reduce collective.
func BenchmarkCollectiveEngineAllReduce(b *testing.B) {
	limits := DefaultResourceLimits()
	engine := NewCollectiveEngine(0, 4, limits)

	tensor := &Tensor{
		Data:  make([]byte, 1024),
		DType: "float32",
		Shape: []int64{256},
	}

	ctx := context.Background()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := engine.AllReduce(ctx, tensor); err != nil {
			b.Fatalf("all reduce: %v", err)
		}
	}
}

// BenchmarkCollectiveEngineAllReduceLarge mengukur performa all-reduce dengan tensor besar.
func BenchmarkCollectiveEngineAllReduceLarge(b *testing.B) {
	limits := DefaultResourceLimits()
	engine := NewCollectiveEngine(0, 4, limits)

	tensor := &Tensor{
		Data:  make([]byte, 1024*1024), // 1 MB
		DType: "float32",
		Shape: []int64{256 * 1024},
	}

	ctx := context.Background()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := engine.AllReduce(ctx, tensor); err != nil {
			b.Fatalf("all reduce: %v", err)
		}
	}
}

// BenchmarkCollectiveEngineAllGather mengukur performa all-gather collective.
func BenchmarkCollectiveEngineAllGather(b *testing.B) {
	limits := DefaultResourceLimits()
	engine := NewCollectiveEngine(0, 4, limits)

	tensor := &Tensor{
		Data:  make([]byte, 1024),
		DType: "float32",
		Shape: []int64{256},
	}

	ctx := context.Background()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := engine.AllGather(ctx, tensor); err != nil {
			b.Fatalf("all gather: %v", err)
		}
	}
}

// BenchmarkCollectiveEngineReduceScatter mengukur performa reduce-scatter collective.
func BenchmarkCollectiveEngineReduceScatter(b *testing.B) {
	limits := DefaultResourceLimits()
	engine := NewCollectiveEngine(0, 4, limits)

	tensor := &Tensor{
		Data:  make([]byte, 1024),
		DType: "float32",
		Shape: []int64{256},
	}

	ctx := context.Background()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := engine.ReduceScatter(ctx, tensor); err != nil {
			b.Fatalf("reduce scatter: %v", err)
		}
	}
}

// BenchmarkDDPTrainerAllReduceGradients mengukur performa DDPTrainer all-reduce gradien.
func BenchmarkDDPTrainerAllReduceGradients(b *testing.B) {
	limits := DefaultResourceLimits()
	engine := NewCollectiveEngine(0, 4, limits)
	ddp := NewDDPTrainer(engine, 0, 4, limits)

	grads := make([]float32, 1024)

	ctx := context.Background()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := ddp.AllReduceGradients(ctx, grads); err != nil {
			b.Fatalf("all reduce gradients: %v", err)
		}
	}
}

// BenchmarkDDPTrainerBroadcastModel mengukur performa broadcast model DDP.
func BenchmarkDDPTrainerBroadcastModel(b *testing.B) {
	limits := DefaultResourceLimits()
	engine := NewCollectiveEngine(0, 4, limits)
	ddp := NewDDPTrainer(engine, 0, 4, limits)

	params := make([]float32, 1024)

	ctx := context.Background()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := ddp.BroadcastModel(ctx, params, 0); err != nil {
			b.Fatalf("broadcast model: %v", err)
		}
	}
}

// BenchmarkDDPTrainerAllGatherGradients mengukur performa all-gather gradien DDP.
func BenchmarkDDPTrainerAllGatherGradients(b *testing.B) {
	limits := DefaultResourceLimits()
	engine := NewCollectiveEngine(0, 4, limits)
	ddp := NewDDPTrainer(engine, 0, 4, limits)

	grads := make([]float32, 1024)

	ctx := context.Background()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := ddp.AllGatherGradients(ctx, grads); err != nil {
			b.Fatalf("all gather gradients: %v", err)
		}
	}
}

// BenchmarkDDPTrainerReduceScatterGradients mengukur performa reduce-scatter gradien DDP.
func BenchmarkDDPTrainerReduceScatterGradients(b *testing.B) {
	limits := DefaultResourceLimits()
	engine := NewCollectiveEngine(0, 4, limits)
	ddp := NewDDPTrainer(engine, 0, 4, limits)

	grads := make([]float32, 1024)

	ctx := context.Background()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := ddp.ReduceScatterGradients(ctx, grads); err != nil {
			b.Fatalf("reduce scatter gradients: %v", err)
		}
	}
}

// BenchmarkScalingEfficiencyBroadcast mengukur efesiensi scaling broadcast dengan berbagai world sizes.
func BenchmarkScalingEfficiencyBroadcast(b *testing.B) {
	sizes := []uint32{1, 2, 4, 8}
	tensorSizes := []int{1024, 1024 * 1024}

	for _, worldSize := range sizes {
		for _, tensorSize := range tensorSizes {
			name := fmt.Sprintf("world_size_%d/tensor_%d", worldSize, tensorSize)
			b.Run(name, func(b *testing.B) {
				limits := DefaultResourceLimits()
				engine := NewCollectiveEngine(0, worldSize, limits)

				tensor := &Tensor{
					Data:  make([]byte, tensorSize),
					DType: "float32",
					Shape: []int64{int64(tensorSize / 4)},
				}

				ctx := context.Background()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					if _, err := engine.Broadcast(ctx, tensor, 0); err != nil {
						b.Fatalf("broadcast: %v", err)
					}
				}
			})
		}
	}
}

// BenchmarkScalingEfficiencyAllReduce mengukur efesiensi scaling all-reduce dengan berbagai world sizes.
func BenchmarkScalingEfficiencyAllReduce(b *testing.B) {
	sizes := []uint32{1, 2, 4, 8}
	tensorSizes := []int{1024, 1024 * 1024}

	for _, worldSize := range sizes {
		for _, tensorSize := range tensorSizes {
			name := fmt.Sprintf("world_size_%d/tensor_%d", worldSize, tensorSize)
			b.Run(name, func(b *testing.B) {
				limits := DefaultResourceLimits()
				engine := NewCollectiveEngine(0, worldSize, limits)

				tensor := &Tensor{
					Data:  make([]byte, tensorSize),
					DType: "float32",
					Shape: []int64{int64(tensorSize / 4)},
				}

				ctx := context.Background()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					if _, err := engine.AllReduce(ctx, tensor); err != nil {
						b.Fatalf("all reduce: %v", err)
					}
				}
			})
		}
	}
}

// BenchmarkMemoryOverhead mengukur overhead memori collective engine.
func BenchmarkMemoryOverhead(b *testing.B) {
	worldSizes := []uint32{1, 2, 4, 8, 16}

	for _, worldSize := range worldSizes {
		name := fmt.Sprintf("world_size_%d", worldSize)
		b.Run(name, func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				engine := NewCollectiveEngine(0, worldSize, DefaultResourceLimits())
				_ = engine
			}
		})
	}
}

// BenchmarkCheckpointSaveLoad mengukur performa simpan-muat checkpoint.
func BenchmarkCheckpointSaveLoad(b *testing.B) {
	dir := b.TempDir()
	manager := NewCheckpointManager(dir, 0, 4)

	modelParams := make([]float32, 10000)
	optParams := make([]float32, 10000)
	metadata := map[string]string{"key": "value"}

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := manager.Save(int64(i), modelParams, optParams, "run-a", 4, metadata); err != nil {
			b.Fatalf("save: %v", err)
		}
		if _, err := manager.Load(int64(i)); err != nil {
			b.Fatalf("load: %v", err)
		}
	}
}

// BenchmarkCheckpointSaveLoadLarge mengukur performa simpan-muat checkpoint besar.
func BenchmarkCheckpointSaveLoadLarge(b *testing.B) {
	dir := b.TempDir()
	manager := NewCheckpointManager(dir, 0, 4)

	modelParams := make([]float32, 1000000)
	optParams := make([]float32, 1000000)
	metadata := map[string]string{"key": "value"}

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := manager.Save(int64(i), modelParams, optParams, "run-a", 4, metadata); err != nil {
			b.Fatalf("save: %v", err)
		}
		if _, err := manager.Load(int64(i)); err != nil {
			b.Fatalf("load: %v", err)
		}
	}
}
