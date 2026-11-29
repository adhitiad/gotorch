package distributed

import (
	"context"
	"errors"
	"testing"
	"time"
)

func TestNewCollectiveEngine(t *testing.T) {
	limits := DefaultResourceLimits()
	engine := NewCollectiveEngine(0, 4, limits)

	if engine.rank != 0 {
		t.Fatalf("rank = %d, want 0", engine.rank)
	}
	if engine.worldSize != 4 {
		t.Fatalf("worldSize = %d, want 4", engine.worldSize)
	}
}

func TestCollectiveEngineBroadcast(t *testing.T) {
	limits := DefaultResourceLimits()
	engine := NewCollectiveEngine(0, 4, limits)

	tensor := &Tensor{
		Data:  []byte{1, 2, 3, 4},
		DType: "float32",
		Shape: []int64{4},
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	result, err := engine.Broadcast(ctx, tensor, 0)
	if err != nil {
		t.Fatalf("Broadcast: %v", err)
	}
	if string(result.Data) != string(tensor.Data) {
		t.Fatalf("Broadcast result = %v, want %v", result.Data, tensor.Data)
	}
}

func TestCollectiveEngineBroadcastInvalidRoot(t *testing.T) {
	limits := DefaultResourceLimits()
	engine := NewCollectiveEngine(0, 4, limits)

	tensor := &Tensor{
		Data:  []byte{1, 2, 3, 4},
		DType: "float32",
		Shape: []int64{4},
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	_, err := engine.Broadcast(ctx, tensor, 10)
	if err == nil {
		t.Fatal("Broadcast with invalid root should fail")
	}
}

func TestCollectiveEngineAllReduce(t *testing.T) {
	limits := DefaultResourceLimits()
	engine := NewCollectiveEngine(0, 4, limits)

	tensor := &Tensor{
		Data:  []byte{1, 2, 3, 4},
		DType: "float32",
		Shape: []int64{4},
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	result, err := engine.AllReduce(ctx, tensor)
	if err != nil {
		t.Fatalf("AllReduce: %v", err)
	}
	if string(result.Data) != string(tensor.Data) {
		t.Fatalf("AllReduce result = %v, want %v", result.Data, tensor.Data)
	}
}

func TestCollectiveEngineAllGather(t *testing.T) {
	limits := DefaultResourceLimits()
	engine := NewCollectiveEngine(0, 4, limits)

	tensor := &Tensor{
		Data:  []byte{1, 2, 3, 4},
		DType: "float32",
		Shape: []int64{4},
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	result, err := engine.AllGather(ctx, tensor)
	if err != nil {
		t.Fatalf("AllGather: %v", err)
	}
	if string(result.Data) != string(tensor.Data) {
		t.Fatalf("AllGather result = %v, want %v", result.Data, tensor.Data)
	}
}

func TestCollectiveEngineReduceScatter(t *testing.T) {
	limits := DefaultResourceLimits()
	engine := NewCollectiveEngine(0, 4, limits)

	tensor := &Tensor{
		Data:  []byte{1, 2, 3, 4},
		DType: "float32",
		Shape: []int64{4},
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	result, err := engine.ReduceScatter(ctx, tensor)
	if err != nil {
		t.Fatalf("ReduceScatter: %v", err)
	}
	if string(result.Data) != string(tensor.Data) {
		t.Fatalf("ReduceScatter result = %v, want %v", result.Data, tensor.Data)
	}
}

func TestCollectiveEngineTimeout(t *testing.T) {
	limits := DefaultResourceLimits()
	limits.CollectiveTimeout = 10 * time.Millisecond

	tensor := &Tensor{
		Data:  []byte{1, 2, 3, 4},
		DType: "float32",
		Shape: []int64{4},
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	// Untuk testing timeout yang pasti, gunakan timeout yang sangat pendek.
	limits2 := DefaultResourceLimits()
	limits2.CollectiveTimeout = 1 * time.Nanosecond
	engine2 := NewCollectiveEngine(0, 4, limits2)

	_, err := engine2.Broadcast(ctx, tensor, 0)
	if err == nil {
		t.Fatal("Broadcast with very short timeout should fail")
	}
}

func TestCollectiveEngineContextCancellation(t *testing.T) {
	limits := DefaultResourceLimits()
	engine := NewCollectiveEngine(0, 4, limits)

	tensor := &Tensor{
		Data:  []byte{1, 2, 3, 4},
		DType: "float32",
		Shape: []int64{4},
	}

	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	_, err := engine.Broadcast(ctx, tensor, 0)
	if err == nil {
		t.Fatal("Broadcast with cancelled context should fail")
	}
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v", err)
	}
}

func TestDDPTrainerNew(t *testing.T) {
	limits := DefaultResourceLimits()
	engine := NewCollectiveEngine(0, 4, limits)

	ddp := NewDDPTrainer(engine, 0, 4, limits)

	if ddp.Rank() != 0 {
		t.Fatalf("rank = %d, want 0", ddp.Rank())
	}
	if ddp.WorldSize() != 4 {
		t.Fatalf("worldSize = %d, want 4", ddp.WorldSize())
	}
}

func TestDDPTrainerAllReduceGradients(t *testing.T) {
	limits := DefaultResourceLimits()
	engine := NewCollectiveEngine(0, 4, limits)
	ddp := NewDDPTrainer(engine, 0, 4, limits)

	grads := []float32{1.0, 2.0, 3.0, 4.0}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	result, err := ddp.AllReduceGradients(ctx, grads)
	if err != nil {
		t.Fatalf("AllReduceGradients: %v", err)
	}
	if len(result) != len(grads) {
		t.Fatalf("result length = %d, want %d", len(result), len(grads))
	}
}

func TestDDPTrainerBroadcastModel(t *testing.T) {
	limits := DefaultResourceLimits()
	engine := NewCollectiveEngine(0, 4, limits)
	ddp := NewDDPTrainer(engine, 0, 4, limits)

	params := []float32{0.5, -0.5, 1.0, -1.0}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	result, err := ddp.BroadcastModel(ctx, params, 0)
	if err != nil {
		t.Fatalf("BroadcastModel: %v", err)
	}
	if len(result) != len(params) {
		t.Fatalf("result length = %d, want %d", len(result), len(params))
	}
}

func TestDDPTrainerAllGatherGradients(t *testing.T) {
	limits := DefaultResourceLimits()
	engine := NewCollectiveEngine(0, 4, limits)
	ddp := NewDDPTrainer(engine, 0, 4, limits)

	grads := []float32{1.0, 2.0, 3.0, 4.0}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	result, err := ddp.AllGatherGradients(ctx, grads)
	if err != nil {
		t.Fatalf("AllGatherGradients: %v", err)
	}
	// Simulasi hanya mengembalikan tensor yang sama (tidak digandakan per worker).
	if len(result) != len(grads) {
		t.Fatalf("result length = %d, want %d", len(result), len(grads))
	}
}

func TestDDPTrainerReduceScatterGradients(t *testing.T) {
	limits := DefaultResourceLimits()
	engine := NewCollectiveEngine(0, 4, limits)
	ddp := NewDDPTrainer(engine, 0, 4, limits)

	grads := []float32{1.0, 2.0, 3.0, 4.0}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	result, err := ddp.ReduceScatterGradients(ctx, grads)
	if err != nil {
		t.Fatalf("ReduceScatterGradients: %v", err)
	}
	if len(result) != len(grads) {
		t.Fatalf("result length = %d, want %d", len(result), len(grads))
	}
}

func TestDDPTrainerSyncWithTimeout(t *testing.T) {
	limits := DefaultResourceLimits()
	engine := NewCollectiveEngine(0, 4, limits)
	ddp := NewDDPTrainer(engine, 0, 4, limits)

	// Gunakan context yang akan dibatalkan setelah 100ms, sehingga SyncWithTimeout
	// dengan timeout 1 detik akan berhasil sebelum timeout.
	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		time.Sleep(100 * time.Millisecond)
		cancel()
	}()

	err := ddp.SyncWithTimeout(ctx, time.Second)
	if err != nil {
		t.Fatalf("SyncWithTimeout: %v", err)
	}
}

func TestDDPTrainerSyncWithTimeoutExpired(t *testing.T) {
	limits := DefaultResourceLimits()
	engine := NewCollectiveEngine(0, 4, limits)
	ddp := NewDDPTrainer(engine, 0, 4, limits)

	ctx := context.Background()

	err := ddp.SyncWithTimeout(ctx, 1*time.Nanosecond)
	if err == nil {
		t.Fatal("SyncWithTimeout with expired timeout should fail")
	}
}

func TestDDPTrainerTensorTooLarge(t *testing.T) {
	limits := DefaultResourceLimits()
	limits.MaxTensorElements = 10
	engine := NewCollectiveEngine(0, 4, limits)
	ddp := NewDDPTrainer(engine, 0, 4, limits)

	grads := make([]float32, 100)

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	_, err := ddp.AllReduceGradients(ctx, grads)
	if err == nil {
		t.Fatal("AllReduceGradients with too many elements should fail")
	}
	if !IsResourceLimit(err) {
		t.Fatalf("expected ResourceLimitError, got %v", err)
	}
}
