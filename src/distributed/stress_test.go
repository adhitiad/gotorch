//go:build stress

package distributed

import (
	"context"
	"errors"
	"os"
	"runtime"
	"strconv"
	"sync"
	"testing"
	"time"
)

func stressIterations(t *testing.T) int {
	t.Helper()
	raw := os.Getenv("GOTORCH_STRESS_ITERATIONS")
	if raw == "" {
		return 1000
	}
	iterations, err := strconv.Atoi(raw)
	if err != nil || iterations < 1 {
		t.Fatalf("GOTORCH_STRESS_ITERATIONS must be a positive integer, got %q", raw)
	}
	return iterations
}

func waitForBaseline(t *testing.T, baseline int) {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	for {
		runtime.GC()
		if current := runtime.NumGoroutine(); current <= baseline+2 {
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("goroutines did not return: baseline=%d current=%d", baseline, runtime.NumGoroutine())
		}
		time.Sleep(10 * time.Millisecond)
	}
}

func stressMessage() *Message {
	return &Message{
		Version:   1,
		Type:      MsgTypeHeartbeat,
		RunID:     "stress-run",
		WorkerID:  "worker-1",
		Rank:      1,
		Epoch:     1,
		Sequence:  1,
		Timestamp: time.Now(),
		Payload:   []byte("stress-payload"),
	}
}

func TestStressMessageCodecChurn(t *testing.T) {
	iterations := stressIterations(t)
	for index := 0; index < iterations; index++ {
		original := stressMessage()
		wire, err := original.MarshalBinary()
		if err != nil {
			t.Fatalf("MarshalBinary at %d: %v", index, err)
		}
		var decoded Message
		if err := decoded.UnmarshalBinary(wire); err != nil {
			t.Fatalf("UnmarshalBinary at %d: %v", index, err)
		}
		if decoded.RunID != original.RunID || decoded.WorkerID != original.WorkerID {
			t.Fatalf("identity changed at %d: %+v", index, decoded)
		}
		if string(decoded.Payload) != string(original.Payload) {
			t.Fatalf("payload changed at %d", index)
		}
		wire[len(wire)-1] ^= 0xff
		if string(decoded.Payload) != string(original.Payload) {
			t.Fatalf("decoded payload aliases wire buffer at %d", index)
		}
	}
}

func TestStressNoopTransportConcurrentShutdown(t *testing.T) {
	iterations := stressIterations(t)
	cycles := iterations / 50
	if cycles < 1 {
		cycles = 1
	}

	for cycle := 0; cycle < cycles; cycle++ {
		baseline := runtime.NumGoroutine()
		transport := NewNoopTransport(16)
		ctx := context.Background()
		const senders = 4
		const receivers = 4
		var wg sync.WaitGroup

		for index := 0; index < receivers; index++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for {
					if _, err := transport.Recv(ctx); err != nil {
						return
					}
				}
			}()
		}
		for index := 0; index < senders; index++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for sent := 0; sent < 64; sent++ {
					if err := transport.Send(ctx, "worker-1", stressMessage()); err != nil {
						return
					}
				}
			}()
		}

		runtime.Gosched()
		if err := transport.Close(); err != nil {
			t.Fatalf("Close at cycle %d: %v", cycle, err)
		}
		if err := transport.Close(); err != nil {
			t.Fatalf("second Close at cycle %d: %v", cycle, err)
		}
		wg.Wait()
		if err := transport.Send(ctx, "worker-1", stressMessage()); err == nil {
			t.Fatalf("Send after Close succeeded at cycle %d", cycle)
		}
		if _, err := transport.Recv(ctx); err == nil {
			t.Fatalf("Recv after Close succeeded at cycle %d", cycle)
		}
		waitForBaseline(t, baseline)
	}
}

func TestStressCollectiveCancellationCleanup(t *testing.T) {
	iterations := stressIterations(t)
	engine := NewCollectiveEngine(0, 1, DefaultResourceLimits())
	tensor := &Tensor{Data: make([]byte, 32), DType: "float32", Shape: []int64{8}}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	baseline := runtime.NumGoroutine()
	for index := 0; index < iterations; index++ {
		if _, err := engine.Broadcast(ctx, tensor, 0); !errors.Is(err, context.Canceled) {
			t.Fatalf("Broadcast at %d returned %v", index, err)
		}
	}
	waitForBaseline(t, baseline)

	engine.mu.Lock()
	defer engine.mu.Unlock()
	if len(engine.pending) != 0 || len(engine.results) != 0 || len(engine.done) != 0 {
		t.Fatalf("collective state leaked: pending=%d results=%d done=%d",
			len(engine.pending), len(engine.results), len(engine.done))
	}
}
