package distributed

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"testing"
	"time"
)

// loopHub merutekan pesan antar transport dalam satu proses untuk menguji
// NetworkCollectiveEngine tanpa membuka socket.
type loopHub struct {
	mu     sync.Mutex
	queues map[WorkerID]chan *Message
}

func newLoopHub(workers []WorkerID, buffer int) *loopHub {
	hub := &loopHub{queues: make(map[WorkerID]chan *Message, len(workers))}
	for _, worker := range workers {
		hub.queues[worker] = make(chan *Message, buffer)
	}
	return hub
}

type loopTransport struct {
	hub     *loopHub
	self    WorkerID
	inbound chan *Message
	done    chan struct{}
	once    sync.Once
}

func (h *loopHub) transport(self WorkerID) *loopTransport {
	return &loopTransport{hub: h, self: self, inbound: h.queues[self], done: make(chan struct{})}
}

func (t *loopTransport) Send(ctx context.Context, target WorkerID, msg *Message) error {
	if err := msg.Validate(); err != nil {
		return err
	}
	t.hub.mu.Lock()
	queue, ok := t.hub.queues[target]
	t.hub.mu.Unlock()
	if !ok {
		return fmt.Errorf("loop transport: unknown target %q", target)
	}
	select {
	case queue <- msg:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	case <-t.done:
		return errors.New("loop transport closed")
	}
}

func (t *loopTransport) Recv(ctx context.Context) (*Message, error) {
	select {
	case msg := <-t.inbound:
		return msg, nil
	case <-ctx.Done():
		return nil, ctx.Err()
	case <-t.done:
		return nil, errors.New("loop transport closed")
	}
}

func (t *loopTransport) Close() error {
	t.once.Do(func() { close(t.done) })
	return nil
}

// runLoopCollectiveRanks menjalankan fn pada setiap rank secara bersamaan
// dengan transport in-memory. Error pertama membatalkan rank lain.
func runLoopCollectiveRanks(t *testing.T, world int, limits ResourceLimits, fn func(context.Context, uint32, *NetworkCollectiveEngine) error) {
	t.Helper()
	workers := make([]WorkerID, world)
	for rank := range workers {
		workers[rank] = WorkerID(fmt.Sprintf("w%d", rank))
	}
	hub := newLoopHub(workers, 4096)
	engines := make([]*NetworkCollectiveEngine, world)
	transports := make([]*loopTransport, world)
	for rank := 0; rank < world; rank++ {
		transport := hub.transport(workers[rank])
		transports[rank] = transport
		engine, err := NewNetworkCollectiveEngine(NetworkCollectiveConfig{
			Self:      workers[rank],
			Rank:      uint32(rank),
			WorldSize: uint32(world),
			Workers:   workers,
			RunID:     "loop-collective-test",
			Epoch:     1,
			Limits:    limits,
			Transport: transport,
		})
		if err != nil {
			t.Fatalf("rank %d: NewNetworkCollectiveEngine: %v", rank, err)
		}
		engines[rank] = engine
	}
	defer func() {
		for _, transport := range transports {
			_ = transport.Close()
		}
	}()

	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	runCtx, runCancel := context.WithCancel(ctx)
	defer runCancel()

	results := make(chan error, world)
	var waitGroup sync.WaitGroup
	for rank := range engines {
		rank := rank
		waitGroup.Add(1)
		go func() {
			defer waitGroup.Done()
			err := fn(runCtx, uint32(rank), engines[rank])
			if err != nil {
				runCancel()
			}
			results <- err
		}()
	}
	waitGroup.Wait()
	close(results)
	for err := range results {
		if err != nil && !errors.Is(err, context.Canceled) {
			t.Errorf("rank gagal: %v", err)
		}
	}
}

func float64Tensor(values []float64) *Tensor {
	return &Tensor{Data: float64sToBytes(values), DType: "float64", Shape: []int64{int64(len(values))}}
}

func checkFloat64s(label string, got, want []float64, tolerance float64) error {
	if len(got) != len(want) {
		return fmt.Errorf("%s: panjang %d, want %d", label, len(got), len(want))
	}
	for i := range want {
		if diff := got[i] - want[i]; diff > tolerance || diff < -tolerance {
			return fmt.Errorf("%s: elemen %d = %v, want %v", label, i, got[i], want[i])
		}
	}
	return nil
}
