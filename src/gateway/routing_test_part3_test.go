package gateway

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"testing"
	"time"
)

func TestEmbedBatcherCoalescingWindowAndCancel(t *testing.T) {
	backend := &recordingEmbedBackend{}
	batcher, err := NewEmbedBatcher(backend, BatcherConfig{MaxBatchSize: 3, Window: time.Hour})
	if err != nil {
		t.Fatal(err)
	}
	// Tiga pemanggil konkuren, flush karena ukuran batch.
	var wg sync.WaitGroup
	results := make([][]float64, 3)
	errsSlot := make([]error, 3)
	inputs := []string{"a", "bb", "ccc"}
	for i, in := range inputs {
		wg.Add(1)
		go func(i int, in string) {
			defer wg.Done()
			results[i], errsSlot[i] = batcher.EmbedOne(context.Background(), in)
		}(i, in)
	}
	wg.Wait()
	for i := range inputs {
		if errsSlot[i] != nil {
			t.Fatal(errsSlot[i])
		}
		if len(results[i]) != 1 || results[i][0] != float64(len(inputs[i])) {
			t.Fatalf("hasil %d=%v untuk input %q", i, results[i], inputs[i])
		}
	}
	batches := backend.recorded()
	if len(batches) != 1 || len(batches[0]) != 3 {
		t.Fatalf("batches=%v want satu panggilan 3 input", batches)
	}

	// Jendela waktu memflush batch yang belum penuh.
	backend2 := &recordingEmbedBackend{}
	b2, err := NewEmbedBatcher(backend2, BatcherConfig{MaxBatchSize: 10, Window: 30 * time.Millisecond})
	if err != nil {
		t.Fatal(err)
	}
	vec, err := b2.EmbedOne(context.Background(), "hello")
	if err != nil || len(vec) != 1 || vec[0] != 5 {
		t.Fatalf("vec=%v err=%v", vec, err)
	}
	if batches := backend2.recorded(); len(batches) != 1 || len(batches[0]) != 1 {
		t.Fatalf("batches window=%v", batches)
	}

	// Item yang ctx-nya batal saat antre tidak mencapai backend.
	backend3 := &recordingEmbedBackend{}
	b3, err := NewEmbedBatcher(backend3, BatcherConfig{MaxBatchSize: 2, Window: time.Hour})
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancelled := make(chan error, 1)
	go func() {
		_, err := b3.EmbedOne(ctx, "dibatalkan-panjang")
		cancelled <- err
	}()
	waitFor(t, "item pertama antre", func() bool {
		b3.mu.Lock()
		defer b3.mu.Unlock()
		return len(b3.pending) == 1
	})
	cancel()
	if err := <-cancelled; !errors.Is(err, context.Canceled) {
		t.Fatalf("cancel err=%v", err)
	}
	var wg2 sync.WaitGroup
	for _, in := range []string{"x", "yy"} {
		wg2.Add(1)
		go func(in string) {
			defer wg2.Done()
			_, _ = b3.EmbedOne(context.Background(), in)
		}(in)
	}
	wg2.Wait()
	batches = backend3.recorded()
	if len(batches) != 1 || len(batches[0]) != 2 {
		t.Fatalf("batches setelah cancel=%v want satu batch 2 input baik", batches)
	}
	for _, in := range batches[0] {
		if in == "dibatalkan-panjang" {
			t.Fatal("input batal mencapai backend")
		}
	}
}

func TestRouterEmbedBatchingCoalescesWorkers(t *testing.T) {
	worker := newFakeWorkerExec()
	fx := newRouterFixture(t, RouterConfig{
		Policy:        PolicyWorkersOnly,
		Executors:     map[string]WorkerExecutor{"worker-1": worker},
		EmbedBatching: &BatcherConfig{MaxBatchSize: 3, Window: time.Hour},
	})
	fx.registerWorker(t, "worker-1", nil)

	var wg sync.WaitGroup
	errsSlot := make([]error, 3)
	for i := 0; i < 3; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			_, errsSlot[i] = fx.router.Execute(context.Background(), RouteRequest{
				ModelID: "demo-model", Task: TaskEmbeddings, Inputs: []string{fmt.Sprint("in", i)},
			})
		}(i)
	}
	wg.Wait()
	for i, err := range errsSlot {
		if err != nil {
			t.Fatalf("req %d: %v", i, err)
		}
	}
	batches := worker.batches()
	if len(batches) != 1 || len(batches[0]) != 3 {
		t.Fatalf("worker embed batches=%v want satu batch 3 input", batches)
	}
}

func TestRouterConfigValidation(t *testing.T) {
	if _, err := NewRouter(RouterConfig{Policy: "ngasal"}); err == nil {
		t.Fatal("policy tak dikenal harus ditolak")
	}
	if _, err := NewRouter(RouterConfig{Policy: PolicyWorkersOnly}); err == nil {
		t.Fatal("workers_only tanpa direktori harus ditolak")
	}
	if _, err := NewRouter(RouterConfig{Policy: PolicyLocalOnly, Local: map[string]LocalBackend{"bad id": {Chat: &fakeChat{}}}}); err == nil {
		t.Fatal("local id invalid harus ditolak")
	}
	route := chatReq("x")
	route.QueueKey = "k"
	if _, err := newRouterFixture(t, RouterConfig{}).router.Execute(context.Background(), RouteRequest{ModelID: "demo-model", Task: TaskChat}); err == nil {
		t.Fatal("chat tanpa prompt/max_tokens harus ditolak")
	}
}
