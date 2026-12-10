package gateway_test

import (
	"context"
	"fmt"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/gateway"
)

// countingEmbedBackend mencatat konkurensi maksimum panggilan Embed
// yang benar-benar berjalan bersamaan.
type countingEmbedBackend struct {
	cur atomic.Int64
	max atomic.Int64
}

func (b *countingEmbedBackend) Embed(_ context.Context, inputs []string) ([][]float64, error) {
	cur := b.cur.Add(1)
	defer b.cur.Add(-1)
	for {
		old := b.max.Load()
		if cur <= old || b.max.CompareAndSwap(old, cur) {
			break
		}
	}
	time.Sleep(100 * time.Millisecond)
	out := make([][]float64, len(inputs))
	for i := range inputs {
		out[i] = []float64{float64(len(inputs[i]))}
	}
	return out, nil
}

// Batch yang dipicu ukuran tidak boleh menjalankan panggilan backend
// tanpa batas secara paralel: goroutine batch yang menumpuk saat
// backend macet adalah kebocoran sumber daya.
func TestBughuntEmbedBatcherSerializesBackendCalls(t *testing.T) {
	backend := &countingEmbedBackend{}
	batcher, err := gateway.NewEmbedBatcher(backend, gateway.BatcherConfig{MaxBatchSize: 2})
	if err != nil {
		t.Fatal(err)
	}
	start := make(chan struct{})
	var wg sync.WaitGroup
	for i := 0; i < 6; i++ {
		wg.Add(1)
		go func(n int) {
			defer wg.Done()
			<-start
			if _, err := batcher.EmbedOne(context.Background(), fmt.Sprint(n)); err != nil {
				t.Errorf("EmbedOne: %v", err)
			}
		}(i)
	}
	close(start)
	wg.Wait()
	if got := backend.max.Load(); got != 1 {
		t.Fatalf("konkurensi backend maksimum=%d, want 1 (batch serial)", got)
	}
}

type blockingChatExecutor struct {
	started chan struct{}
	release chan struct{}
	once    sync.Once
}

func (e *blockingChatExecutor) Chat(_ context.Context, _ gateway.CapabilityDescriptor, _ string, _ int, _ string) (string, gateway.Usage, error) {
	e.once.Do(func() { close(e.started) })
	<-e.release // sengaja mengabaikan ctx seperti backend macet
	return "late", gateway.Usage{}, nil
}

func (e *blockingChatExecutor) ChatStream(_ context.Context, _ gateway.CapabilityDescriptor, _ string, _ int, _ string, _ func(string) error) (gateway.Usage, error) {
	return gateway.Usage{}, fmt.Errorf("unused")
}

func (e *blockingChatExecutor) Embed(_ context.Context, _ gateway.CapabilityDescriptor, _ []string) ([][]float64, error) {
	return nil, fmt.Errorf("unused")
}

// Stop dengan ctx harus kembali (dengan error ctx) sesudah deadline,
// bahkan bila executor berjalan mengabaikan cancellation — shutdown
// tidak boleh hang tanpa batas.
func TestBughuntRouterStopHonoursContextWithStuckExecutor(t *testing.T) {
	exec := &blockingChatExecutor{started: make(chan struct{}), release: make(chan struct{})}
	defer close(exec.release)

	verifier := gateway.VerifierFunc(func(context.Context, gateway.CapabilityDescriptor) error { return nil })
	dir, err := gateway.NewDirectory(verifier, nil, gateway.DirectoryOptions{})
	if err != nil {
		t.Fatal(err)
	}
	platform := runtime.GOOS + "/" + runtime.GOARCH
	if _, err := dir.Register(context.Background(), "", mpDescriptor("remote-worker", platform)); err != nil {
		t.Fatal(err)
	}
	if err := dir.MarkReady(context.Background(), "", "remote-worker", "demo-model"); err != nil {
		t.Fatal(err)
	}
	router, err := gateway.NewRouter(gateway.RouterConfig{
		Policy:    gateway.PolicyWorkersOnly,
		Directory: dir,
		Executors: map[string]gateway.WorkerExecutor{"remote-worker": exec},
	})
	if err != nil {
		t.Fatal(err)
	}

	go func() {
		_, _ = router.Execute(context.Background(), gateway.RouteRequest{
			ModelID: "demo-model", Task: gateway.TaskChat, Prompt: "ping", MaxTokens: 8,
		})
	}()
	<-exec.started

	stopCtx, stopCancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer stopCancel()
	stopped := make(chan error, 1)
	go func() { stopped <- router.Stop(stopCtx) }()
	select {
	case err := <-stopped:
		if err == nil {
			t.Fatal("Stop melaporkan sukses padahal executor masih macet")
		}
	case <-time.After(2 * time.Second):
		t.Fatal("Stop tidak kembali sesudah ctx habis (hang pada executor macet)")
	}

	// Stop kedua dengan ctx yang juga habis harus kembali, bukan
	// memblokir mengikuti Stop pertama.
	secondCtx, secondCancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer secondCancel()
	stopped2 := make(chan error, 1)
	go func() { stopped2 <- router.Stop(secondCtx) }()
	select {
	case <-stopped2:
	case <-time.After(2 * time.Second):
		t.Fatal("Stop kedua tidak kembali sesudah ctx habis")
	}
}
