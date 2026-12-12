package gateway

import (
	"context"
	"strings"
	"testing"
	"time"
)

type panicChatExecutor struct{}

func (panicChatExecutor) Chat(context.Context, CapabilityDescriptor, string, int, string) (string, Usage, error) {
	panic("chat-backend-boom-42")
}

func (panicChatExecutor) ChatStream(context.Context, CapabilityDescriptor, string, int, string, func(string) error) (Usage, error) {
	panic("chat-backend-boom-42")
}

func (panicChatExecutor) Embed(context.Context, CapabilityDescriptor, []string) ([][]float64, error) {
	panic("chat-backend-boom-42")
}

type panicEmbedBackend struct{}

func (panicEmbedBackend) Embed(context.Context, []string) ([][]float64, error) {
	panic("embed-backend-boom-42")
}

// Regresi D2-6: panic executor pada goroutine internal Router
// harus menjadi error satu job (dapat di-retry/failover), bukan
// membunuh seluruh proses gateway.
func TestRouterExecutorPanicBecomesJobError(t *testing.T) {
	fx := newRouterFixture(t, RouterConfig{
		Policy:    PolicyWorkersOnly,
		Executors: map[string]WorkerExecutor{"worker-1": panicChatExecutor{}},
	})
	fx.registerWorker(t, "worker-1", nil)

	type outcome struct {
		err error
	}
	done := make(chan outcome, 1)
	go func() {
		_, err := fx.router.Execute(context.Background(), chatReq("hello"))
		done <- outcome{err: err}
	}()
	select {
	case out := <-done:
		if out.err == nil || !strings.Contains(out.err.Error(), "chat-backend-boom-42") {
			t.Fatalf("Execute err = %v, want error memuat panic backend", out.err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Execute did not return after executor panic")
	}

	// Router tetap hidup: Stop bersih tanpa hang.
	stopCtx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	if err := fx.router.Stop(stopCtx); err != nil {
		t.Fatalf("Stop after panic: %v", err)
	}
}

// Regresi D2-6: panic backend EmbedBatcher pada goroutine batch
// harus menjadi error per item, bukan crash proses.
func TestEmbedBatcherBackendPanicBecomesItemError(t *testing.T) {
	batcher, err := NewEmbedBatcher(panicEmbedBackend{}, BatcherConfig{MaxBatchSize: 2, Window: time.Hour})
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	errCh := make(chan error, 1)
	go func() {
		_, err := batcher.EmbedOne(ctx, "x")
		errCh <- err
	}()
	// Item kedua memicu flush segera (MaxBatchSize=2) ke goroutine batch.
	go func() {
		_, _ = batcher.EmbedOne(ctx, "y")
	}()
	select {
	case err := <-errCh:
		if err == nil || !strings.Contains(err.Error(), "embed-backend-boom-42") {
			t.Fatalf("EmbedOne err = %v, want error memuat panic backend", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("EmbedOne did not return after backend panic")
	}
}
