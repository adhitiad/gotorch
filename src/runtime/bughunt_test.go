package runtime

import (
	"context"
	"errors"
	"sync/atomic"
	"testing"
)

type bughuntComponent struct {
	name          string
	startErr      error
	cancelOnStop  bool
	failFirstStop bool
	cancelOnStart context.CancelFunc
	started       atomic.Bool
	stopped       atomic.Bool
	stopCalls     atomic.Int32
}

func (c *bughuntComponent) Name() string { return c.name }

func (c *bughuntComponent) Start(ctx context.Context) error {
	if c.cancelOnStart != nil {
		c.cancelOnStart()
	}
	if c.startErr != nil {
		return c.startErr
	}
	c.started.Store(true)
	return nil
}

func (c *bughuntComponent) Stop(ctx context.Context) error {
	call := c.stopCalls.Add(1)
	if c.cancelOnStop {
		if err := ctx.Err(); err != nil {
			return err
		}
	}
	if c.failFirstStop && call == 1 {
		return errors.New("bughunt stop failure")
	}
	c.stopped.Store(true)
	return nil
}

// Bug hunt: rollback sesudah start batal tidak boleh memakai ctx yang
// sudah dibatalkan untuk Stop — komponen yang sudah start harus benar
// berhenti.
func TestBughuntRollbackStopsWithLiveContext(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	a := &bughuntComponent{name: "a", cancelOnStop: true}
	b := &bughuntComponent{name: "b", startErr: errors.New("b start boom"), cancelOnStart: cancel}
	mgr, err := NewManager(a, b)
	if err != nil {
		t.Fatal(err)
	}
	if err := mgr.Start(ctx); err == nil {
		t.Fatal("start must fail")
	}
	if !a.stopped.Load() {
		t.Fatal("component a was not stopped during rollback with cancelled startup ctx")
	}
}

// Bug hunt: Close dari StateFailed harus mencoba lagi menghentikan
// komponen yang Stop-nya gagal saat rollback, bukan menyerah diam-diam.
func TestBughuntCloseFromFailedRetriesStops(t *testing.T) {
	a := &bughuntComponent{name: "a", failFirstStop: true}
	b := &bughuntComponent{name: "b", startErr: errors.New("b start boom")}
	mgr, err := NewManager(a, b)
	if err != nil {
		t.Fatal(err)
	}
	if err := mgr.Start(context.Background()); err == nil {
		t.Fatal("start must fail")
	}
	if a.stopped.Load() {
		t.Fatal("a unexpectedly stopped despite first stop failure")
	}
	if err := mgr.Close(context.Background()); err != nil {
		t.Fatalf("Close retry: %v", err)
	}
	if !a.stopped.Load() {
		t.Fatal("component a never stopped: Close from Failed did not retry")
	}
	if a.stopCalls.Load() < 2 {
		t.Fatalf("stop calls=%d, want rollback attempt + close retry", a.stopCalls.Load())
	}
}
