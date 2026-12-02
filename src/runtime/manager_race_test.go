package runtime

import (
	"context"
	"sync"
	"testing"
)

type raceComponent struct{ name string }

func (c raceComponent) Name() string                { return c.name }
func (c raceComponent) Start(context.Context) error { return nil }
func (c raceComponent) Stop(context.Context) error  { return nil }

func TestManagerConcurrentState(t *testing.T) {
	mgr, err := NewManager(raceComponent{name: "a"}, raceComponent{name: "b"})
	if err != nil {
		t.Fatalf("NewManager: %v", err)
	}
	if err := mgr.Start(context.Background()); err != nil {
		t.Fatalf("Start: %v", err)
	}
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 200; j++ {
				_ = mgr.State().String()
			}
		}()
	}
	wg.Wait()
	if err := mgr.Close(context.Background()); err != nil {
		t.Fatalf("Close: %v", err)
	}
}
