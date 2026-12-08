package registry

import (
	"context"
	"os"
	"path/filepath"
	"testing"
)

func TestLocalProviderAliasPinAndGC(t *testing.T) {
	root := t.TempDir()
	p, err := NewLocalProvider(root, DefaultLimits())
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	e1 := Entry{Name: "demo-model", Version: "1.0.0", Directory: "models/demo-model/rev1", Description: "d", Revision: "rev1"}
	e2 := Entry{Name: "demo-modelb", Version: "1.0.0", Directory: "models/demo-modelb/rev2", Description: "d", Revision: "rev2"}
	if err := p.Publish(ctx, e1); err != nil {
		t.Fatal(err)
	}
	if err := p.Publish(ctx, e2); err != nil {
		t.Fatal(err)
	}
	if err := p.SetAlias(ctx, "stable", "demo-model"); err != nil {
		t.Fatal(err)
	}
	got, ok, err := p.Resolve(ctx, "stable")
	if err != nil || !ok || got.Name != "demo-model" {
		t.Fatalf("resolve=%+v ok=%v err=%v", got, ok, err)
	}
	if err := p.RollbackAlias(ctx, "stable", "demo-modelb"); err != nil {
		t.Fatal(err)
	}
	got, _, _ = p.Resolve(ctx, "stable")
	if got.Name != "demo-modelb" {
		t.Fatalf("rollback got=%+v", got)
	}

	if err := p.PinRevision(ctx, "demo-model", "rev1"); err != nil {
		t.Fatal(err)
	}
	pins, err := p.ListPins(ctx)
	if err != nil || len(pins) != 1 {
		t.Fatalf("pins=%v err=%v", pins, err)
	}

	// create orphan dir
	orphan := filepath.Join(root, "models", "old", "rev-old")
	if err := os.MkdirAll(orphan, 0o755); err != nil {
		t.Fatal(err)
	}
	// create active dir
	active := filepath.Join(root, "models", "demo-model", "rev-active")
	if err := os.MkdirAll(active, 0o755); err != nil {
		t.Fatal(err)
	}
	res, err := p.GarbageCollect(ctx, []string{"rev-active"})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(orphan); !os.IsNotExist(err) {
		t.Fatalf("orphan should be removed, err=%v", err)
	}
	if _, err := os.Stat(active); err != nil {
		t.Fatalf("active should be kept: %v", err)
	}
	_ = res
}
