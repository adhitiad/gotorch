package extension

import (
	"context"
	"errors"
	"fmt"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

type lifecycleTestOperator struct {
	*testOperator
	name     string
	events   *[]string
	initErr  error
	closeErr error
	panicOn  string
}

func (o *lifecycleTestOperator) Init(context.Context) error {
	*o.events = append(*o.events, "init:"+o.name)
	if o.panicOn == "init" {
		panic("init panic")
	}
	return o.initErr
}

func (o *lifecycleTestOperator) Close(context.Context) error {
	*o.events = append(*o.events, "close:"+o.name)
	if o.panicOn == "close" {
		panic("close panic")
	}
	return o.closeErr
}

func newLifecycleOperator(name string, events *[]string) *lifecycleTestOperator {
	descriptor := validOperatorDescriptor()
	descriptor.Name = "demo." + name
	return &lifecycleTestOperator{
		testOperator: &testOperator{descriptor: descriptor},
		name:         name,
		events:       events,
	}
}

func TestOperatorRegistryLifecycleOrder(t *testing.T) {
	var events []string
	first := newLifecycleOperator("first", &events)
	second := newLifecycleOperator("second", &events)
	registry := NewOperatorRegistry()
	extension := operatorExtensionFor(first, second)
	for _, operator := range extension.operators {
		if err := registry.RegisterOperator(extension, operator); err != nil {
			t.Fatal(err)
		}
	}
	if err := registry.Init(context.Background()); err != nil {
		t.Fatalf("Init: %v", err)
	}
	if got := fmt.Sprint(events); got != "[init:first init:second]" {
		t.Fatalf("events after init = %v", events)
	}
	if err := registry.Init(context.Background()); err != nil {
		t.Fatalf("second Init: %v", err)
	}
	if len(events) != 2 {
		t.Fatalf("idempotent Init re-ran hooks: %v", events)
	}
	if _, err := registry.InferOperator("demo.first", []TensorType{{DType: dtype.Float32, Dims: []int64{2, 3}}}); err != nil {
		t.Fatalf("infer after init: %v", err)
	}

	extra := validOperatorDescriptor()
	extra.Name = "demo.extra"
	if err := registry.RegisterOperator(extension, &testOperator{descriptor: extra}); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("register after init error = %v", err)
	}
	if err := registry.Close(context.Background()); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if got := fmt.Sprint(events); got != "[init:first init:second close:second close:first]" {
		t.Fatalf("events after close = %v", events)
	}
	if err := registry.Close(context.Background()); err != nil {
		t.Fatalf("second Close: %v", err)
	}
	if len(events) != 4 {
		t.Fatalf("idempotent Close re-ran hooks: %v", events)
	}
	if _, err := registry.InferOperator("demo.first", []TensorType{{DType: dtype.Float32, Dims: []int64{2, 3}}}); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("infer after close error = %v", err)
	}
}

func TestOperatorRegistryInitRollback(t *testing.T) {
	var events []string
	first := newLifecycleOperator("first", &events)
	second := newLifecycleOperator("second", &events)
	second.initErr = errors.New("cannot start")
	registry := NewOperatorRegistry()
	extension := operatorExtensionFor(first, second)
	for _, operator := range extension.operators {
		if err := registry.RegisterOperator(extension, operator); err != nil {
			t.Fatal(err)
		}
	}
	err := registry.Init(context.Background())
	if !errors.Is(err, ErrExtensionLifecycle) {
		t.Fatalf("Init error = %v, want ErrExtensionLifecycle", err)
	}
	if got := fmt.Sprint(events); got != "[init:first init:second close:first]" {
		t.Fatalf("rollback events = %v", events)
	}
	second.initErr = nil
	if err := registry.Init(context.Background()); err != nil {
		t.Fatalf("retry Init: %v", err)
	}
	if err := registry.Close(context.Background()); err != nil {
		t.Fatalf("Close: %v", err)
	}
}

func TestOperatorRegistryLifecyclePanicAndContext(t *testing.T) {
	var events []string
	panicking := newLifecycleOperator("panicking", &events)
	panicking.panicOn = "init"
	registry := NewOperatorRegistry()
	extension := operatorExtensionFor(panicking)
	if err := registry.RegisterOperator(extension, panicking); err != nil {
		t.Fatal(err)
	}
	if err := registry.Init(context.Background()); !errors.Is(err, ErrExtensionLifecycle) {
		t.Fatalf("panic Init error = %v", err)
	}

	canceled, cancel := context.WithCancel(context.Background())
	cancel()
	if err := registry.Init(canceled); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled Init error = %v", err)
	}

	var nilContext context.Context
	if err := registry.Init(nilContext); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil context error = %v", err)
	}
	if err := registry.Close(nilContext); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil close context error = %v", err)
	}
	if err := registry.Close(context.Background()); err != nil {
		t.Fatalf("Close after failed Init: %v", err)
	}
}
