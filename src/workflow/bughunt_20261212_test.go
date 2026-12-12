package workflow

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

func panickingNodeDef() *Definition {
	return &Definition{
		Name: "panicwf", Version: "1",
		Nodes: []Node{
			testNode("bad", NodeTransform, nil, TransformFunc(func(in NodeInput) (any, error) {
				panic("handler boom")
			})),
		},
	}
}

// Regresi bug-hunt 2026-12-12: panic pada Node.Handler tidak boleh
// merambat keluar engine. Jalur sekuensial harus mengembalikan
// *RunError, jalur paralel (goroutine node) dan stream tidak boleh
// membunuh proses.
func TestEngineHandlerPanicSequentialRecovered(t *testing.T) {
	_, err := NewEngine().Run(context.Background(), panickingNodeDef(), nil, RunOptions{})
	if err == nil {
		t.Fatal("panicking handler must produce an error, got nil")
	}
	var runErr *RunError
	if !errors.As(err, &runErr) || runErr.NodeID != "bad" {
		t.Fatalf("err = %+v, want *RunError node bad", err)
	}
	if !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("err = %v, want ErrInvalidState wrapping panic", err)
	}
}

func TestEngineHandlerPanicParallelRecovered(t *testing.T) {
	def := &Definition{
		Name: "panicpar", Version: "1",
		Nodes: []Node{
			testNode("bad", NodeTransform, nil, TransformFunc(func(in NodeInput) (any, error) {
				panic("parallel handler boom")
			})),
			testNode("ok", NodeTransform, nil, identityHandler),
		},
	}
	_, err := NewEngine().Run(context.Background(), def, nil, RunOptions{Budget: Budget{MaxConcurrent: 2}})
	if err == nil {
		t.Fatal("panicking parallel handler must produce an error, got nil")
	}
	var runErr *RunError
	if !errors.As(err, &runErr) || runErr.NodeID != "bad" {
		t.Fatalf("err = %+v, want *RunError node bad", err)
	}
}

func TestEngineHandlerPanicStreamRecovered(t *testing.T) {
	stream, err := NewEngine().Stream(context.Background(), panickingNodeDef(), nil, RunOptions{}, 0)
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Cancel()
	// Baca event sampai tertutup agar goroutine engine tidak macet.
	for range stream.Events {
	}
	select {
	case result := <-stream.Done:
		if result.Err == nil {
			t.Fatal("stream result err must be non-nil for panicking handler")
		}
	case <-time.After(2 * time.Second):
		t.Fatal("stream Done never delivered after handler panic")
	}
}
