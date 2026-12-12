package adapterproto

import (
	"context"
	"net"
	"sync/atomic"
	"testing"
	"time"
)

// Regression sesi bug-hunt 2026-12-12 (R1): jalur duplikat per-koneksi
// pada dispatch harus melepas klaim eksekusi global, bukan membocorkannya
// selamanya untuk kombinasi identity+tenant+operasi+requestID itu.
func TestDispatchDuplicateReleasesGlobalClaim(t *testing.T) {
	limits := DefaultLimits()
	var addCalls atomic.Int32
	s := &Server{
		limits: limits,
		sem:    make(chan struct{}, 4),
		cache:  make(map[string][]byte),
		handlers: map[string]Handler{
			"op.hang": func(ctx context.Context, call *Call) ([]TensorPayload, error) {
				<-ctx.Done()
				return nil, ctx.Err()
			},
			"op.add": func(ctx context.Context, call *Call) ([]TensorPayload, error) {
				addCalls.Add(1)
				return nil, nil
			},
		},
	}
	clientEnd, serverEnd := net.Pipe()
	defer clientEnd.Close()
	defer serverEnd.Close()
	state := &connState{
		writer:   &frameWriter{w: serverEnd, limits: limits},
		identity: "w1",
		inFlight: make(map[string]context.CancelFunc),
	}
	type frame struct {
		header  Header
		payload []byte
	}
	frames := make(chan frame, 16)
	go func() {
		for {
			h, p, err := readFrame(clientEnd, limits)
			if err != nil {
				return
			}
			frames <- frame{h, p}
		}
	}()
	nextFrame := func() frame {
		t.Helper()
		select {
		case f := <-frames:
			return f
		case <-time.After(5 * time.Second):
			t.Fatal("frame tidak tiba")
			return frame{}
		}
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	payload, err := encodeTensors([]TensorPayload{{Meta: TensorMeta{Shape: []int64{1}, DType: "float32", Layout: "contiguous"}, Data: []byte{0, 0, 0, 0}}})
	if err != nil {
		t.Fatalf("encodeTensors: %v", err)
	}
	s.dispatch(ctx, state, Header{Kind: KindCall, ProtocolVersion: ProtocolVersion, RequestID: "r1", Operation: "op.hang"}, payload)

	// Duplikat per-koneksi: requestID sama, operasi berbeda.
	s.dispatch(ctx, state, Header{Kind: KindCall, ProtocolVersion: ProtocolVersion, RequestID: "r1", Operation: "op.add"}, payload)
	if f := nextFrame(); f.header.Kind != KindError {
		t.Fatalf("duplikat harus KindError, dapat %+v", f.header)
	}
	s.mu.Lock()
	_, leaked := s.executing["w1\x00\x00op.add\x00r1"]
	s.mu.Unlock()
	if leaked {
		t.Fatal("klaim eksekusi global bocor pada jalur duplikat per-koneksi")
	}

	cancel()
	state.wg.Wait()
	// Tiriskan frame error hang yang dibatalkan sampai kanal tenang.
drain:
	for {
		select {
		case <-frames:
			continue
		case <-time.After(150 * time.Millisecond):
			break drain
		}
	}

	addCtx, addCancel := context.WithCancel(context.Background())
	defer addCancel()
	s.dispatch(addCtx, state, Header{Kind: KindCall, ProtocolVersion: ProtocolVersion, RequestID: "r1", Operation: "op.add"}, payload)
	if f := nextFrame(); f.header.Kind != KindResult {
		t.Fatalf("retry sesudah duplikat harus KindResult, dapat %+v", f.header)
	}
	if got := addCalls.Load(); got != 1 {
		t.Fatalf("handler add executions=%d, want 1", got)
	}
}
