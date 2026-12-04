package distributed

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"net"
	"os"
	"os/exec"
	"strconv"
	"testing"
	"time"
)

func TestMultiProcessDDPNetworkTransport(t *testing.T) {
	if os.Getenv("GOTORCH_DDP_WORKER") == "1" {
		t.Skip("worker subprocess")
	}
	if testing.Short() {
		t.Skip("multi-process integration test dilewati pada -short")
	}

	// Alokasikan port dengan mendengarkan sementara.
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	addr0 := ln.Addr().String()
	ln.Close()
	ln2, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	addr1 := ln2.Addr().String()
	ln2.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	cmd0 := exec.CommandContext(ctx, os.Args[0], "-test.run=^TestDDPWorkerProcess$", "-test.count=1")
	cmd0.Env = append(os.Environ(),
		"GOTORCH_DDP_WORKER=1",
		"GOTORCH_DDP_RANK=0",
		"GOTORCH_DDP_ADDR="+addr0,
		"GOTORCH_DDP_PEER_RANK=1",
		"GOTORCH_DDP_PEER_ADDR="+addr1,
	)
	cmd1 := exec.CommandContext(ctx, os.Args[0], "-test.run=^TestDDPWorkerProcess$", "-test.count=1")
	cmd1.Env = append(os.Environ(),
		"GOTORCH_DDP_WORKER=1",
		"GOTORCH_DDP_RANK=1",
		"GOTORCH_DDP_ADDR="+addr1,
		"GOTORCH_DDP_PEER_RANK=0",
		"GOTORCH_DDP_PEER_ADDR="+addr0,
	)

	var out0, out1 bytes.Buffer
	cmd0.Stdout = &out0
	cmd0.Stderr = &out0
	cmd1.Stdout = &out1
	cmd1.Stderr = &out1

	if err := cmd0.Start(); err != nil {
		t.Fatalf("start worker 0: %v", err)
	}
	if err := cmd1.Start(); err != nil {
		t.Fatalf("start worker 1: %v", err)
	}

	err0 := cmd0.Wait()
	err1 := cmd1.Wait()
	if err0 != nil || err1 != nil {
		t.Fatalf("worker 0 err=%v\n%s\n---\nworker 1 err=%v\n%s", err0, out0.String(), err1, out1.String())
	}
}

// TestDDPWorkerProcess dijalankan sebagai subprocess oleh TestMultiProcessDDPNetworkTransport.
func TestDDPWorkerProcess(t *testing.T) {
	if os.Getenv("GOTORCH_DDP_WORKER") != "1" {
		t.Skip("bukan subprocess worker")
	}

	rank, _ := strconv.Atoi(os.Getenv("GOTORCH_DDP_RANK"))
	addr := os.Getenv("GOTORCH_DDP_ADDR")
	peerRank, _ := strconv.Atoi(os.Getenv("GOTORCH_DDP_PEER_RANK"))
	peerAddr := os.Getenv("GOTORCH_DDP_PEER_ADDR")

	self := WorkerID(fmt.Sprintf("w%d", rank))
	peer := WorkerID(fmt.Sprintf("w%d", peerRank))

	tr, err := NewTCPTransport(TCPTransportConfig{
		Self:   self,
		Listen: addr,
		Peers: map[WorkerID]string{
			peer: peerAddr,
		},
		AllowInsecure: true, // loopback example test
	})
	if err != nil {
		t.Fatalf("NewTCPTransport: %v", err)
	}
	defer tr.Close()

	// Beri waktu listener siap
	time.Sleep(200 * time.Millisecond)

	// Training sederhana 2-worker: model linear y = w*x, loss MSE, SGD manual.
	// Setiap worker punya data berbeda, gradient di-allreduce via TCPTransport.
	// Parameter harus sama di semua worker (broadcast awal pada DDP nyata).
	w := 1.0
	lr := 0.01
	steps := 300

	// Data: y = 2*x
	xs := []float64{1.0, 2.0, 3.0, 4.0}
	if rank == 1 {
		xs = []float64{2.0, 3.0, 4.0, 5.0}
	}

	for step := 0; step < steps; step++ {
		// Hitung gradien lokal
		grad := 0.0
		for _, x := range xs {
			pred := w * x
			target := 2.0 * x
			// d/dw MSE = 2*(pred-target)*x / N
			grad += 2.0 * (pred - target) * x / float64(len(xs))
		}

		// Kirim gradien lokal ke peer
		payload := make([]byte, 16)
		binary.LittleEndian.PutUint64(payload[0:8], math.Float64bits(grad))
		binary.LittleEndian.PutUint64(payload[8:16], uint64(len(xs)))
		msg := &Message{
			Version:   1,
			Type:      MsgTypeCollective,
			RunID:     RunID("ddp-example"),
			WorkerID:  self,
			Rank:      uint32(rank),
			Epoch:     uint64(step),
			Sequence:  uint64(step + 1),
			Timestamp: time.Now(),
			Payload:   payload,
		}
		var sendErr error
		for retry := 0; retry < 20; retry++ {
			sendErr = tr.Send(context.Background(), peer, msg)
			if sendErr == nil {
				break
			}
			time.Sleep(100 * time.Millisecond)
		}
		if sendErr != nil {
			t.Fatalf("Send step %d: %v", step, sendErr)
		}

		// Terima gradien dari peer
		recvCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		recv, err := tr.Recv(recvCtx)
		cancel()
		if err != nil {
			t.Fatalf("Recv step %d: %v", step, err)
		}
		if len(recv.Payload) < 16 {
			t.Fatalf("payload terlalu pendek: %d", len(recv.Payload))
		}
		peerGrad := math.Float64frombits(binary.LittleEndian.Uint64(recv.Payload[0:8]))

		// All-reduce rata-rata (count sama, weighting sama)
		avgGrad := (grad + peerGrad) / 2.0
		w -= lr * avgGrad
	}

	// Kedua worker harus konvergen ke w ~ 2.0
	if math.Abs(w-2.0) > 0.05 {
		t.Fatalf("rank %d: w=%v, want ~2.0", rank, w)
	}
}
func TestTCPTransportCloseAndCancel(t *testing.T) {
	tr, err := NewTCPTransport(TCPTransportConfig{
		Self:          "w0",
		Listen:        "127.0.0.1:0",
		Peers:         map[WorkerID]string{"w1": "127.0.0.1:1"},
		AllowInsecure: true, // loopback example test
	})
	if err != nil {
		t.Fatalf("NewTCPTransport: %v", err)
	}

	// Close idempotent
	if err := tr.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if err := tr.Close(); err != nil {
		t.Fatalf("Close second: %v", err)
	}

	// Send/Recv after close
	msg := &Message{Version: 1, Type: MsgTypeHeartbeat, RunID: "r", WorkerID: "w0", Rank: 0, Epoch: 1, Sequence: 1, Timestamp: time.Now(), Payload: []byte{1}}
	if err := tr.Send(context.Background(), "w1", msg); err == nil {
		t.Fatal("Send after close should fail")
	}
	if _, err := tr.Recv(context.Background()); err == nil {
		t.Fatal("Recv after close should fail")
	}

	// Recv respects cancellation
	tr2, err := NewTCPTransport(TCPTransportConfig{Self: "w0", Listen: "127.0.0.1:0", AllowInsecure: true})
	if err != nil {
		t.Fatalf("NewTCPTransport: %v", err)
	}
	defer tr2.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	if _, err := tr2.Recv(ctx); err == nil {
		t.Fatal("Recv should fail on cancel")
	}
}
