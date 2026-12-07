package distributed

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"sort"
	"testing"
	"time"
)

func runMPAllReduceWorker(t *testing.T, cfg mpConfig) {
	t.Helper()
	transport, peers := newMPTransport(t, cfg)
	defer transport.Close()
	mpBarrier(t, cfg)

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()

	self := WorkerID(fmt.Sprintf("w%d", cfg.Rank))
	client := newMPCollectiveClient(transport, peers, self, uint32(cfg.Rank), cfg.World)
	var syncTotal time.Duration
	started := time.Now()
	for step := 0; step < cfg.Steps; step++ {
		value := float64(cfg.Rank+1) + 0.5*float64(step)
		local := make([]float64, cfg.Vector)
		for i := range local {
			local[i] = value * float64(i+1)
		}
		got, sync, err := client.AllReduce(ctx, local, uint64(step+1))
		if err != nil {
			t.Fatalf("all-reduce step %d: %v", step, err)
		}
		syncTotal += sync

		wantValue := (float64(cfg.World)+1)/2 + 0.5*float64(step)
		for i := range got {
			want := wantValue * float64(i+1)
			if math.Abs(got[i]-want) > 1e-9 {
				t.Fatalf("step %d elemen %d = %v, want %v", step, i, got[i], want)
			}
		}
	}
	writeMPResult(t, cfg.ResultFile, mpResult{
		Rank:    cfg.Rank,
		OK:      true,
		Elapsed: time.Since(started),
		Sync:    syncTotal,
	})
}

func runMPCalibrateWorker(t *testing.T, cfg mpConfig) {
	t.Helper()
	mpBarrier(t, cfg)
	const target = 100 * time.Millisecond
	const chunk = 10000

	var iterations uint64
	var sink uint64
	started := time.Now()
	for time.Since(started) < target {
		sink = mpWork(chunk, sink+1)
		iterations += chunk
	}
	writeMPResult(t, cfg.ResultFile, mpResult{
		Rank:       cfg.Rank,
		OK:         true,
		Elapsed:    time.Since(started),
		Iterations: iterations,
		Sink:       sink,
	})
}

func runMPScalingWorker(t *testing.T, cfg mpConfig) {
	t.Helper()
	perWorker := cfg.Work
	if perWorker > 0 {
		perWorker /= uint64(cfg.World)
	}
	if perWorker == 0 {
		perWorker = 1
	}

	var (
		transport *TCPTransport
		peers     []WorkerID
	)
	if cfg.World > 1 {
		transport, peers = newMPTransport(t, cfg)
		defer transport.Close()
	}
	mpBarrier(t, cfg)
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()

	self := WorkerID(fmt.Sprintf("w%d", cfg.Rank))
	var client *mpCollectiveClient
	if cfg.World > 1 {
		client = newMPCollectiveClient(transport, peers, self, uint32(cfg.Rank), cfg.World)
		// Warm-up membangun koneksi TCP di luar periode pengukuran.
		if _, _, err := client.AllReduce(ctx, make([]float64, cfg.Vector), 1); err != nil {
			t.Fatalf("warm-up all-reduce: %v", err)
		}
	}

	var (
		sink         uint64
		syncTotal    time.Duration
		computeTotal time.Duration
	)
	started := time.Now()
	for step := 0; step < cfg.Steps; step++ {
		computeStarted := time.Now()
		sink = mpWork(perWorker, sink+uint64(step)+1)
		computeTotal += time.Since(computeStarted)

		if cfg.World > 1 {
			local := make([]float64, cfg.Vector)
			for i := range local {
				local[i] = float64(cfg.Rank + 1)
			}
			_, sync, err := client.AllReduce(ctx, local, uint64(step+2))
			if err != nil {
				t.Fatalf("scaling all-reduce step %d: %v", step, err)
			}
			syncTotal += sync
		}
	}
	writeMPResult(t, cfg.ResultFile, mpResult{
		Rank:       cfg.Rank,
		OK:         true,
		Elapsed:    time.Since(started),
		Sync:       syncTotal,
		Compute:    computeTotal,
		Iterations: perWorker * uint64(cfg.Steps),
		Sink:       sink,
	})
}

func newMPTransport(t *testing.T, cfg mpConfig) (*TCPTransport, []WorkerID) {
	t.Helper()
	peers := make([]WorkerID, 0, cfg.World-1)
	peerAddrs := make(map[WorkerID]string, cfg.World-1)
	for rank := 0; rank < cfg.World; rank++ {
		if rank == cfg.Rank {
			continue
		}
		id := WorkerID(fmt.Sprintf("w%d", rank))
		peers = append(peers, id)
		peerAddrs[id] = cfg.Addrs[rank]
	}
	self := WorkerID(fmt.Sprintf("w%d", cfg.Rank))
	transportConfig := TCPTransportConfig{
		Self:          self,
		Listen:        cfg.Addrs[cfg.Rank],
		Peers:         peerAddrs,
		AllowInsecure: true, // loopback multi-process test
	}
	if cfg.TLS {
		tlsConfig, err := LoadTLSConfigFromFiles(cfg.CertFile, cfg.KeyFile, cfg.CAFile)
		if err != nil {
			t.Fatalf("LoadTLSConfigFromFiles: %v", err)
		}
		transportConfig.TLS = tlsConfig
		transportConfig.AllowInsecure = false
		transportConfig.Auth = explicitTestAuthenticator{}
	}
	transport, err := NewTCPTransport(transportConfig)
	if err != nil {
		t.Fatalf("NewTCPTransport: %v", err)
	}
	return transport, peers
}

type mpCollectiveClient struct {
	transport *TCPTransport
	peers     []WorkerID
	self      WorkerID
	rank      uint32
	world     int
	pending   map[uint64][]*Message
}

func newMPCollectiveClient(transport *TCPTransport, peers []WorkerID, self WorkerID, rank uint32, world int) *mpCollectiveClient {
	targets := append([]WorkerID(nil), peers...)
	sort.Slice(targets, func(i, j int) bool { return targets[i] < targets[j] })
	return &mpCollectiveClient{
		transport: transport,
		peers:     targets,
		self:      self,
		rank:      rank,
		world:     world,
		pending:   make(map[uint64][]*Message),
	}
}

func (c *mpCollectiveClient) AllReduce(ctx context.Context, values []float64, sequence uint64) ([]float64, time.Duration, error) {
	started := time.Now()
	message := &Message{
		Version:   1,
		Type:      MsgTypeCollective,
		RunID:     "multi-process-test",
		WorkerID:  c.self,
		Rank:      c.rank,
		Epoch:     1,
		Sequence:  sequence,
		Timestamp: time.Now(),
		Payload:   float64sToBytes(values),
	}
	for _, target := range c.peers {
		if err := sendMPMessage(ctx, c.transport, target, message); err != nil {
			return nil, 0, err
		}
	}

	messages, err := c.receiveSequence(ctx, sequence, len(c.peers))
	if err != nil {
		return nil, 0, err
	}
	received := make([][]float64, c.world)
	received[c.rank] = values
	for _, message := range messages {
		if message.Rank >= uint32(c.world) {
			return nil, 0, fmt.Errorf("rank %d di luar world %d", message.Rank, c.world)
		}
		if received[message.Rank] != nil {
			return nil, 0, fmt.Errorf("rank %d mengirim lebih dari satu tensor", message.Rank)
		}
		peerValues := bytesToFloat64s(message.Payload)
		if len(peerValues) != len(values) {
			return nil, 0, fmt.Errorf("rank %d mengirim %d elemen, want %d", message.Rank, len(peerValues), len(values))
		}
		received[message.Rank] = peerValues
	}

	reduced := make([]float64, len(values))
	for r := 0; r < c.world; r++ {
		if received[r] == nil {
			return nil, 0, fmt.Errorf("rank %d tidak mengirim tensor", r)
		}
		for i, value := range received[r] {
			reduced[i] += value
		}
	}
	for i := range reduced {
		reduced[i] /= float64(c.world)
	}
	return reduced, time.Since(started), nil
}

// receiveSequence menerima tepat count pesan untuk sequence tertentu. Pesan
// dari sequence berikutnya disimpan karena peer dapat maju lebih cepat.
func (c *mpCollectiveClient) receiveSequence(ctx context.Context, sequence uint64, count int) ([]*Message, error) {
	messages := c.pending[sequence]
	delete(c.pending, sequence)
	for len(messages) < count {
		message, err := c.transport.Recv(ctx)
		if err != nil {
			return nil, err
		}
		switch {
		case message.Sequence < sequence:
			return nil, fmt.Errorf("sequence lama %d saat menunggu %d", message.Sequence, sequence)
		case message.Sequence > sequence:
			c.pending[message.Sequence] = append(c.pending[message.Sequence], message)
		default:
			messages = append(messages, message)
		}
	}
	return messages, nil
}

func sendMPMessage(ctx context.Context, transport *TCPTransport, target WorkerID, message *Message) error {
	for {
		err := transport.Send(ctx, target, message)
		if err == nil {
			return nil
		}
		if ctx.Err() != nil {
			return fmt.Errorf("kirim ke %s: %w", target, err)
		}
		select {
		case <-time.After(20 * time.Millisecond):
		case <-ctx.Done():
			return fmt.Errorf("kirim ke %s: %w", target, err)
		}
	}
}

func float64sToBytes(values []float64) []byte {
	data := make([]byte, len(values)*8)
	for i, value := range values {
		binary.LittleEndian.PutUint64(data[i*8:], math.Float64bits(value))
	}
	return data
}

func bytesToFloat64s(data []byte) []float64 {
	if len(data)%8 != 0 {
		return nil
	}
	values := make([]float64, len(data)/8)
	for i := range values {
		values[i] = math.Float64frombits(binary.LittleEndian.Uint64(data[i*8:]))
	}
	return values
}

func mpWork(iterations, seed uint64) uint64 {
	value := seed | 1
	for i := uint64(0); i < iterations; i++ {
		value ^= value << 13
		value ^= value >> 7
		value ^= value << 17
	}
	return value
}
