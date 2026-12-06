package distributed

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestHeartbeatSupervisorDetectsStaleWorker(t *testing.T) {
	limits := DefaultResourceLimits()
	limits.HeartbeatInterval = 30 * time.Millisecond
	limits.HeartbeatTimeout = 120 * time.Millisecond
	worldID := WorldID{RunID: "ft-supervisor", Epoch: 1, WorldSize: 2}
	manager := NewWorkerManager(worldID, limits)

	identity := Identity{RunID: "ft-supervisor", WorkerID: "w0", Rank: 0, WorldSize: 2, Epoch: 1}
	if err := manager.Register(identity); err != nil {
		t.Fatalf("Register: %v", err)
	}

	supervisor, err := NewHeartbeatSupervisor(manager, 20*time.Millisecond)
	if err != nil {
		t.Fatalf("NewHeartbeatSupervisor: %v", err)
	}
	if err := supervisor.Start(); err != nil {
		t.Fatalf("Start: %v", err)
	}
	if err := supervisor.Start(); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Start kedua: %v, want ErrInvalidState", err)
	}

	deadline := time.Now().Add(3 * time.Second)
	detected := false
	for time.Now().Before(deadline) {
		if member := manager.Member("w0"); member != nil && member.State == MemberStateFailed {
			detected = true
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if !detected {
		t.Fatal("supervisor tidak menandai worker basi sebagai Failed dalam 3s")
	}

	supervisor.Stop()
	if supervisor.Running() {
		t.Fatal("supervisor masih Running setelah Stop")
	}
	supervisor.Stop() // idempoten
	if err := supervisor.Start(); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Start setelah Stop: %v, want ErrInvalidState", err)
	}
}

func TestWorkerManagerRejoinAndRemove(t *testing.T) {
	manager := NewWorkerManager(WorldID{RunID: "ft-rejoin", Epoch: 1, WorldSize: 2}, DefaultResourceLimits())
	identity := Identity{RunID: "ft-rejoin", WorkerID: "w0", Rank: 0, WorldSize: 2, Epoch: 1}

	if err := manager.Register(identity); err != nil {
		t.Fatalf("Register: %v", err)
	}
	if err := manager.Register(identity); err == nil {
		t.Fatal("registrasi duplikat worker aktif harus ditolak")
	}
	if err := manager.Fail("w0"); err != nil {
		t.Fatalf("Fail: %v", err)
	}
	if err := manager.Heartbeat(Heartbeat{WorkerID: "w0", Rank: 0, Epoch: 1, Timestamp: time.Now()}); err == nil {
		t.Fatal("heartbeat dari worker terminal harus ditolak")
	}

	// Rejoin dengan identitas yang sama persis.
	if err := manager.Register(identity); err != nil {
		t.Fatalf("Register ulang (rejoin): %v", err)
	}
	member := manager.Member("w0")
	if member == nil || member.State != MemberStateRegistered {
		t.Fatalf("member setelah rejoin = %+v, want Registered", member)
	}

	// Cleanup tidak boleh membuang worker yang masih hidup.
	if err := manager.RemoveWorker("w0"); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("RemoveWorker pada worker aktif: %v, want ErrInvalidState", err)
	}
	if err := manager.Fail("w0"); err != nil {
		t.Fatalf("Fail kedua: %v", err)
	}
	if err := manager.RemoveWorker("w0"); err != nil {
		t.Fatalf("RemoveWorker terminal: %v", err)
	}
	if manager.Member("w0") != nil || manager.MemberByRank(0) != nil {
		t.Fatal("member harus terhapus setelah RemoveWorker")
	}
	if err := manager.RemoveWorker("w0"); !errors.Is(err, errs.ErrInvalidDistributedID) {
		t.Fatalf("RemoveWorker kedua: %v, want ErrInvalidDistributedID", err)
	}
	if err := manager.Register(identity); err != nil {
		t.Fatalf("Register segar setelah cleanup: %v", err)
	}
}

func TestMembershipCoordinatorRestartAndStaleEpoch(t *testing.T) {
	worldID := WorldID{RunID: "ft-restart", Epoch: 1, WorldSize: 2}
	id0 := Identity{RunID: "ft-restart", WorkerID: "w0", Rank: 0, WorldSize: 2, Epoch: 1}
	id1 := Identity{RunID: "ft-restart", WorkerID: "w1", Rank: 1, WorldSize: 2, Epoch: 1}

	// Koordinator pertama membentuk world penuh.
	first := NewMembership(worldID)
	if _, err := first.Register(id0); err != nil {
		t.Fatalf("Register w0: %v", err)
	}
	if _, err := first.Register(id1); err != nil {
		t.Fatalf("Register w1: %v", err)
	}
	if !first.IsComplete() {
		t.Fatal("membership pertama harus lengkap")
	}

	// Kegagalan lalu rejoin pada koordinator yang sama.
	first.SetState("w0", MemberStateFailed)
	added, err := first.Register(id0)
	if err != nil {
		t.Fatalf("Register ulang setelah gagal: %v", err)
	}
	if added {
		t.Fatal("rejoin harus dilaporkan sebagai bukan member baru")
	}
	if first.Member("w0").State != MemberStateReady {
		t.Fatalf("state setelah rejoin = %s, want ready", first.Member("w0").State)
	}

	// Restart koordinator: membership baru dengan WorldID yang sama
	// menerima pendaftaran ulang semua worker dan lengkap kembali.
	restarted := NewMembership(worldID)
	if _, err := restarted.Register(id0); err != nil {
		t.Fatalf("restart Register w0: %v", err)
	}
	if _, err := restarted.Register(id1); err != nil {
		t.Fatalf("restart Register w1: %v", err)
	}
	if !restarted.IsComplete() {
		t.Fatal("membership hasil restart harus lengkap")
	}

	// Identitas epok basi (stale membership) ditolak.
	stale := id0
	stale.Epoch = 0
	if _, err := restarted.Register(stale); !errors.Is(err, errs.ErrInvalidDistributedID) {
		t.Fatalf("identitas epok basi: %v, want ErrInvalidDistributedID", err)
	}
}

// duplicateTransport mengirimkan setiap pesan dua kali (simulasi
// at-least-once) untuk membuktikan intake engine membuang duplikatnya.
type duplicateTransport struct {
	*loopTransport
}

func (d duplicateTransport) Send(ctx context.Context, target WorkerID, msg *Message) error {
	if err := d.loopTransport.Send(ctx, target, msg); err != nil {
		return err
	}
	return d.loopTransport.Send(ctx, target, msg)
}

func TestNetworkDuplicateMessageDropped(t *testing.T) {
	workers := []WorkerID{"w0", "w1"}
	hub := newLoopHub(workers, 4096)
	engines := make([]*NetworkCollectiveEngine, 2)
	for rank := 0; rank < 2; rank++ {
		transport := duplicateTransport{hub.transport(workers[rank])}
		engine, err := NewNetworkCollectiveEngine(NetworkCollectiveConfig{
			Self: workers[rank], Rank: uint32(rank), WorldSize: 2,
			Workers: workers, RunID: "dup-test", Epoch: 1,
			Limits: DefaultResourceLimits(), Transport: transport,
		})
		if err != nil {
			t.Fatalf("NewNetworkCollectiveEngine(%d): %v", rank, err)
		}
		engines[rank] = engine
	}

	errCh := make(chan error, 2)
	for rank := 0; rank < 2; rank++ {
		rank := rank
		go func() {
			ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
			defer cancel()
			result, err := engines[rank].AllGather(ctx, &Tensor{
				Data:  float32sToBytes([]float32{float32(rank)}),
				DType: "float32",
				Shape: []int64{1},
			})
			if err != nil {
				errCh <- err
				return
			}
			values := bytesToFloat32s(result.Data)
			if len(values) != 2 || values[0] != 0 || values[1] != 1 {
				errCh <- fmt.Errorf("rank %d all-gather = %v, want [0 1]", rank, values)
				return
			}
			errCh <- nil
		}()
	}
	for rank := 0; rank < 2; rank++ {
		if err := <-errCh; err != nil {
			t.Fatal(err)
		}
	}
}

func TestPartialCollectiveTimesOut(t *testing.T) {
	workers := []WorkerID{"w0", "w1"}
	hub := newLoopHub(workers, 4096)
	limits := DefaultResourceLimits()
	limits.CollectiveTimeout = 500 * time.Millisecond
	engine, err := NewNetworkCollectiveEngine(NetworkCollectiveConfig{
		Self: workers[0], Rank: 0, WorldSize: 2,
		Workers: workers, RunID: "partial-test", Epoch: 1,
		Limits: limits, Transport: hub.transport(workers[0]),
	})
	if err != nil {
		t.Fatalf("NewNetworkCollectiveEngine: %v", err)
	}
	// Rank 1 tidak pernah berpartisipasi: partisi/kegagalan parsial harus
	// berakhir lewat timeout kolektif yang terbatas, bukan hang.
	started := time.Now()
	_, err = engine.AllReduce(context.Background(), &Tensor{
		Data:  float32sToBytes([]float32{1}),
		DType: "float32",
		Shape: []int64{1},
	})
	if err == nil {
		t.Fatal("all-reduce parsial harus gagal")
	}
	if elapsed := time.Since(started); elapsed > 5*time.Second {
		t.Fatalf("all-reduce parsial tidak terbatas: %v", elapsed)
	}
}

func TestLoadAllShardsCoordinatorRecovery(t *testing.T) {
	fullParams := []float32{0, 1, 2, 3, 4, 5, 6}
	fullOptimizer := []float32{10, 11, 12, 13, 14, 15, 16}
	sharedDir := t.TempDir()
	managers := map[uint32]*CheckpointManager{
		0: NewCheckpointManager(sharedDir, 0, 2),
		1: NewCheckpointManager(sharedDir, 1, 2),
	}

	runTwoRankSharded(t, ShardLayoutContiguous, func(t *testing.T, rank int, state *NetworkedShardedState) error {
		return state.SaveCheckpoint(managers[uint32(rank)], 5, fullParams, fullOptimizer, "run-shard", 2, 1, nil)
	})

	resumeFor := func(rank uint32) ResumeContext {
		return ResumeContext{
			Identity: Identity{
				RunID: "run-shard", WorkerID: fmt.Sprintf("w%d", rank),
				Rank: rank, WorldSize: 2, Epoch: 1,
			},
			ExpectedStrategy: ShardLayoutContiguous,
		}
	}
	shards, err := LoadAllShards(managers, 5, resumeFor)
	if err != nil {
		t.Fatalf("LoadAllShards: %v", err)
	}
	manager, err := NewShardedStateManager(DefaultShardedStateConfig(2, 0))
	if err != nil {
		t.Fatalf("NewShardedStateManager: %v", err)
	}
	if err := manager.Restore(context.Background(), shards); err != nil {
		t.Fatalf("Restore: %v", err)
	}
	gathered, err := manager.Gather(context.Background())
	if err != nil {
		t.Fatalf("Gather: %v", err)
	}
	if !equalFloat32Slices(gathered.Parameters, fullParams) || !equalFloat32Slices(gathered.Optimizer, fullOptimizer) {
		t.Fatalf("state hasil recovery divergen: %v / %v", gathered.Parameters, gathered.Optimizer)
	}

	// Korupsi checkpoint batch terbaru rank 1 harus menggagalkan pemuatan
	// secara eksplisit (checksum), bukan diam-diam memakai data lain.
	corruptPath := filepath.Join(sharedDir, "checkpoint_rank1_batch5.bin")
	data, err := os.ReadFile(corruptPath)
	if err != nil {
		t.Fatalf("read checkpoint untuk korupsi: %v", err)
	}
	data[len(data)/2] ^= 0xFF
	if err := os.WriteFile(corruptPath, data, 0o600); err != nil {
		t.Fatalf("tulis korupsi: %v", err)
	}
	if _, err := LoadAllShards(managers, 5, resumeFor); err == nil {
		t.Fatal("LoadAllShards dengan checkpoint korup harus gagal")
	}
}
