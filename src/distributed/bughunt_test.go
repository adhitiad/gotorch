package distributed

import (
	"context"
	"errors"
	"net"
	"testing"
	"time"
)

// Bug hunt C01: Push yang terblokir pada antrian penuh harus bangun
// saat ctx dibatalkan, bukan menggantung sampai ada Pop/Close.
func TestBughuntTaskQueuePushCancelWhileFull(t *testing.T) {
	q := NewTaskQueue(1)
	if err := q.Push(context.Background(), TaskAssignment{Payload: []byte("t1")}); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	errCh := make(chan error, 1)
	go func() { errCh <- q.Push(ctx, TaskAssignment{Payload: []byte("t2")}) }()
	time.Sleep(50 * time.Millisecond)
	cancel()
	select {
	case err := <-errCh:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("Push err=%v, want context.Canceled", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("Push did not return after ctx cancel (cond.Wait without wakeup)")
	}
}

// Bug hunt C01: Pop yang terblokir pada antrian kosong harus bangun
// saat ctx dibatalkan.
func TestBughuntTaskQueuePopCancelWhileEmpty(t *testing.T) {
	q := NewTaskQueue(4)
	ctx, cancel := context.WithCancel(context.Background())
	errCh := make(chan error, 1)
	go func() {
		_, err := q.Pop(ctx)
		errCh <- err
	}()
	time.Sleep(50 * time.Millisecond)
	cancel()
	select {
	case err := <-errCh:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("Pop err=%v, want context.Canceled", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("Pop did not return after ctx cancel (cond.Wait without wakeup)")
	}
}

// Bug hunt C07: AssignAssignment yang terblokir di Push tidak boleh
// melaporkan sukses untuk tugas yang masuk ke antrian yatim setelah
// RescheduleFailedWorker membatalkan registrasi worker.
func TestBughuntAssignOrphanAfterReschedule(t *testing.T) {
	ta := NewTaskAssigner(RoundRobinTaskAssignment)
	ta.RegisterWorker("w0", 1)
	ta.RegisterWorker("w1", 4)

	// Round-robin urutan registrasi: t1->w0 (mengisi), t2->w1.
	if _, err := ta.AssignAssignment(context.Background(), TaskAssignment{Payload: []byte("t1")}); err != nil {
		t.Fatal(err)
	}
	if _, err := ta.AssignAssignment(context.Background(), TaskAssignment{Payload: []byte("t2")}); err != nil {
		t.Fatal(err)
	}

	type assignResult struct {
		id  WorkerID
		err error
	}
	resultCh := make(chan assignResult, 1)
	go func() {
		id, err := ta.AssignAssignment(context.Background(), TaskAssignment{Payload: []byte("t3")})
		resultCh <- assignResult{id, err}
	}()
	time.Sleep(100 * time.Millisecond) // t3 terblokir: antrian w0 penuh

	res, err := ta.RescheduleFailedWorker(context.Background(), "w0")
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Reassigned) != 1 {
		t.Fatalf("reschedule reassigned=%d, want 1 (t1)", len(res.Reassigned))
	}

	select {
	case got := <-resultCh:
		if got.err == nil {
			t.Fatalf("blocked assign reported success (%q) after worker unregistered; task orphaned", got.id)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("blocked assign never returned after reschedule")
	}
	pending := ta.PendingTasks("w1")
	for _, task := range pending {
		if string(task.Payload) == "t3" {
			t.Fatal("t3 ended up pending on w1 without the caller being told via Assign result")
		}
	}
}

type bughuntReentrantLogger struct {
	manager *WorkerManager
}

func (l *bughuntReentrantLogger) LogEvent(Event) {
	// Re-enter manager (RLock) dari dalam callback.
	_ = l.manager.HealthSnapshot(time.Now())
}

// Bug hunt C04: CheckStale tidak boleh memanggil Logger sambil
// memegang mu; logger yang re-enter manager akan deadlock.
func TestBughuntCheckStaleLoggerReentry(t *testing.T) {
	limits := DefaultResourceLimits()
	limits.HeartbeatInterval = 30 * time.Millisecond
	limits.HeartbeatTimeout = 120 * time.Millisecond
	manager := NewWorkerManager(WorldID{RunID: "bughunt-stale", Epoch: 1, WorldSize: 2}, limits)
	identity := Identity{RunID: "bughunt-stale", WorkerID: "w0", Rank: 0, WorldSize: 2, Epoch: 1}
	if err := manager.Register(identity); err != nil {
		t.Fatal(err)
	}
	logger := &bughuntReentrantLogger{manager: manager}
	manager.SetObserver(logger, nil)

	done := make(chan []WorkerID, 1)
	go func() {
		done <- manager.CheckStale(time.Now().Add(2 * time.Second))
	}()
	select {
	case stale := <-done:
		if len(stale) != 1 {
			t.Fatalf("stale=%v, want [w0]", stale)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("CheckStale deadlocked on logger re-entry under lock")
	}
}

// Bug hunt C08: header frame yang terkirim parsial lalu timeout tidak
// boleh dibuang diam-diam (stream length-prefix jadi desinkron);
// koneksi harus ditutup oleh readLoop.
func TestBughuntTCPPartialHeaderTimeoutClosesConn(t *testing.T) {
	transport, err := NewTCPTransport(TCPTransportConfig{Self: "w1", Listen: "127.0.0.1:0", AllowInsecure: true})
	if err != nil {
		t.Fatal(err)
	}
	defer transport.Close()

	conn, err := net.Dial("tcp", transport.Addr())
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	// Dua dari empat byte header panjang frame.
	if _, err := conn.Write([]byte{16, 0}); err != nil {
		t.Fatal(err)
	}
	// Lewati deadline baca header server (5 detik).
	time.Sleep(5*time.Second + 500*time.Millisecond)

	_ = conn.SetReadDeadline(time.Now().Add(2 * time.Second))
	buf := make([]byte, 1)
	_, readErr := conn.Read(buf)
	if readErr == nil {
		t.Fatal("server kept connection open after partial header timeout")
	}
	if ne, ok := readErr.(net.Error); ok && ne.Timeout() {
		t.Fatal("server did not close connection after partial header timeout (stream would desynchronize)")
	}
}
