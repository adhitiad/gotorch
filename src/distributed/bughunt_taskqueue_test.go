package distributed

import (
	"context"
	"testing"
	"time"
)

// Regresi D2-2: UnregisterWorker (dan registrasi ulang) harus
// menutup queue lama sehingga pengirim yang terblokir pada queue
// penuh bangun dengan error, bukan menggantung selamanya.
func TestTaskAssignerUnregisterWakesBlockedSender(t *testing.T) {
	cases := []struct {
		name string
		act  func(ta *TaskAssigner)
	}{
		{"unregister", func(ta *TaskAssigner) { ta.UnregisterWorker("w0") }},
		{"re-register", func(ta *TaskAssigner) { ta.RegisterWorker("w0", 4) }},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ta := NewTaskAssigner(RoundRobinTaskAssignment)
			defer ta.Close()
			ta.RegisterWorker("w0", 1)
			if _, err := ta.AssignAssignment(context.Background(), TaskAssignment{Payload: []byte("t1")}); err != nil {
				t.Fatal(err)
			}
			errCh := make(chan error, 1)
			go func() {
				_, err := ta.AssignAssignment(context.Background(), TaskAssignment{Payload: []byte("t2")})
				errCh <- err
			}()
			// Beri waktu pengirim kedua terblokir pada queue penuh.
			time.Sleep(100 * time.Millisecond)
			tc.act(ta)
			select {
			case err := <-errCh:
				if err == nil {
					t.Fatal("blocked sender returned nil error after queue abandonment, want closed-queue error")
				}
			case <-time.After(2 * time.Second):
				t.Fatal("blocked sender did not wake after unregister/re-register (hangs forever)")
			}
		})
	}
}

// Regresi D2-5: reschedule LeastLoaded harus melewati queue penuh
// dan memilih worker dengan slot bebas walau antreannya lebih
// panjang, selama kapasitas total mencukupi.
func TestTaskAssignerRescheduleLeastLoadedSkipsFullQueue(t *testing.T) {
	ta := NewTaskAssigner(LeastLoadedTaskAssignment)
	defer ta.Close()
	ta.RegisterWorker("w0", 10)
	if _, err := ta.AssignAssignment(context.Background(), TaskAssignment{Payload: []byte("job")}); err != nil {
		t.Fatal(err)
	}
	ta.RegisterWorker("w1", 1)
	ta.workers["w1"].pushExisting(TaskAssignment{Payload: []byte("fill")})
	ta.RegisterWorker("w2", 10)
	for i := 0; i < 5; i++ {
		ta.workers["w2"].pushExisting(TaskAssignment{Payload: []byte("queued")})
	}

	result, err := ta.RescheduleFailedWorker(context.Background(), "w0")
	if err != nil {
		t.Fatalf("RescheduleFailedWorker: %v", err)
	}
	if len(result.Reassigned) != 1 {
		t.Fatalf("reassigned = %d, want 1 (%+v)", len(result.Reassigned), result)
	}
	if got := ta.workers["w2"].Len(); got != 6 {
		t.Fatalf("w2 queue len = %d, want 6 (task pindah ke queue dengan slot bebas)", got)
	}
	if got := ta.workers["w1"].Len(); got != 1 {
		t.Fatalf("w1 queue len = %d, want 1 (queue penuh tidak disentuh)", got)
	}
}
