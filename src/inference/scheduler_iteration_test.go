package inference

import (
	"context"
	"errors"
	"sync"
	"testing"
)

// stepRecorder mencatat urutan pemanggilan step per input.
type stepRecorder struct {
	mu    sync.Mutex
	order []string
	steps map[int][]int
}

func newStepRecorder() *stepRecorder {
	return &stepRecorder{steps: map[int][]int{}}
}

func (r *stepRecorder) record(id, step int) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.steps[id] = append(r.steps[id], step)
	r.order = append(r.order, itoaStep(id)+":"+itoaStep(step))
}

func itoaStep(v int) string {
	if v == 0 {
		return "0"
	}
	digits := []byte{}
	for v > 0 {
		digits = append([]byte{byte('0' + v%10)}, digits...)
		v /= 10
	}
	return string(digits)
}

// firstIndex mengembalikan indeks kemunculan pertama label.
func (r *stepRecorder) firstIndex(label string) int {
	r.mu.Lock()
	defer r.mu.Unlock()
	for i, v := range r.order {
		if v == label {
			return i
		}
	}
	return -1
}

// lastIndex mengembalikan indeks kemunculan terakhir label.
func (r *stepRecorder) lastIndex(label string) int {
	r.mu.Lock()
	defer r.mu.Unlock()
	last := -1
	for i, v := range r.order {
		if v == label {
			last = i
		}
	}
	return last
}

func waitResult(t *testing.T, ch <-chan *Result) *Result {
	t.Helper()
	res := <-ch
	if res == nil {
		t.Fatal("nil result")
	}
	return res
}

// TestIterationStepsAdmitsAtBoundaries memastikan admission hanya di batas
// iteration: dengan MaxActiveRequests=2, request ketiga/keempat baru mulai
// setelah satu request aktif selesai, dan setiap request di-step berurutan.
func TestIterationStepsAdmitsAtBoundaries(t *testing.T) {
	rec := newStepRecorder()
	infer := func(ctx context.Context, input any) (any, error) { return input, nil }
	s, err := NewRequestSchedulerWithAdmission(SchedulerConfig{Workers: 1, QueueSize: 8},
		AdmissionConfig{MaxActiveRequests: 2}, infer)
	if err != nil {
		t.Fatal(err)
	}
	if err := s.EnableIterationSteps(func(ctx context.Context, input any, step int) (bool, any, error) {
		id := input.(int)
		rec.record(id, step)
		if step == 2 {
			return true, id * 10, nil
		}
		return false, nil, nil
	}); err != nil {
		t.Fatal(err)
	}
	if err := s.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	var chans []<-chan *Result
	for id := 0; id < 4; id++ {
		ch, err := s.Submit(context.Background(), id)
		if err != nil {
			t.Fatalf("Submit %d: %v", id, err)
		}
		chans = append(chans, ch)
	}
	for id, ch := range chans {
		res := waitResult(t, ch)
		if res.Err != nil || res.Data != id*10 {
			t.Fatalf("request %d result = %+v", id, res)
		}
	}
	if err := s.Stop(); err != nil {
		t.Fatalf("Stop: %v", err)
	}
	for id := 0; id < 4; id++ {
		want := []int{0, 1, 2}
		got := rec.steps[id]
		if len(got) != len(want) {
			t.Fatalf("request %d steps = %v, want %v", id, got, want)
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("request %d steps = %v, want %v", id, got, want)
			}
		}
	}
	// Admission di batas iteration: request 2 baru mulai setelah 0 atau 1 selesai.
	if start := rec.firstIndex("2:0"); start < 0 || (start < rec.lastIndex("0:2") && start < rec.lastIndex("1:2")) {
		t.Fatalf("request 2 admitted before a slot was free (order=%v)", rec.order)
	}
}

// TestIterationStepsIsolatesFailures memastikan error satu request tidak
// menghentikan atau mengorupsi request lain.
func TestIterationStepsIsolatesFailures(t *testing.T) {
	infer := func(ctx context.Context, input any) (any, error) { return input, nil }
	s, err := NewRequestScheduler(SchedulerConfig{Workers: 1, QueueSize: 8}, infer)
	if err != nil {
		t.Fatal(err)
	}
	boom := errors.New("boom")
	if err := s.EnableIterationSteps(func(ctx context.Context, input any, step int) (bool, any, error) {
		id := input.(int)
		if id == 1 && step == 1 {
			return false, nil, boom
		}
		return step == 1, id, nil
	}); err != nil {
		t.Fatal(err)
	}
	if err := s.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	ch0, _ := s.Submit(context.Background(), 0)
	ch1, _ := s.Submit(context.Background(), 1)
	ch2, _ := s.Submit(context.Background(), 2)
	if res := waitResult(t, ch1); !errors.Is(res.Err, boom) {
		t.Fatalf("request 1 err = %v, want boom", res.Err)
	}
	for id, ch := range map[int]<-chan *Result{0: ch0, 2: ch2} {
		res := waitResult(t, ch)
		if res.Err != nil || res.Data != id {
			t.Fatalf("request %d result = %+v", id, res)
		}
	}
	if err := s.Stop(); err != nil {
		t.Fatalf("Stop: %v", err)
	}
}

// TestIterationStepsStopFinishesActive memastikan Stop menyelesaikan request
// aktif (tidak menggantung menunggu step yang tak pernah selesai).
func TestIterationStepsStopFinishesActive(t *testing.T) {
	infer := func(ctx context.Context, input any) (any, error) { return input, nil }
	s, err := NewRequestScheduler(SchedulerConfig{Workers: 1, QueueSize: 4}, infer)
	if err != nil {
		t.Fatal(err)
	}
	if err := s.EnableIterationSteps(func(ctx context.Context, input any, step int) (bool, any, error) {
		return false, nil, nil // tidak pernah selesai
	}); err != nil {
		t.Fatal(err)
	}
	if err := s.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	ch, err := s.Submit(context.Background(), 7)
	if err != nil {
		t.Fatal(err)
	}
	// Beri loop waktu mengambil request, lalu Stop.
	for i := 0; i < 1000; i++ {
		s.mu.Lock()
		started := s.adm.activeRequests > 0
		s.mu.Unlock()
		if started {
			break
		}
	}
	if err := s.Stop(); err != nil {
		t.Fatalf("Stop: %v", err)
	}
	res := waitResult(t, ch)
	if res.Err == nil {
		t.Fatalf("active request should finish with stopping error, got %+v", res)
	}
}

// TestEnableIterationStepsValidation menguji syarat aktivasi.
func TestEnableIterationStepsValidation(t *testing.T) {
	infer := func(ctx context.Context, input any) (any, error) { return input, nil }
	step := func(ctx context.Context, input any, step int) (bool, any, error) { return true, nil, nil }
	s, _ := NewRequestScheduler(SchedulerConfig{Workers: 1, QueueSize: 4}, infer)
	if err := s.EnableIterationSteps(nil); err == nil {
		t.Fatal("nil step function should be rejected")
	}
	two, _ := NewRequestScheduler(SchedulerConfig{Workers: 2, QueueSize: 4}, infer)
	if err := two.EnableIterationSteps(step); err == nil {
		t.Fatal("Workers=2 should be rejected")
	}
	batched, _ := NewRequestScheduler(SchedulerConfig{Workers: 1, QueueSize: 4}, infer)
	if err := batched.EnableContinuousBatching(ContinuousBatchConfig{Enabled: true}, func(RequestMeta) CompatibilityKey { return CompatibilityKey{} }); err != nil {
		t.Fatalf("EnableContinuousBatching: %v", err)
	}
	if err := batched.EnableIterationSteps(step); err == nil {
		t.Fatal("continuous batching + iteration steps should be rejected")
	}
}

// TestIterationStepsCancellationIsolatesSiblings memastikan pembatalan satu
// request di tengah mode iteration tidak mengganggu request lain yang aktif:
// sibling tetap selesai dengan hasil benar, dan request baru sesudahnya tetap
// dilayani (state loop iteration tidak rusak).
func TestIterationStepsCancellationIsolatesSiblings(t *testing.T) {
	s, err := NewRequestScheduler(SchedulerConfig{Workers: 1, QueueSize: 8}, func(_ context.Context, input any) (any, error) {
		return input, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	firstStep := make(chan struct{}, 1)
	if err := s.EnableIterationSteps(func(ctx context.Context, input any, step int) (bool, any, error) {
		id := input.(int)
		if id == 1 {
			if step == 0 {
				firstStep <- struct{}{}
			}
			if err := ctx.Err(); err != nil {
				return false, nil, err
			}
			return false, nil, nil // berjalan sampai dibatalkan
		}
		if step == 2 {
			return true, id * 10, nil
		}
		return false, nil, nil
	}); err != nil {
		t.Fatal(err)
	}
	if err := s.Start(context.Background()); err != nil {
		t.Fatal(err)
	}

	ctx1, cancel1 := context.WithCancel(context.Background())
	ch1, err := s.Submit(ctx1, 1)
	if err != nil {
		t.Fatal(err)
	}
	ch2, err := s.Submit(context.Background(), 2)
	if err != nil {
		t.Fatal(err)
	}
	<-firstStep
	cancel1()

	if res := waitResult(t, ch1); !errors.Is(res.Err, context.Canceled) {
		t.Fatalf("request 1 err = %v, want context.Canceled", res.Err)
	}
	if res := waitResult(t, ch2); res.Err != nil || res.Data != 20 {
		t.Fatalf("sibling request 2 = %+v, want sukses data 20 tanpa terpengaruh", res)
	}
	ch3, err := s.Submit(context.Background(), 3)
	if err != nil {
		t.Fatal(err)
	}
	if res := waitResult(t, ch3); res.Err != nil || res.Data != 30 {
		t.Fatalf("request 3 sesudah pembatalan = %+v, want sukses data 30", res)
	}
	if err := s.Stop(); err != nil {
		t.Fatal(err)
	}
}
