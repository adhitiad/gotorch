package optim

import "testing"

// Regresi C6: WarmupSchedule mulai dari start, bukan dari base
// (peak). LastLearningRate sebelum Step pertama dan sesudah Reset
// harus start, karena evaluate(0) untuk warmup adalah start —
// berbeda dengan jadwal lain yang evaluate(0)-nya base.
func TestWarmupScheduleStartsAtStartNotPeak(t *testing.T) {
	scheduler, err := WarmupSchedule(0.01, 0.1, 3)
	if err != nil {
		t.Fatal(err)
	}
	if got := scheduler.LastLearningRate(); got != 0.01 {
		t.Fatalf("LastLearningRate awal warmup = %g, want start 0.01", got)
	}
	recorder := &rateRecorder{}
	if err := scheduler.Step(recorder); err != nil {
		t.Fatal(err)
	}
	if err := scheduler.Reset(); err != nil {
		t.Fatal(err)
	}
	if got := scheduler.LastLearningRate(); got != 0.01 {
		t.Fatalf("LastLearningRate setelah Reset warmup = %g, want start 0.01", got)
	}
}
