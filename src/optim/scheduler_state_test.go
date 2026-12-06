package optim

import (
	"encoding/binary"
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

// TestSchedulerStateRoundTripBuiltins memastikan setiap scheduler bawaan
// dapat di-checkpoint di tengah jadwal lalu dilanjutkan dengan urutan
// learning rate yang identik dengan run tanpa interupsi.
func TestSchedulerStateRoundTripBuiltins(t *testing.T) {
	cases := []struct {
		name string
		make func() (Scheduler, error)
	}{
		{"constant", func() (Scheduler, error) { return ConstantSchedule(0.1) }},
		{"exponential", func() (Scheduler, error) { return ExponentialSchedule(0.1, 0.5) }},
		{"steplr", func() (Scheduler, error) { return StepLR(0.1, 2, 0.5) }},
		{"linear", func() (Scheduler, error) { return LinearSchedule(0.1, 0.01, 10) }},
		{"cosine", func() (Scheduler, error) { return CosineSchedule(0.1, 0.001, 10) }},
		{"warmup", func() (Scheduler, error) { return WarmupSchedule(0.01, 0.1, 4) }},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			original, err := tc.make()
			if err != nil {
				t.Fatalf("make original: %v", err)
			}
			stateful, ok := original.(StatefulScheduler)
			if !ok {
				t.Fatalf("scheduler %T tidak mengimplementasikan StatefulScheduler", original)
			}

			recorder := &rateRecorder{}
			for i := 0; i < 3; i++ {
				if err := original.Step(recorder); err != nil {
					t.Fatalf("step %d: %v", i, err)
				}
			}

			data, err := stateful.MarshalState()
			if err != nil {
				t.Fatalf("MarshalState: %v", err)
			}
			decoded, err := DecodeSchedulerState(data)
			if err != nil {
				t.Fatalf("DecodeSchedulerState: %v", err)
			}
			if decoded.Step != 3 {
				t.Fatalf("decoded.Step = %d, want 3", decoded.Step)
			}
			if decoded.CurrentLearningRate != original.LastLearningRate() {
				t.Fatalf("decoded LR = %g, want %g", decoded.CurrentLearningRate, original.LastLearningRate())
			}

			restored, err := tc.make()
			if err != nil {
				t.Fatalf("make restored: %v", err)
			}
			restoredStateful, ok := restored.(StatefulScheduler)
			if !ok {
				t.Fatalf("restored scheduler %T tidak stateful", restored)
			}
			if err := restoredStateful.UnmarshalState(data); err != nil {
				t.Fatalf("UnmarshalState: %v", err)
			}
			if restored.LastLearningRate() != original.LastLearningRate() {
				t.Fatalf("LR restored = %g, want %g", restored.LastLearningRate(), original.LastLearningRate())
			}

			// Dua langkah berikutnya harus identik pada kedua scheduler.
			wantRecorder := &rateRecorder{}
			gotRecorder := &rateRecorder{}
			for i := 0; i < 2; i++ {
				if err := original.Step(wantRecorder); err != nil {
					t.Fatalf("original step lanjutan %d: %v", i, err)
				}
				if err := restored.Step(gotRecorder); err != nil {
					t.Fatalf("restored step lanjutan %d: %v", i, err)
				}
			}
			if gotRecorder.rate != wantRecorder.rate || gotRecorder.calls != wantRecorder.calls {
				t.Fatalf("urutan lanjutan restored = (%g, %d panggilan), want (%g, %d)",
					gotRecorder.rate, gotRecorder.calls, wantRecorder.rate, wantRecorder.calls)
			}
		})
	}
}

func TestSchedulerStateBaseMismatchLeavesSchedulerUnchanged(t *testing.T) {
	source, err := CosineSchedule(0.1, 0.001, 10)
	if err != nil {
		t.Fatalf("CosineSchedule: %v", err)
	}
	recorder := &rateRecorder{}
	if err := source.Step(recorder); err != nil {
		t.Fatalf("Step: %v", err)
	}
	data, err := source.(StatefulScheduler).MarshalState()
	if err != nil {
		t.Fatalf("MarshalState: %v", err)
	}

	target, err := CosineSchedule(0.2, 0.001, 10)
	if err != nil {
		t.Fatalf("CosineSchedule target: %v", err)
	}
	before := target.LastLearningRate()
	if err := target.(StatefulScheduler).UnmarshalState(data); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("UnmarshalState base beda: %v, want ErrInvalidState", err)
	}
	if target.LastLearningRate() != before {
		t.Fatalf("LR berubah setelah restore gagal: %g -> %g", before, target.LastLearningRate())
	}

	// Base 0 adalah penanda fallback skalar: pemeriksaan dasar dilewati.
	scalarData, err := EncodeSchedulerState(SchedulerState{Step: 5, BaseLearningRate: 0, CurrentLearningRate: 0.05})
	if err != nil {
		t.Fatalf("EncodeSchedulerState skalar: %v", err)
	}
	if err := target.(StatefulScheduler).UnmarshalState(scalarData); err != nil {
		t.Fatalf("UnmarshalState fallback skalar: %v", err)
	}
	if target.LastLearningRate() != 0.05 {
		t.Fatalf("LR setelah fallback = %g, want 0.05", target.LastLearningRate())
	}
}

func TestSchedulerStateDecodeRejectsCorrupt(t *testing.T) {
	valid, err := EncodeSchedulerState(SchedulerState{Step: 2, BaseLearningRate: 0.1, CurrentLearningRate: 0.05})
	if err != nil {
		t.Fatalf("EncodeSchedulerState: %v", err)
	}

	corruptMagic := append([]byte(nil), valid...)
	corruptMagic[0] = 'X'
	if _, err := DecodeSchedulerState(corruptMagic); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("magic korup: %v, want ErrInvalidSerialization", err)
	}

	badVersion := append([]byte(nil), valid...)
	binary.LittleEndian.PutUint32(badVersion[4:], 99)
	if _, err := DecodeSchedulerState(badVersion); !errors.Is(err, errs.ErrUnsupportedSerializationVersion) {
		t.Fatalf("versi korup: %v, want ErrUnsupportedSerializationVersion", err)
	}

	if _, err := DecodeSchedulerState(valid[:20]); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("terpotong: %v, want ErrInvalidSerialization", err)
	}

	negativeStep := append([]byte(nil), valid...)
	binary.LittleEndian.PutUint64(negativeStep[8:], uint64(^uint64(0)))
	if _, err := DecodeSchedulerState(negativeStep); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("step negatif: %v, want ErrInvalidSerialization", err)
	}

	nanCurrent := append([]byte(nil), valid...)
	binary.LittleEndian.PutUint64(nanCurrent[24:], math.Float64bits(math.NaN()))
	if _, err := DecodeSchedulerState(nanCurrent); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("current NaN: %v, want ErrInvalidSerialization", err)
	}
}

func TestEncodeSchedulerStateValidation(t *testing.T) {
	if _, err := EncodeSchedulerState(SchedulerState{Step: -1, BaseLearningRate: 0.1, CurrentLearningRate: 0.1}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("step negatif: %v, want ErrInvalidArgument", err)
	}
	if _, err := EncodeSchedulerState(SchedulerState{Step: 0, BaseLearningRate: math.NaN(), CurrentLearningRate: 0.1}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("base NaN: %v, want ErrInvalidArgument", err)
	}
	if _, err := EncodeSchedulerState(SchedulerState{Step: 0, BaseLearningRate: 0.1, CurrentLearningRate: -0.1}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("current negatif: %v, want ErrInvalidArgument", err)
	}
}
