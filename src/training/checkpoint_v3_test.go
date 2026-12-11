package training

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/rng"
)

// schedulerRecorder adalah optim.Optimizer minimal yang merekam learning rate.
type schedulerRecorder struct {
	rate float64
}

func (r *schedulerRecorder) Name() string                               { return "recorder" }
func (r *schedulerRecorder) Step(*nn.Context, []optim.Param) error      { return nil }
func (r *schedulerRecorder) SetLearningRate(value float64) error        { r.rate = value; return nil }
func (r *schedulerRecorder) LearningRate() float64                      { return r.rate }
func (r *schedulerRecorder) MarshalState([]optim.Param) ([]byte, error) { return nil, nil }
func (r *schedulerRecorder) UnmarshalState([]optim.Param, []byte) error { return nil }
func (r *schedulerRecorder) Close() error                               { return nil }

// plainScheduler hanya mengimplementasikan optim.Scheduler (tanpa state).
type plainScheduler struct{ lr float64 }

func (s *plainScheduler) Step(optim.Optimizer) error { return nil }
func (s *plainScheduler) LastLearningRate() float64  { return s.lr }
func (s *plainScheduler) Reset() error               { s.lr = 0; return nil }

func TestCheckpointV3RoundTripFields(t *testing.T) {
	module := newTestCheckpointModule(t)
	model, err := modelState(module)
	if err != nil {
		t.Fatalf("StateDictOf: %v", err)
	}
	opt, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.025, Momentum: 0.9})
	if err != nil {
		t.Fatalf("NewSGD: %v", err)
	}
	defer opt.Close()
	optBytes, err := opt.MarshalState(optim.Parameters(module))
	if err != nil {
		t.Fatalf("MarshalState optimizer: %v", err)
	}

	cp := NewCheckpoint(3, 24, 0.025, 99, model)
	cp.RNGDrawCount = 1234
	cp.SchedulerStep = 3
	cp.SchedulerLR = 0.025
	cp.Optimizer = optBytes
	cp.WithSchedulerState([]byte{1, 2, 3})
	cp.WithSamplerState([]byte{4, 5})
	cp.WithDistributedIdentity("run-7", 1, 4)
	cp.WithMetadata("notes", "v3")

	data, err := cp.MarshalBinary()
	if err != nil {
		t.Fatalf("MarshalBinary: %v", err)
	}
	decoded := &Checkpoint{}
	if err := decoded.UnmarshalBinary(data); err != nil {
		t.Fatalf("UnmarshalBinary: %v", err)
	}
	if decoded.Version != checkpointVersion {
		t.Fatalf("Version = %d, want %d", decoded.Version, checkpointVersion)
	}
	if decoded.RNGDrawCount != 1234 || decoded.SchedulerStep != 3 {
		t.Fatalf("skalar RNG/scheduler = %d/%d, want 1234/3", decoded.RNGDrawCount, decoded.SchedulerStep)
	}
	if len(decoded.SchedulerState) != 3 || decoded.SchedulerState[2] != 3 {
		t.Fatalf("SchedulerState = %v", decoded.SchedulerState)
	}
	if len(decoded.SamplerState) != 2 || decoded.SamplerState[0] != 4 {
		t.Fatalf("SamplerState = %v", decoded.SamplerState)
	}
	if decoded.RunID != "run-7" || decoded.Rank != 1 || decoded.WorldSize != 4 {
		t.Fatalf("identitas = %q/%d/%d, want run-7/1/4", decoded.RunID, decoded.Rank, decoded.WorldSize)
	}

	manifest := decoded.Manifest()
	if !manifest.IntegrityProtected || !manifest.HasSchedulerState || !manifest.HasSamplerState ||
		!manifest.HasOptimizerState || !manifest.HasModelState {
		t.Fatalf("Manifest = %+v", manifest)
	}
	if manifest.RunID != "run-7" || manifest.Rank != 1 || manifest.WorldSize != 4 || manifest.Epoch != 3 || manifest.Step != 24 {
		t.Fatalf("Manifest identitas/progres = %+v", manifest)
	}
}

func TestCheckpointV3ChecksumRejectsCorruption(t *testing.T) {
	module := newTestCheckpointModule(t)
	model, err := modelState(module)
	if err != nil {
		t.Fatalf("StateDictOf: %v", err)
	}
	cp := NewCheckpoint(1, 8, 0.01, 42, model)
	valid, err := cp.MarshalBinary()
	if err != nil {
		t.Fatalf("MarshalBinary: %v", err)
	}

	corruptMiddle := append([]byte(nil), valid...)
	corruptMiddle[len(corruptMiddle)/2] ^= 0xFF
	decoded := &Checkpoint{Epoch: 77}
	if err := decoded.UnmarshalBinary(corruptMiddle); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("byte tengah korup: %v, want ErrInvalidSerialization", err)
	}
	if decoded.Epoch != 77 {
		t.Fatalf("receiver berubah setelah dekode gagal: Epoch = %d, want 77", decoded.Epoch)
	}

	corruptTrailer := append([]byte(nil), valid...)
	corruptTrailer[len(corruptTrailer)-1] ^= 0xFF
	if err := decoded.UnmarshalBinary(corruptTrailer); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("trailer korup: %v, want ErrInvalidSerialization", err)
	}

	if err := decoded.UnmarshalBinary(valid[:len(valid)-10]); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("terpotong: %v, want ErrInvalidSerialization", err)
	}
}

func TestCheckpointLegacyVersionsLoad(t *testing.T) {
	module := newTestCheckpointModule(t)
	model, err := modelState(module)
	if err != nil {
		t.Fatalf("StateDictOf: %v", err)
	}

	v2 := NewCheckpoint(2, 16, 0.01, 42, model)
	v2.Version = 2
	v2.RNGDrawCount = 55
	v2Bytes, err := v2.MarshalBinary()
	if err != nil {
		t.Fatalf("MarshalBinary v2: %v", err)
	}
	decodedV2 := &Checkpoint{}
	if err := decodedV2.UnmarshalBinary(v2Bytes); err != nil {
		t.Fatalf("UnmarshalBinary v2: %v", err)
	}
	if decodedV2.Version != 2 || decodedV2.RNGDrawCount != 55 {
		t.Fatalf("v2 decoded = version %d draws %d", decodedV2.Version, decodedV2.RNGDrawCount)
	}
	if decodedV2.SchedulerState != nil || decodedV2.SamplerState != nil {
		t.Fatalf("v2 harus tanpa field v3, dapat %v/%v", decodedV2.SchedulerState, decodedV2.SamplerState)
	}
	if decodedV2.Manifest().IntegrityProtected {
		t.Fatal("v2 tidak boleh terverifikasi integritas")
	}

	v1 := NewCheckpoint(1, 8, 0.01, 42, model)
	v1.Version = 1
	v1.RNGDrawCount = 99
	v1Bytes, err := v1.MarshalBinary()
	if err != nil {
		t.Fatalf("MarshalBinary v1: %v", err)
	}
	decodedV1 := &Checkpoint{}
	if err := decodedV1.UnmarshalBinary(v1Bytes); err != nil {
		t.Fatalf("UnmarshalBinary v1: %v", err)
	}
	if decodedV1.Version != 1 || decodedV1.RNGDrawCount != 0 {
		t.Fatalf("v1 decoded = version %d draws %d, want 1/0", decodedV1.Version, decodedV1.RNGDrawCount)
	}
}

func TestCheckpointValidateRejectsBadV3Fields(t *testing.T) {
	module := newTestCheckpointModule(t)
	model, err := modelState(module)
	if err != nil {
		t.Fatalf("StateDictOf: %v", err)
	}
	base := func() *Checkpoint { return NewCheckpoint(1, 8, 0.01, 42, model) }

	cases := []struct {
		name   string
		mutate func(*Checkpoint)
	}{
		{"rank melampaui world", func(cp *Checkpoint) { cp.WithDistributedIdentity("r", 4, 4) }},
		{"rank tanpa world", func(cp *Checkpoint) { cp.Rank = 2 }},
		{"draw count negatif", func(cp *Checkpoint) { cp.RNGDrawCount = -1 }},
		{"scheduler step negatif", func(cp *Checkpoint) { cp.SchedulerStep = -1 }},
		{"sampler state raksasa", func(cp *Checkpoint) { cp.SamplerState = make([]byte, maxSamplerStateBytes+1) }},
		{"scheduler state raksasa", func(cp *Checkpoint) { cp.SchedulerState = make([]byte, maxSchedulerStateBytes+1) }},
		{"run id panjang", func(cp *Checkpoint) { cp.RunID = string(make([]byte, maxCheckpointRunIDBytes+1)) }},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cp := base()
			tc.mutate(cp)
			if err := cp.Validate(); err == nil {
				t.Fatalf("Validate harus menolak kasus %s", tc.name)
			}
		})
	}

	valid := base()
	valid.WithDistributedIdentity("run", 0, 1)
	if err := valid.Validate(); err != nil {
		t.Fatalf("Validate checkpoint valid: %v", err)
	}
}

func TestRestoreSchedulerStateAndScalarFallback(t *testing.T) {
	source, err := optim.ExponentialSchedule(0.1, 0.5)
	if err != nil {
		t.Fatalf("ExponentialSchedule: %v", err)
	}
	recorder := &schedulerRecorder{}
	for i := 0; i < 3; i++ {
		if err := source.Step(recorder); err != nil {
			t.Fatalf("step %d: %v", i, err)
		}
	}
	stateBytes, err := source.(optim.StatefulScheduler).MarshalState()
	if err != nil {
		t.Fatalf("MarshalState: %v", err)
	}

	// Jalur state penuh v3.
	target, err := optim.ExponentialSchedule(0.1, 0.5)
	if err != nil {
		t.Fatalf("ExponentialSchedule target: %v", err)
	}
	result := &ResumeResult{Checkpoint: &Checkpoint{Version: checkpointVersion, SchedulerState: stateBytes}}
	if err := result.RestoreScheduler(target); err != nil {
		t.Fatalf("RestoreScheduler v3: %v", err)
	}
	if target.LastLearningRate() != source.LastLearningRate() {
		t.Fatalf("LR restored = %g, want %g", target.LastLearningRate(), source.LastLearningRate())
	}

	// Fallback skalar ala v2.
	scalarResult := &ResumeResult{Checkpoint: &Checkpoint{
		Version: 2, SchedulerStep: 3, SchedulerLR: source.LastLearningRate(),
	}}
	scalarTarget, err := optim.ExponentialSchedule(0.1, 0.5)
	if err != nil {
		t.Fatalf("ExponentialSchedule skalar: %v", err)
	}
	if err := scalarResult.RestoreScheduler(scalarTarget); err != nil {
		t.Fatalf("RestoreScheduler skalar: %v", err)
	}
	wantRecorder := &schedulerRecorder{}
	gotRecorder := &schedulerRecorder{}
	if err := source.Step(wantRecorder); err != nil {
		t.Fatalf("step lanjutan sumber: %v", err)
	}
	if err := scalarTarget.Step(gotRecorder); err != nil {
		t.Fatalf("step lanjutan skalar: %v", err)
	}
	if gotRecorder.rate != wantRecorder.rate {
		t.Fatalf("LR langkah lanjutan fallback = %g, want %g", gotRecorder.rate, wantRecorder.rate)
	}

	// Checkpoint tanpa informasi scheduler: no-op.
	emptyResult := &ResumeResult{Checkpoint: &Checkpoint{Version: checkpointVersion}}
	plain, err := optim.ExponentialSchedule(0.1, 0.5)
	if err != nil {
		t.Fatalf("ExponentialSchedule plain: %v", err)
	}
	if err := emptyResult.RestoreScheduler(plain); err != nil {
		t.Fatalf("RestoreScheduler tanpa info: %v", err)
	}

	// Scheduler non-stateful dengan state tersedia: penolakan eksplisit.
	withState := &ResumeResult{Checkpoint: &Checkpoint{Version: checkpointVersion, SchedulerState: stateBytes}}
	if err := withState.RestoreScheduler(&plainScheduler{lr: 0.1}); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("scheduler non-stateful: %v, want ErrUnsupportedOperation", err)
	}
}

func TestRestoreRNGExactAcrossMethods(t *testing.T) {
	gen := rng.New(99)
	if _, err := gen.IntN(10); err != nil {
		t.Fatalf("IntN awal: %v", err)
	}
	_ = gen.Float64()
	_ = gen.NormFloat64()
	if _, err := gen.Perm(5); err != nil {
		t.Fatalf("Perm awal: %v", err)
	}
	state := gen.State()

	draw := func(g *rng.Generator) ([]float64, []int) {
		floats := []float64{g.Float64(), g.Float64(), g.NormFloat64(), g.Float64()}
		ints := []int{}
		for i := 0; i < 2; i++ {
			value, err := g.IntN(100)
			if err != nil {
				t.Fatalf("IntN: %v", err)
			}
			ints = append(ints, value)
		}
		perm, err := g.Perm(6)
		if err != nil {
			t.Fatalf("Perm: %v", err)
		}
		return floats, append(ints, perm...)
	}

	wantFloats, wantInts := draw(gen)

	result := &ResumeResult{Checkpoint: &Checkpoint{
		RNGSeed: state.Seed, RNGDrawCount: int64(state.DrawCount),
	}}
	restored := result.RestoreRNG()
	gotFloats, gotInts := draw(restored)

	for i := range wantFloats {
		if gotFloats[i] != wantFloats[i] {
			t.Fatalf("Float64[%d] restored = %g, want %g", i, gotFloats[i], wantFloats[i])
		}
	}
	for i := range wantInts {
		if gotInts[i] != wantInts[i] {
			t.Fatalf("Int[%d] restored = %d, want %d", i, gotInts[i], wantInts[i])
		}
	}
}

func TestRestoreSamplerRoundTripAndAbsent(t *testing.T) {
	ctx := context.Background()
	original, err := data.NewRandomSampler(12, 7)
	if err != nil {
		t.Fatalf("NewRandomSampler: %v", err)
	}
	stateBytes, err := original.MarshalState()
	if err != nil {
		t.Fatalf("MarshalState sampler: %v", err)
	}

	target, err := data.NewRandomSampler(12, 99)
	if err != nil {
		t.Fatalf("NewRandomSampler target: %v", err)
	}
	result := &ResumeResult{Checkpoint: &Checkpoint{Version: checkpointVersion, SamplerState: stateBytes}}
	if err := result.RestoreSampler(target); err != nil {
		t.Fatalf("RestoreSampler: %v", err)
	}
	for position := int64(0); position < 12; position++ {
		want, err := original.Index(ctx, position)
		if err != nil {
			t.Fatalf("Index original %d: %v", position, err)
		}
		got, err := target.Index(ctx, position)
		if err != nil {
			t.Fatalf("Index target %d: %v", position, err)
		}
		if got != want {
			t.Fatalf("Index(%d) = %d, want %d", position, got, want)
		}
	}

	absent := &ResumeResult{Checkpoint: &Checkpoint{Version: checkpointVersion}}
	if err := absent.RestoreSampler(target); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("sampler tanpa state: %v, want ErrUnsupportedOperation", err)
	}
}
