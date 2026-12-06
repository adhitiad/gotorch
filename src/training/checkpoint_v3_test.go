package training

import (
	"context"
	"errors"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/rng"
	"github.com/adhitiad/gotorch/src/tensor"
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

func TestRestoreAllRollbackOnMismatch(t *testing.T) {
	module := newTestCheckpointModule(t)
	parameters := optim.Parameters(module)
	modelSnapshot, err := modelState(module)
	if err != nil {
		t.Fatalf("StateDictOf: %v", err)
	}

	// Optimizer yang benar untuk checkpoint model.
	goodOpt, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01, Momentum: 0.9})
	if err != nil {
		t.Fatalf("NewSGD: %v", err)
	}
	defer goodOpt.Close()
	goodOptBytes, err := goodOpt.MarshalState(parameters)
	if err != nil {
		t.Fatalf("MarshalState benar: %v", err)
	}

	// Target scheduler sudah melangkah sekali; checkpoint membawa state
	// scheduler yang sudah melangkah dua kali.
	targetScheduler, err := optim.CosineSchedule(0.1, 0.001, 10)
	if err != nil {
		t.Fatalf("CosineSchedule: %v", err)
	}
	recorder := &schedulerRecorder{}
	if err := targetScheduler.Step(recorder); err != nil {
		t.Fatalf("Step scheduler target: %v", err)
	}
	schedulerLRBefore := targetScheduler.LastLearningRate()
	sourceScheduler, err := optim.CosineSchedule(0.1, 0.001, 10)
	if err != nil {
		t.Fatalf("CosineSchedule sumber: %v", err)
	}
	for i := 0; i < 2; i++ {
		if err := sourceScheduler.Step(recorder); err != nil {
			t.Fatalf("Step scheduler sumber %d: %v", i, err)
		}
	}
	schedState, err := sourceScheduler.(optim.StatefulScheduler).MarshalState()
	if err != nil {
		t.Fatalf("MarshalState scheduler: %v", err)
	}

	// Sampler target dengan seed salah; rollback harus mengembalikannya.
	targetSampler, err := data.NewRandomSampler(12, 99)
	if err != nil {
		t.Fatalf("NewRandomSampler: %v", err)
	}
	sourceSampler, err := data.NewRandomSampler(12, 7)
	if err != nil {
		t.Fatalf("NewRandomSampler sumber: %v", err)
	}
	samplerState, err := sourceSampler.MarshalState()
	if err != nil {
		t.Fatalf("MarshalState sampler: %v", err)
	}
	ctx := context.Background()
	samplerIndexBefore, err := targetSampler.Index(ctx, 0)
	if err != nil {
		t.Fatalf("Index sampler sebelum: %v", err)
	}

	// Ubah bobot modul setelah snapshot checkpoint dibuat: inilah state
	// yang harus dipertahankan rollback.
	mutatedWeight := []float32{10, 20, 30, 40}
	if err := tensor.Write(module.weight.Value(), mutatedWeight); err != nil {
		t.Fatalf("mutasi weight: %v", err)
	}
	mutatedBias := []float32{7, 8}
	if err := tensor.Write(module.bias.Value(), mutatedBias); err != nil {
		t.Fatalf("mutasi bias: %v", err)
	}

	// Optimizer state yang sengaja tidak cocok ukurannya.
	otherTensor, err := tensor.From[float32]([]float32{
		1, 0, 0, 0,
		0, 1, 0, 0,
		0, 0, 1, 0,
		0, 0, 0, 1,
	}, 4, 4)
	if err != nil {
		t.Fatalf("tensor lain: %v", err)
	}
	otherParam, err := nn.NewParameter("ckpt.weight", otherTensor, true)
	if err != nil {
		otherTensor.Close()
		t.Fatalf("NewParameter lain: %v", err)
	}
	otherTensor.Close()
	defer otherParam.Close()
	biasParam := parameters[0].Parameter
	// parameters terurut nama: ckpt.bias sebelum ckpt.weight.
	if parameters[0].Name == "ckpt.weight" {
		biasParam = parameters[1].Parameter
	}
	wrongOpt, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01, Momentum: 0.9})
	if err != nil {
		t.Fatalf("NewSGD salah: %v", err)
	}
	defer wrongOpt.Close()
	wrongBytes, err := wrongOpt.MarshalState([]optim.Param{
		{Name: "ckpt.weight", Parameter: otherParam},
		{Name: "ckpt.bias", Parameter: biasParam},
	})
	if err != nil {
		t.Fatalf("MarshalState salah: %v", err)
	}

	cp := NewCheckpoint(1, 8, 0.01, 42, modelSnapshot)
	cp.Optimizer = wrongBytes
	cp.WithSchedulerState(schedState)
	cp.WithSamplerState(samplerState)
	path := filepath.Join(t.TempDir(), "rollback.bin")
	if err := cp.Save(path); err != nil {
		t.Fatalf("Save checkpoint: %v", err)
	}
	_ = goodOptBytes

	manager := NewResumeManager(path)
	result, err := manager.Resume()
	if err != nil {
		t.Fatalf("Resume: %v", err)
	}

	targetOpt, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.03, Momentum: 0.9})
	if err != nil {
		t.Fatalf("NewSGD target: %v", err)
	}
	defer targetOpt.Close()

	restoreErr := result.RestoreAll(module, targetOpt, parameters, targetScheduler, targetSampler)
	if restoreErr == nil {
		t.Fatal("RestoreAll dengan optimizer state tidak cocok harus gagal")
	}

	weightAfter, err := tensor.Read[float32](module.weight.Value())
	if err != nil {
		t.Fatalf("baca weight setelah rollback: %v", err)
	}
	for i, want := range mutatedWeight {
		if weightAfter[i] != want {
			t.Fatalf("weight[%d] setelah rollback = %g, want nilai mutasi %g (model tidak boleh berubah)", i, weightAfter[i], want)
		}
	}
	biasAfter, err := tensor.Read[float32](module.bias.Value())
	if err != nil {
		t.Fatalf("baca bias setelah rollback: %v", err)
	}
	for i, want := range mutatedBias {
		if biasAfter[i] != want {
			t.Fatalf("bias[%d] setelah rollback = %g, want %g", i, biasAfter[i], want)
		}
	}
	if targetScheduler.LastLearningRate() != schedulerLRBefore {
		t.Fatalf("scheduler LR berubah setelah rollback: %g -> %g", schedulerLRBefore, targetScheduler.LastLearningRate())
	}
	samplerIndexAfter, err := targetSampler.Index(ctx, 0)
	if err != nil {
		t.Fatalf("Index sampler sesudah: %v", err)
	}
	if samplerIndexAfter != samplerIndexBefore {
		t.Fatalf("sampler berubah setelah rollback: Index(0) %d -> %d", samplerIndexBefore, samplerIndexAfter)
	}
	if targetOpt.LearningRate() != 0.03 {
		t.Fatalf("LR optimizer berubah setelah rollback: %g, want 0.03", targetOpt.LearningRate())
	}
}
