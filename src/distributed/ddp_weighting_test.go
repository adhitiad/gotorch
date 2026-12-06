package distributed

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

// stubCollectiveEngine adalah CollectiveExecutor deterministik untuk test:
// AllReduce mengembalikan input ditambah addend antrean berikutnya.
type stubCollectiveEngine struct {
	mu        sync.Mutex
	worldSize uint32
	rank      uint32
	addends   []*Tensor
	calls     int
	failAt    int
	errToFail error
}

func (e *stubCollectiveEngine) WorldSize() uint32 { return e.worldSize }
func (e *stubCollectiveEngine) Rank() uint32      { return e.rank }

func (e *stubCollectiveEngine) Broadcast(ctx context.Context, tensor *Tensor, root uint32) (*Tensor, error) {
	return tensor, nil
}

func (e *stubCollectiveEngine) AllReduce(ctx context.Context, tensor *Tensor) (*Tensor, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.calls++
	if e.failAt > 0 && e.calls == e.failAt {
		return nil, e.errToFail
	}
	if len(e.addends) == 0 {
		return nil, fmt.Errorf("stub engine: no queued addend for call %d", e.calls)
	}
	addend := e.addends[0]
	e.addends = e.addends[1:]
	result := &Tensor{DType: tensor.DType, Shape: tensor.Shape}
	switch tensor.DType {
	case "float32":
		out := make([]byte, len(tensor.Data))
		for offset := 0; offset+4 <= len(tensor.Data) && offset+4 <= len(addend.Data); offset += 4 {
			value := math.Float32frombits(binary.LittleEndian.Uint32(tensor.Data[offset:])) +
				math.Float32frombits(binary.LittleEndian.Uint32(addend.Data[offset:]))
			binary.LittleEndian.PutUint32(out[offset:], math.Float32bits(value))
		}
		result.Data = out
	case "float64":
		out := make([]byte, len(tensor.Data))
		for offset := 0; offset+8 <= len(tensor.Data) && offset+8 <= len(addend.Data); offset += 8 {
			value := math.Float64frombits(binary.LittleEndian.Uint64(tensor.Data[offset:])) +
				math.Float64frombits(binary.LittleEndian.Uint64(addend.Data[offset:]))
			binary.LittleEndian.PutUint64(out[offset:], math.Float64bits(value))
		}
		result.Data = out
	default:
		return nil, fmt.Errorf("stub engine: unsupported dtype %q", tensor.DType)
	}
	return result, nil
}

func (e *stubCollectiveEngine) AllGather(ctx context.Context, tensor *Tensor) (*Tensor, error) {
	return tensor, nil
}

func (e *stubCollectiveEngine) ReduceScatter(ctx context.Context, tensor *Tensor) (*Tensor, error) {
	return tensor, nil
}

func (e *stubCollectiveEngine) Reduce(ctx context.Context, tensor *Tensor, root uint32) (*Tensor, error) {
	return tensor, nil
}

func (e *stubCollectiveEngine) Barrier(ctx context.Context) error { return nil }

func f32StubTensor(values ...float32) *Tensor {
	return &Tensor{Data: float32sToBytes(values), DType: "float32", Shape: []int64{int64(len(values))}}
}

func f64StubTensor(values ...float64) *Tensor {
	data := make([]byte, len(values)*8)
	for i, value := range values {
		binary.LittleEndian.PutUint64(data[i*8:], math.Float64bits(value))
	}
	return &Tensor{Data: data, DType: "float64", Shape: []int64{int64(len(values))}}
}

type weightedRig struct {
	model  nn.Module
	param  *nn.Parameter
	opt    *optim.SGD
	tape   *autograd.Tape
	ctx    *nn.Context
	config *DDPConfig
}

func newWeightedRig(t *testing.T, weighting GradientWeighting) *weightedRig {
	t.Helper()
	tape := autograd.NewTape()
	t.Cleanup(func() { _ = tape.Close() })
	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatalf("NewContext: %v", err)
	}
	value, err := tensor.From[float64]([]float64{0}, 1)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	param, err := nn.NewParameter("w", value, true)
	if err != nil {
		value.Close()
		t.Fatalf("NewParameter: %v", err)
	}
	value.Close()
	t.Cleanup(func() { _ = param.Close() })
	model, err := nn.NewModule("m")
	if err != nil {
		t.Fatalf("NewModule: %v", err)
	}
	t.Cleanup(func() { _ = model.Close() })
	if err := model.RegisterParameter("w", param); err != nil {
		t.Fatalf("RegisterParameter: %v", err)
	}
	opt, err := optim.NewSGD(optim.SGDConfig{LearningRate: 1})
	if err != nil {
		t.Fatalf("NewSGD: %v", err)
	}
	t.Cleanup(func() { _ = opt.Close() })

	config := DefaultDDPConfig()
	config.Epochs = 1
	config.GradientWeighting = weighting
	return &weightedRig{model: model, param: param, opt: opt, tape: tape, ctx: ctx, config: &config}
}

func (r *weightedRig) paramValue(t *testing.T) float64 {
	t.Helper()
	values, err := tensor.Read[float64](r.param.Value())
	if err != nil {
		t.Fatalf("Read param: %v", err)
	}
	return values[0]
}

func weightedStepFn(rig *weightedRig) DDPStepWithResourcesFn {
	return func(ctx context.Context, resources DDPStepResources, model nn.Module, sample DDPStepSample) (float64, error) {
		variable, err := resources.Context.Variable(rig.param)
		if err != nil {
			return 0, err
		}
		grad := float64(sample.Input[0]) / 1000
		gradTensor, err := tensor.From[float64]([]float64{grad}, 1)
		if err != nil {
			return 0, err
		}
		if err := variable.SetGrad(gradTensor); err != nil {
			gradTensor.Close()
			return 0, err
		}
		return 0.5, nil
	}
}

func weightedResourcesFactory() func() (DDPStepResources, error) {
	return func() (DDPStepResources, error) {
		tape := autograd.NewTape()
		if err := nn.RegisterOperations(tape); err != nil {
			_ = tape.Close()
			return DDPStepResources{}, err
		}
		ctx, err := nn.NewContext(tape)
		if err != nil {
			_ = tape.Close()
			return DDPStepResources{}, err
		}
		return DDPStepResources{Tape: tape, Context: ctx}, nil
	}
}

// TestDDPTrainerSampleWeightedExactMath memin matematika weighting sampel
// secara eksak: gradien lokal diskalakan jumlah sampel window lokal,
// dijumlahkan semua rank, lalu dinormalisasi total sampel.
func TestDDPTrainerSampleWeightedExactMath(t *testing.T) {
	rig := newWeightedRig(t, GradientWeightingSamples)
	sampler, err := NewDistributedSampler(2, 0, 3, ShardContiguous, 42, false, false)
	if err != nil {
		t.Fatalf("NewDistributedSampler: %v", err)
	}

	engine := &stubCollectiveEngine{
		worldSize: 2,
		rank:      0,
		addends: []*Tensor{
			f32StubTensor(0), // konsensus window 1
			f64StubTensor(6), // kontribusi rank-1 (1 sampel x gradien 6)
			f32StubTensor(1), // total bobot: lokal 1 + 1 = 2
			f32StubTensor(0), // konsensus window 2
			f64StubTensor(6),
			f32StubTensor(1),
			f32StubTensor(1, 2), // agregasi loss epok
		},
	}

	trainer, err := NewDDPTrainerWithResources(rig.config, rig.model, rig.opt,
		weightedResourcesFactory(), weightedStepFn(rig), sampler, engine, nil)
	if err != nil {
		t.Fatalf("NewDDPTrainerWithResources: %v", err)
	}

	samples := []DDPSample{
		{InputIDs: []int64{2000}},
		{InputIDs: []int64{4000}},
		{InputIDs: []int64{6000}},
	}
	if _, err := trainer.Train(context.Background(), samples); err != nil {
		t.Fatalf("Train: %v", err)
	}

	// Window 1: (2*1 + 6) / 2 = 4 -> param -4. Window 2: (4*1 + 6) / 2 = 5 -> -9.
	if got := rig.paramValue(t); got != -9 {
		t.Fatalf("parameter = %g, want -9", got)
	}
	engine.mu.Lock()
	remaining := len(engine.addends)
	calls := engine.calls
	engine.mu.Unlock()
	if remaining != 0 || calls != 7 {
		t.Fatalf("antrean stub sisa %d panggilan %d, want 0/7", remaining, calls)
	}
}

func TestDDPTrainerIdentityMismatchRejected(t *testing.T) {
	rig := newWeightedRig(t, GradientWeightingSamples)
	engine := &stubCollectiveEngine{worldSize: 2, rank: 0}

	sampler, err := NewDistributedSampler(4, 0, 8, ShardContiguous, 42, false, false)
	if err != nil {
		t.Fatalf("NewDistributedSampler: %v", err)
	}
	stepFn := func(context.Context, nn.Module, DDPStepSample) (float64, error) { return 0, nil }
	if _, err := NewDDPTrainer(rig.config, rig.model, rig.opt, rig.tape, rig.ctx, stepFn, sampler, engine, nil); !errors.Is(err, errs.ErrInvalidDistributedID) {
		t.Fatalf("world mismatch: %v, want ErrInvalidDistributedID", err)
	}

	badSampler := &DistributedSampler{WorldSize: 4, Rank: 5, NumData: 8, Strategy: ShardContiguous}
	if _, err := NewDDPTrainer(rig.config, rig.model, rig.opt, rig.tape, rig.ctx, stepFn, badSampler, engine, nil); err == nil {
		t.Fatal("sampler dengan rank di luar world harus ditolak konstruktor")
	}
}

func TestDDPTrainerCollectiveFailureFailsFast(t *testing.T) {
	rig := newWeightedRig(t, GradientWeightingSamples)
	sampler, err := NewDistributedSampler(2, 0, 3, ShardContiguous, 42, false, false)
	if err != nil {
		t.Fatalf("NewDistributedSampler: %v", err)
	}
	engine := &stubCollectiveEngine{
		worldSize: 2,
		rank:      0,
		failAt:    1,
		errToFail: errors.New("transport down"),
	}

	trainer, err := NewDDPTrainerWithResources(rig.config, rig.model, rig.opt,
		weightedResourcesFactory(), weightedStepFn(rig), sampler, engine, nil)
	if err != nil {
		t.Fatalf("NewDDPTrainerWithResources: %v", err)
	}
	samples := []DDPSample{{InputIDs: []int64{2000}}, {InputIDs: []int64{4000}}, {InputIDs: []int64{6000}}}
	if _, err := trainer.Train(context.Background(), samples); err == nil {
		t.Fatal("Train harus gagal saat kolektif gagal")
	}
	if got := rig.paramValue(t); got != 0 {
		t.Fatalf("parameter berubah setelah kegagalan kolektif: %g, want 0", got)
	}
	engine.mu.Lock()
	calls := engine.calls
	engine.mu.Unlock()
	if calls != 1 {
		t.Fatalf("AllReduce terpanggil %d kali, want 1 (fail-fast tanpa retry)", calls)
	}
}

func TestDDPTrainerCancelledBeforeStart(t *testing.T) {
	rig := newWeightedRig(t, GradientWeightingSamples)
	sampler, err := NewDistributedSampler(1, 0, 2, ShardContiguous, 42, false, false)
	if err != nil {
		t.Fatalf("NewDistributedSampler: %v", err)
	}
	stepFn := func(context.Context, nn.Module, DDPStepSample) (float64, error) { return 0, nil }
	trainer, err := NewDDPTrainer(rig.config, rig.model, rig.opt, rig.tape, rig.ctx, stepFn, sampler, nil, nil)
	if err != nil {
		t.Fatalf("NewDDPTrainer: %v", err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := trainer.Train(ctx, []DDPSample{{}, {}}); !errors.Is(err, context.Canceled) {
		t.Fatalf("Train konteks batal: %v, want context.Canceled", err)
	}
}

func TestDDPTrainerBoundedPayloadRejected(t *testing.T) {
	rig := newWeightedRig(t, GradientWeightingWorldAverage)
	limits := DefaultResourceLimits()
	limits.MaxTensorBytes = 1
	engine := NewCollectiveEngine(0, 2, limits)

	sampler, err := NewDistributedSampler(2, 0, 2, ShardContiguous, 42, false, false)
	if err != nil {
		t.Fatalf("NewDistributedSampler: %v", err)
	}
	stepFn := func(context.Context, nn.Module, DDPStepSample) (float64, error) { return 0, nil }
	trainer, err := NewDDPTrainer(rig.config, rig.model, rig.opt, rig.tape, rig.ctx, stepFn, sampler, engine, nil)
	if err != nil {
		t.Fatalf("NewDDPTrainer: %v", err)
	}
	if _, err := trainer.Train(context.Background(), []DDPSample{{}, {}}); err == nil {
		t.Fatal("Train dengan payload melebihi batas harus gagal")
	}
}

func TestDistributedSamplerEpochSemanticsAndState(t *testing.T) {
	sampler, err := NewDistributedSampler(2, 0, 20, ShardContiguous, 42, true, false)
	if err != nil {
		t.Fatalf("NewDistributedSampler: %v", err)
	}
	original := sampler.Indices()

	sampler.SetEpoch(2)
	epoch2A := sampler.Indices()
	sampler.SetEpoch(2)
	epoch2B := sampler.Indices()
	if fmt.Sprint(epoch2A) != fmt.Sprint(epoch2B) {
		t.Fatalf("SetEpoch(2) dua kali tidak idempoten: %v vs %v", epoch2A, epoch2B)
	}
	if sampler.Epoch() != 2 || sampler.Seed != 44 {
		t.Fatalf("Epoch/Seed = %d/%d, want 2/44", sampler.Epoch(), sampler.Seed)
	}
	sampler.SetEpoch(0)
	if fmt.Sprint(sampler.Indices()) != fmt.Sprint(original) {
		t.Fatal("SetEpoch(0) harus mereproduksi urutan awal persis")
	}

	// State v2 roundtrip dengan epok.
	sampler.SetEpoch(3)
	data, err := sampler.MarshalState()
	if err != nil {
		t.Fatalf("MarshalState: %v", err)
	}
	if len(data) != distributedSamplerStateLen {
		t.Fatalf("panjang state v2 = %d, want %d", len(data), distributedSamplerStateLen)
	}
	restored, err := NewDistributedSampler(1, 0, 1, ShardContiguous, 999, false, false)
	if err != nil {
		t.Fatalf("NewDistributedSampler restored: %v", err)
	}
	if err := restored.UnmarshalState(data); err != nil {
		t.Fatalf("UnmarshalState v2: %v", err)
	}
	if restored.Epoch() != 3 || restored.Seed != 45 {
		t.Fatalf("restored Epoch/Seed = %d/%d, want 3/45", restored.Epoch(), restored.Seed)
	}
	if fmt.Sprint(restored.Indices()) != fmt.Sprint(sampler.Indices()) {
		t.Fatal("Indices restored tidak sama dengan asal")
	}
}

func TestDistributedSamplerStateV1Compat(t *testing.T) {
	// Payload v1 manual: magic + versi 1 + seed 42 + numData 20 + world 2 +
	// rank 1 + strategy contiguous(1) + shuffle 1 + dropLast 0.
	payload := make([]byte, legacyDistributedSamplerStateLen)
	copy(payload, distributedSamplerStateMagic[:])
	binary.LittleEndian.PutUint32(payload[8:], legacyDistributedSamplerStateVersion)
	binary.LittleEndian.PutUint64(payload[12:], uint64(42))
	binary.LittleEndian.PutUint64(payload[20:], uint64(20))
	binary.LittleEndian.PutUint32(payload[28:], 2)
	binary.LittleEndian.PutUint32(payload[32:], 1)
	payload[36] = byte(ShardContiguous)
	payload[37] = 1
	payload[38] = 0

	sampler, err := NewDistributedSampler(1, 0, 1, ShardContiguous, 7, false, false)
	if err != nil {
		t.Fatalf("NewDistributedSampler: %v", err)
	}
	if err := sampler.UnmarshalState(payload); err != nil {
		t.Fatalf("UnmarshalState v1: %v", err)
	}
	if sampler.Seed != 42 || sampler.Epoch() != 0 || sampler.Rank != 1 || sampler.WorldSize != 2 || !sampler.Shuffle {
		t.Fatalf("sampler hasil v1 = seed %d epoch %d rank %d world %d shuffle %v",
			sampler.Seed, sampler.Epoch(), sampler.Rank, sampler.WorldSize, sampler.Shuffle)
	}
	sampler.SetEpoch(1)
	if sampler.Seed != 43 {
		t.Fatalf("Seed setelah SetEpoch(1) dari state v1 = %d, want 43 (baseSeed=42)", sampler.Seed)
	}
}
