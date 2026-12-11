package distributed

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
)

func TestDDPTrainerNew(t *testing.T) {
	limits := DefaultResourceLimits()
	engine := NewCollectiveEngine(0, 4, limits)

	model, err := nn.NewModule("test-model")
	if err != nil {
		t.Fatalf("NewModule: %v", err)
	}

	tape := autograd.NewTape()
	defer tape.Close()

	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatalf("NewContext: %v", err)
	}

	opt, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01})
	if err != nil {
		t.Fatalf("NewSGD: %v", err)
	}

	sampler, err := NewDistributedSampler(4, 0, 100, ShardContiguous, 42, false, false)
	if err != nil {
		t.Fatalf("NewDistributedSampler: %v", err)
	}

	config := DefaultDDPConfig()

	stepFn := func(ctx context.Context, model nn.Module, sample DDPStepSample) (float64, error) {
		return 0.5, nil
	}

	ddp, err := NewDDPTrainer(&config, model, opt, tape, ctx, stepFn, sampler, engine, nil)
	if err != nil {
		t.Fatalf("NewDDPTrainer: %v", err)
	}

	if ddp.Rank() != 0 {
		t.Fatalf("Rank = %d, want 0", ddp.Rank())
	}
	if ddp.WorldSize() != 4 {
		t.Fatalf("WorldSize = %d, want 4", ddp.WorldSize())
	}
	if ddp.Sampler() != sampler {
		t.Fatal("Sampler should be the same sampler")
	}
}

func TestDDPTrainerNewInvalid(t *testing.T) {
	limits := DefaultResourceLimits()
	engine := NewCollectiveEngine(0, 4, limits)

	config := DefaultDDPConfig()

	var err error
	if _, err = NewDDPTrainer(nil, nil, nil, nil, nil, nil, nil, engine, nil); err == nil {
		t.Fatal("nil config should fail")
	}
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument, got %v", err)
	}

	opt, _ := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01})
	tape := autograd.NewTape()
	defer tape.Close()
	ctx, _ := nn.NewContext(tape)
	sampler, _ := NewDistributedSampler(4, 0, 100, ShardContiguous, 42, false, false)

	if _, err = NewDDPTrainer(&config, nil, opt, tape, ctx, nil, sampler, engine, nil); err == nil {
		t.Fatal("nil model should fail")
	}

	model, _ := nn.NewModule("test-model")
	if _, err = NewDDPTrainer(&config, model, nil, tape, ctx, nil, sampler, engine, nil); err == nil {
		t.Fatal("nil optimizer should fail")
	}

	if _, err = NewDDPTrainer(&config, model, opt, nil, ctx, nil, sampler, engine, nil); err == nil {
		t.Fatal("nil tape should fail")
	}

	if _, err = NewDDPTrainer(&config, model, opt, tape, nil, nil, sampler, engine, nil); err == nil {
		t.Fatal("nil context should fail")
	}

	if _, err = NewDDPTrainer(&config, model, opt, tape, ctx, nil, sampler, engine, nil); err == nil {
		t.Fatal("nil step function should fail")
	}

	if _, err = NewDDPTrainer(&config, model, opt, tape, ctx, nil, nil, engine, nil); err == nil {
		t.Fatal("nil sampler should fail")
	}
}

func TestDDPTrainerConfigValidate(t *testing.T) {
	c := DefaultDDPConfig()
	if err := c.Validate(); err != nil {
		t.Fatalf("default config should be valid: %v", err)
	}

	c.Epochs = 0
	if err := c.Validate(); err == nil {
		t.Fatal("zero epochs should fail")
	}
	c.Epochs = 1

	c.LearningRate = -0.1
	if err := c.Validate(); err == nil {
		t.Fatal("negative learning rate should fail")
	}
	c.LearningRate = 1e-4

	c.GradientAccumulationSteps = 0
	if err := c.Validate(); err == nil {
		t.Fatal("zero gradient accumulation steps should fail")
	}
	c.GradientAccumulationSteps = 1

	c.MaxSeqLength = 0
	if err := c.Validate(); err == nil {
		t.Fatal("zero max seq length should fail")
	}
	c.MaxSeqLength = 2048

	c.LossScale = 0
	if err := c.Validate(); err == nil {
		t.Fatal("zero loss scale should fail")
	}
}

func TestDDPTrainerRankWorldSize(t *testing.T) {
	limits := DefaultResourceLimits()
	engine := NewCollectiveEngine(0, 4, limits)

	model, _ := nn.NewModule("test-model")
	tape := autograd.NewTape()
	defer tape.Close()
	ctx, _ := nn.NewContext(tape)
	opt, _ := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01})
	sampler, _ := NewDistributedSampler(4, 0, 100, ShardContiguous, 42, false, false)

	config := DefaultDDPConfig()

	stepFn := func(ctx context.Context, model nn.Module, sample DDPStepSample) (float64, error) {
		return 0.5, nil
	}

	ddp, err := NewDDPTrainer(&config, model, opt, tape, ctx, stepFn, sampler, engine, nil)
	if err != nil {
		t.Fatalf("NewDDPTrainer: %v", err)
	}

	if ddp.Rank() != 0 {
		t.Fatalf("Rank = %d, want 0", ddp.Rank())
	}
	if ddp.WorldSize() != 4 {
		t.Fatalf("WorldSize = %d, want 4", ddp.WorldSize())
	}
}

func TestDDPTrainerSampler(t *testing.T) {
	limits := DefaultResourceLimits()
	engine := NewCollectiveEngine(0, 4, limits)

	model, _ := nn.NewModule("test-model")
	tape := autograd.NewTape()
	defer tape.Close()
	ctx, _ := nn.NewContext(tape)
	opt, _ := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01})
	sampler, _ := NewDistributedSampler(4, 0, 100, ShardContiguous, 42, false, false)

	config := DefaultDDPConfig()

	stepFn := func(ctx context.Context, model nn.Module, sample DDPStepSample) (float64, error) {
		return 0.5, nil
	}

	ddp, err := NewDDPTrainer(&config, model, opt, tape, ctx, stepFn, sampler, engine, nil)
	if err != nil {
		t.Fatalf("NewDDPTrainer: %v", err)
	}

	if ddp.Sampler() != sampler {
		t.Fatal("Sampler should be the same sampler")
	}
}

func TestCollectiveTypeString(t *testing.T) {
	cases := []struct {
		c    CollectiveType
		want string
	}{
		{CollectiveTypeBroadcast, "broadcast"},
		{CollectiveTypeAllReduce, "all_reduce"},
		{CollectiveTypeAllGather, "all_gather"},
		{CollectiveTypeReduceScatter, "reduce_scatter"},
		{CollectiveType(99), "collective(99)"},
	}
	for _, tc := range cases {
		if got := tc.c.String(); got != tc.want {
			t.Fatalf("CollectiveType(%d).String = %q, want %q", tc.c, got, tc.want)
		}
	}
}

func TestNewCollectiveEngine(t *testing.T) {
	limits := DefaultResourceLimits()
	engine := NewCollectiveEngine(0, 4, limits)

	if engine.rank != 0 {
		t.Fatalf("rank = %d, want 0", engine.rank)
	}
	if engine.worldSize != 4 {
		t.Fatalf("worldSize = %d, want 4", engine.worldSize)
	}
}

func TestResourceLimitsValidate(t *testing.T) {
	l := DefaultResourceLimits()
	if err := l.Validate(); err != nil {
		t.Fatalf("default limits should be valid: %v", err)
	}

	if l.MaxMessageSize != 1<<20 {
		t.Fatalf("max message size = %d, want %d", l.MaxMessageSize, 1<<20)
	}
}

func TestResourceLimitsValidateErrors(t *testing.T) {
	cases := []ResourceLimits{
		{MaxMessageSize: 0},
		{MaxTensorElements: 0},
		{MaxTensorBytes: 0},
		{MaxWorldSize: 0},
		{DialTimeout: 0},
		{RPCTimeout: 0},
		{CollectiveTimeout: 0},
		{HeartbeatInterval: 0},
		{HeartbeatTimeout: 0},
		{HeartbeatInterval: 10 * time.Second, HeartbeatTimeout: 5 * time.Second},
	}
	for _, tc := range cases {
		err := tc.Validate()
		if err == nil {
			t.Fatalf("expected validation error for %+v", tc)
		}
		if !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("expected ErrInvalidArgument, got %v", err)
		}
	}
}

func TestWorkerManagerVersion(t *testing.T) {
	wm := NewWorkerManager(WorldID{RunID: "run-a", Epoch: 4, WorldSize: 3}, DefaultResourceLimits())

	v1 := wm.Version()
	if err := wm.Register(Identity{RunID: "run-a", WorkerID: "w1", Rank: 0, WorldSize: 3, Epoch: 4}); err != nil {
		t.Fatalf("register: %v", err)
	}
	if wm.Version() <= v1 {
		t.Fatal("version should increment after register")
	}
}

func TestFloat32RoundTrip(t *testing.T) {
	values := []float32{1.0, -2.0, 3.0, -4.0, 0.5, -0.5}

	bytes := float32sToBytes(values)
	result := bytesToFloat32s(bytes)

	if len(result) != len(values) {
		t.Fatalf("result length = %d, want %d", len(result), len(values))
	}
	for i := 0; i < len(values); i++ {
		if result[i] != values[i] {
			t.Fatalf("result[%d] = %g, want %g", i, result[i], values[i])
		}
	}
}
