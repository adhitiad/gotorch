package optim

import (
	"encoding/binary"
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

// fixtureRig memegang satu tape/context untuk satu parameter uji.
type fixtureRig struct {
	tape  *autograd.Tape
	ctx   *nn.Context
	param *nn.Parameter
	name  string
}

func newFixtureRig(t *testing.T, name string, values []float64) *fixtureRig {
	t.Helper()
	tape := autograd.NewTape()
	t.Cleanup(func() { _ = tape.Close() })
	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatalf("NewContext: %v", err)
	}
	value, err := tensor.From[float64](values, int64(len(values)))
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	param, err := nn.NewParameter(name, value, true)
	if err != nil {
		value.Close()
		t.Fatalf("NewParameter: %v", err)
	}
	value.Close()
	t.Cleanup(func() { _ = param.Close() })
	return &fixtureRig{tape: tape, ctx: ctx, param: param, name: name}
}

func (r *fixtureRig) step(t *testing.T, optimizer Optimizer, grad []float64) {
	t.Helper()
	variable, err := r.ctx.Variable(r.param)
	if err != nil {
		t.Fatalf("Variable: %v", err)
	}
	gradTensor, err := tensor.From[float64](grad, int64(len(grad)))
	if err != nil {
		t.Fatalf("tensor grad: %v", err)
	}
	if err := variable.SetGrad(gradTensor); err != nil {
		gradTensor.Close()
		t.Fatalf("SetGrad: %v", err)
	}
	if err := optimizer.Step(r.ctx, []Param{{Name: r.paramName(), Parameter: r.param}}); err != nil {
		t.Fatalf("Step: %v", err)
	}
}

func (r *fixtureRig) paramName() string {
	return r.name
}

func (r *fixtureRig) values(t *testing.T) []float64 {
	t.Helper()
	values, err := readFloatValues(r.param.Value())
	if err != nil {
		t.Fatalf("baca parameter: %v", err)
	}
	return values
}

const fixtureTolerance = 1e-12

func assertFixtureClose(t *testing.T, what string, got, want []float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: panjang %d, want %d", what, len(got), len(want))
	}
	for i := range want {
		if math.Abs(got[i]-want[i]) > fixtureTolerance {
			t.Fatalf("%s[%d] = %g, want %g (selisih %g)", what, i, got[i], want[i], math.Abs(got[i]-want[i]))
		}
	}
}

// rigFor membuat rig dengan nama parameter "w".
func rigFor(t *testing.T, values []float64) *fixtureRig {
	t.Helper()
	return newFixtureRig(t, "w", values)
}

// TestSGDFixturesAnalytical memin formula SGD terimplementasi (termasuk
// varian Nesterov (1+μ)v) terhadap recomputasi independen di test.
func TestSGDFixturesAnalytical(t *testing.T) {
	cases := []struct {
		name      string
		config    SGDConfig
		reference func(w, grad []float64) []float64
	}{
		{
			name:   "plain",
			config: SGDConfig{LearningRate: 0.1},
			reference: func(w, grad []float64) []float64 {
				return []float64{w[0] - 0.1*grad[0], w[1] - 0.1*grad[1]}
			},
		},
		{
			name:   "coupled decay",
			config: SGDConfig{LearningRate: 0.1, WeightDecay: 0.1},
			reference: func(w, grad []float64) []float64 {
				return []float64{
					w[0] - 0.1*(grad[0]+0.1*w[0]),
					w[1] - 0.1*(grad[1]+0.1*w[1]),
				}
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rig := rigFor(t, []float64{1.5, -0.5})
			optimizer, err := NewSGD(tc.config)
			if err != nil {
				t.Fatalf("NewSGD: %v", err)
			}
			defer optimizer.Close()
			want := []float64{1.5, -0.5}
			for _, grad := range [][]float64{{0.5, 4}, {-1, 0.25}, {2, -3}} {
				rig.step(t, optimizer, grad)
				want = tc.reference(want, grad)
				assertFixtureClose(t, "sgd "+tc.name, rig.values(t), want)
			}
		})
	}
}

func TestSGDMomentumAndNesterovFixtures(t *testing.T) {
	grads := [][]float64{{1}, {1}, {1}}
	cases := []struct {
		name     string
		nesterov bool
	}{
		{name: "heavy ball"},
		{name: "nesterov terimplementasi (1+mu)v", nesterov: true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rig := rigFor(t, []float64{1.5})
			optimizer, err := NewSGD(SGDConfig{LearningRate: 0.1, Momentum: 0.9, Nesterov: tc.nesterov})
			if err != nil {
				t.Fatalf("NewSGD: %v", err)
			}
			defer optimizer.Close()

			velocity := 0.0
			want := 1.5
			for _, grad := range grads {
				rig.step(t, optimizer, grad)
				velocity = 0.9*velocity + grad[0]
				applied := velocity
				if tc.nesterov {
					applied = velocity + 0.9*velocity
				}
				want -= 0.1 * applied
				assertFixtureClose(t, "sgd momentum", rig.values(t), []float64{want})
			}
		})
	}
}

// TestAdamFixturesAnalytical memin Adam dan AdamW terhadap recomputasi
// independen (momen, koreksi bias, penempatan epsilon, decay coupled vs
// terpisah).
func TestAdamFixturesAnalytical(t *testing.T) {
	grads := [][]float64{{0.3, -0.4}, {0.1, 0.2}, {-0.2, 0.5}, {0.05, -0.05}}
	for _, adamW := range []bool{false, true} {
		name := "adam coupled"
		if adamW {
			name = "adamw decoupled"
		}
		t.Run(name, func(t *testing.T) {
			rig := rigFor(t, []float64{2, -1})
			optimizer, err := NewAdam(AdamConfig{
				LearningRate: 0.01, Beta1: 0.9, Beta2: 0.999, Epsilon: 1e-8,
				WeightDecay: 0.01, AdamW: adamW,
			})
			if err != nil {
				t.Fatalf("NewAdam: %v", err)
			}
			defer optimizer.Close()

			want := []float64{2, -1}
			mom1 := []float64{0, 0}
			mom2 := []float64{0, 0}
			for stepIndex, grad := range grads {
				rig.step(t, optimizer, grad)
				step := float64(stepIndex + 1)
				bc1 := 1 - math.Pow(0.9, step)
				bc2 := 1 - math.Pow(0.999, step)
				for i := range want {
					g := grad[i]
					if !adamW {
						g += 0.01 * want[i]
					}
					mom1[i] = 0.9*mom1[i] + 0.1*g
					mom2[i] = 0.999*mom2[i] + 0.001*g*g
					applied := (mom1[i] / bc1) / (math.Sqrt(mom2[i]/bc2) + 1e-8)
					if adamW {
						applied += 0.01 * want[i]
					}
					want[i] -= 0.01 * applied
				}
				assertFixtureClose(t, name, rig.values(t), want)
			}
		})
	}
}

// TestOptimizerResumeMatchesUninterrupted memin penerimaan T7.2: state yang
// dipulihkan melanjutkan trajektori yang identik (parameter dan byte state)
// dengan run tanpa interupsi.
func TestOptimizerResumeMatchesUninterrupted(t *testing.T) {
	grads := [][]float64{{0.3, -0.4}, {0.1, 0.2}, {-0.2, 0.5}, {0.05, -0.05}, {0.4, 0.1}}
	init := []float64{2, -1}

	runAdam := func(t *testing.T, rig *fixtureRig, splitAt int) []byte {
		t.Helper()
		optimizer, err := NewAdam(AdamConfig{
			LearningRate: 0.01, Beta1: 0.9, Beta2: 0.999, Epsilon: 1e-8, WeightDecay: 0.01, AdamW: true,
		})
		if err != nil {
			t.Fatalf("NewAdam: %v", err)
		}
		defer optimizer.Close()
		params := []Param{{Name: "w", Parameter: rig.param}}
		var snapshot []byte
		for i, grad := range grads {
			if i == splitAt {
				snapshot, err = optimizer.MarshalState(params)
				if err != nil {
					t.Fatalf("MarshalState: %v", err)
				}
				fresh, err := NewAdam(AdamConfig{
					LearningRate: 0.01, Beta1: 0.9, Beta2: 0.999, Epsilon: 1e-8, WeightDecay: 0.01, AdamW: true,
				})
				if err != nil {
					t.Fatalf("NewAdam restored: %v", err)
				}
				defer fresh.Close()
				if err := fresh.UnmarshalState(params, snapshot); err != nil {
					t.Fatalf("UnmarshalState: %v", err)
				}
				optimizer = fresh
			}
			rig.step(t, optimizer, grad)
		}
		final, err := optimizer.MarshalState(params)
		if err != nil {
			t.Fatalf("MarshalState akhir: %v", err)
		}
		return final
	}

	fullRig := rigFor(t, append([]float64(nil), init...))
	fullBytes := runAdam(t, fullRig, -1)

	splitRig := rigFor(t, append([]float64(nil), init...))
	splitBytes := runAdam(t, splitRig, 3)

	assertFixtureClose(t, "adam resumed", splitRig.values(t), fullRig.values(t))
	if string(splitBytes) != string(fullBytes) {
		t.Fatalf("byte state akhir resumed != uninterrupted (%d vs %d byte)", len(splitBytes), len(fullBytes))
	}

	// SGD dengan momentum: velocity ikut terpulihkan.
	runSGD := func(t *testing.T, rig *fixtureRig, splitAt int) []byte {
		t.Helper()
		optimizer, err := NewSGD(SGDConfig{LearningRate: 0.05, Momentum: 0.9, WeightDecay: 0.01})
		if err != nil {
			t.Fatalf("NewSGD: %v", err)
		}
		defer optimizer.Close()
		params := []Param{{Name: "w", Parameter: rig.param}}
		for i, grad := range grads {
			if i == splitAt {
				snapshot, err := optimizer.MarshalState(params)
				if err != nil {
					t.Fatalf("MarshalState SGD: %v", err)
				}
				fresh, err := NewSGD(SGDConfig{LearningRate: 0.05, Momentum: 0.9, WeightDecay: 0.01})
				if err != nil {
					t.Fatalf("NewSGD restored: %v", err)
				}
				defer fresh.Close()
				if err := fresh.UnmarshalState(params, snapshot); err != nil {
					t.Fatalf("UnmarshalState SGD: %v", err)
				}
				optimizer = fresh
			}
			rig.step(t, optimizer, grad)
		}
		final, err := optimizer.MarshalState(params)
		if err != nil {
			t.Fatalf("MarshalState akhir SGD: %v", err)
		}
		return final
	}

	fullSGDRig := rigFor(t, append([]float64(nil), init...))
	fullSGDBytes := runSGD(t, fullSGDRig, -1)
	splitSGDRig := rigFor(t, append([]float64(nil), init...))
	splitSGDBytes := runSGD(t, splitSGDRig, 3)
	assertFixtureClose(t, "sgd resumed", splitSGDRig.values(t), fullSGDRig.values(t))
	if string(splitSGDBytes) != string(fullSGDBytes) {
		t.Fatal("byte state akhir SGD resumed != uninterrupted")
	}
}

func TestOptimizerStateVersionRejected(t *testing.T) {
	rig := rigFor(t, []float64{1, 2})
	adam, err := NewAdam(AdamConfig{LearningRate: 0.01})
	if err != nil {
		t.Fatalf("NewAdam: %v", err)
	}
	defer adam.Close()
	sgd, err := NewSGD(SGDConfig{LearningRate: 0.01, Momentum: 0.5})
	if err != nil {
		t.Fatalf("NewSGD: %v", err)
	}
	defer sgd.Close()
	params := []Param{{Name: "w", Parameter: rig.param}}

	adamBytes, err := adam.MarshalState(params)
	if err != nil {
		t.Fatalf("MarshalState Adam: %v", err)
	}
	forged := append([]byte(nil), adamBytes...)
	binary.LittleEndian.PutUint32(forged[8:], 99)
	if err := adam.UnmarshalState(params, forged); !errors.Is(err, errs.ErrUnsupportedSerializationVersion) {
		t.Fatalf("Adam versi asing: %v, want ErrUnsupportedSerializationVersion", err)
	}

	sgdBytes, err := sgd.MarshalState(params)
	if err != nil {
		t.Fatalf("MarshalState SGD: %v", err)
	}
	binary.LittleEndian.PutUint32(sgdBytes[8:], 42)
	if err := sgd.UnmarshalState(params, sgdBytes); !errors.Is(err, errs.ErrUnsupportedSerializationVersion) {
		t.Fatalf("SGD versi asing: %v, want ErrUnsupportedSerializationVersion", err)
	}
}
