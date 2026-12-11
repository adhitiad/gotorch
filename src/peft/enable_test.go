package peft

import (
	"math"
	"math/rand"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
)

// TestLoRALinearEnabledRestoresBaseOutput mempin kontrak T35.1:
// SetEnabled(false) mengembalikan output base persis dan tidak
// mengikat A/B ke tape; mengaktifkan kembali memulihkan delta.
func TestLoRALinearEnabledRestoresBaseOutput(t *testing.T) {
	wrapper, inputValues := prepareLoRAFixture(t)
	enabledOut := runLoRAForward(t, wrapper, inputValues)

	baseForward := func() []float64 {
		_, ctx := newTestTape(t)
		input := newVariable(t, ctx.Tape, newFloatTensor(t, []int64{2, 2}, inputValues), false)
		out, err := wrapper.Base.Forward(ctx, input)
		if err != nil {
			t.Fatalf("base Forward: %v", err)
		}
		value, err := out.Value()
		if err != nil {
			t.Fatalf("base output Value: %v", err)
		}
		defer func() { _ = value.Close() }()
		return floatValues(t, value)
	}

	if err := wrapper.SetEnabled(false); err != nil {
		t.Fatal(err)
	}
	if wrapper.IsEnabled() {
		t.Fatal("wrapper seharusnya nonaktif")
	}
	assertClose(t, "forward nonaktif = base", runLoRAForward(t, wrapper, inputValues), baseForward(), 0)

	tape, ctx := newTestTape(t)
	input := newVariable(t, tape, newFloatTensor(t, []int64{2, 2}, inputValues), false)
	output, err := wrapper.Forward(ctx, input)
	if err != nil {
		t.Fatalf("Forward nonaktif: %v", err)
	}
	// Jalur nonaktif tidak mengikat A/B: tidak ada gradien yang dapat
	// dibaca, dan output dari base yang beku tidak memerlukan gradien.
	assertNoGradient(t, ctx, wrapper.A)
	assertNoGradient(t, ctx, wrapper.B)
	if output.RequiresGrad() {
		t.Fatal("output nonaktif dari base beku tidak boleh memerlukan gradien")
	}
	if err := tape.Backward(t.Context(), output); err == nil {
		t.Fatal("Backward tanpa parameter trainable pada jalur harus ditolak")
	}

	if err := wrapper.SetEnabled(true); err != nil {
		t.Fatal(err)
	}
	assertClose(t, "forward aktif kembali", runLoRAForward(t, wrapper, inputValues), enabledOut, 0)
}

func TestAdapterSetEnabledAppliesToAllWrappers(t *testing.T) {
	adapter, _, _ := newAdapterFixture(t)
	if !adapter.IsEnabled() {
		t.Fatal("adapter baru seharusnya aktif")
	}
	if err := adapter.SetEnabled(false); err != nil {
		t.Fatal(err)
	}
	if adapter.IsEnabled() {
		t.Fatal("adapter seharusnya nonaktif setelah SetEnabled(false)")
	}
	for _, wrapper := range adapter.Wrappers() {
		if wrapper.IsEnabled() {
			t.Fatalf("wrapper %s masih aktif", wrapper.Name())
		}
	}
	if err := adapter.SetEnabled(true); err != nil {
		t.Fatal(err)
	}
	if !adapter.IsEnabled() {
		t.Fatal("adapter seharusnya aktif kembali")
	}
	var nilAdapter *Adapter
	assertErrorIs(t, nilAdapter.SetEnabled(true), errs.ErrInvalidArgument)
	if nilAdapter.IsEnabled() {
		t.Fatal("adapter nil tidak boleh melaporkan aktif")
	}
}

func TestLoRAAlphaValidationAndEffectiveConfig(t *testing.T) {
	base := newLinearWithWeight(t, "base", 2, 3, []float64{1, 0, 0, 1, 0.5, -0.5})
	for _, alpha := range []float64{-1, math.NaN(), math.Inf(1), math.Inf(-1)} {
		_, err := NewLoRALinear("x", base, LoRAConfig{
			Rank: 1, Alpha: alpha, DType: dtype.Float64, RNG: rand.New(rand.NewSource(5)),
		})
		assertErrorIs(t, err, errs.ErrInvalidArgument)
	}
	// Alpha 0 diresolusi menjadi rank secara eksplisit.
	wrapper := newLoRA(t, "lora_alpha", base, 2, 0)
	if wrapper.Rank() != 2 || wrapper.Alpha() != 2 || wrapper.Scale != 1 {
		t.Fatalf("konfigurasi efektif rank=%d alpha=%v scale=%v, ingin 2/2/1",
			wrapper.Rank(), wrapper.Alpha(), wrapper.Scale)
	}
	if wrapper.LogicalTarget() != "" {
		t.Fatalf("wrapper manual tidak boleh punya logical target, dapat %q", wrapper.LogicalTarget())
	}
	if wrapper.DType() != dtype.Float64 {
		t.Fatalf("DType=%s, ingin Float64", wrapper.DType())
	}
}

func TestInjectLoRAStoresLogicalTargetAndDerivedDType(t *testing.T) {
	model := tinyDecoderOnly(t)
	defer model.Close()
	adapter, err := NewAdapter("adapter")
	if err != nil {
		t.Fatal(err)
	}
	defer adapter.Close()
	// DType kosong: dtype base (Float32) yang dipakai.
	report, err := InjectLoRAIntoDecoderOnly(model, adapter, InjectLoRAOptions{
		Rank: 2, Alpha: 4, RNG: nn.NewRNG(11),
	})
	if err != nil {
		t.Fatalf("InjectLoRAIntoDecoderOnly: %v", err)
	}
	wrappers := adapter.Wrappers()
	if len(wrappers) != len(report.Injected) {
		t.Fatalf("wrapper=%d injected=%d", len(wrappers), len(report.Injected))
	}
	seen := make(map[string]bool, len(wrappers))
	for _, wrapper := range wrappers {
		seen[wrapper.LogicalTarget()] = true
		if wrapper.Rank() != 2 || wrapper.Alpha() != 4 || wrapper.Scale != 2 {
			t.Fatalf("wrapper %s konfigurasi rank=%d alpha=%v scale=%v",
				wrapper.LogicalTarget(), wrapper.Rank(), wrapper.Alpha(), wrapper.Scale)
		}
		if wrapper.DType() != dtype.Float32 {
			t.Fatalf("wrapper %s dtype=%s, ingin Float32 turunan dari base", wrapper.LogicalTarget(), wrapper.DType())
		}
	}
	for _, logical := range report.Injected {
		if !seen[logical] {
			t.Fatalf("logical target %s tidak tercatat pada wrapper mana pun (%v)", logical, seen)
		}
	}
}

// TestLoRAGradientFiniteDifference mempin gradien analitik A/B
// terhadap referensi beda-hingga terpusat (T35.2) pada fixture
// Float64 yang sama dengan test analitik yang sudah ada.
func TestLoRAGradientFiniteDifference(t *testing.T) {
	wrapper, inputValues := prepareLoRAFixture(t)
	loss := func() float64 {
		total := 0.0
		for _, v := range runLoRAForward(t, wrapper, inputValues) {
			total += v
		}
		return total
	}
	tape, ctx := newTestTape(t)
	input := newVariable(t, tape, newFloatTensor(t, []int64{2, 2}, inputValues), false)
	output, err := wrapper.Forward(ctx, input)
	if err != nil {
		t.Fatalf("Forward: %v", err)
	}
	backwardSum(t, tape, output)
	gradA, err := gradientValues(t, ctx, wrapper.A)
	if err != nil {
		t.Fatalf("gradien A: %v", err)
	}
	gradB, err := gradientValues(t, ctx, wrapper.B)
	if err != nil {
		t.Fatalf("gradien B: %v", err)
	}
	const eps = 1e-6
	check := func(label string, parameter *nn.Parameter, analytic []float64) {
		original := parameterValues(t, parameter)
		for i := range original {
			perturbed := append([]float64(nil), original...)
			perturbed[i] = original[i] + eps
			setParameterValues(t, parameter, perturbed)
			plus := loss()
			perturbed[i] = original[i] - eps
			setParameterValues(t, parameter, perturbed)
			minus := loss()
			fd := (plus - minus) / (2 * eps)
			if diff := math.Abs(fd - analytic[i]); diff > 1e-5+1e-5*math.Abs(fd) {
				t.Fatalf("%s[%d]: analitik %g vs beda-hingga %g", label, i, analytic[i], fd)
			}
		}
		setParameterValues(t, parameter, original)
	}
	check("A", wrapper.A, gradA)
	check("B", wrapper.B, gradB)
}

func TestInjectLoRARejectsDTypeMismatchBeforeSwap(t *testing.T) {
	model := tinyDecoderOnly(t)
	defer model.Close()
	before := forwardTokens(t, model, []int64{1, 4, 2, 7})
	adapter, err := NewAdapter("adapter")
	if err != nil {
		t.Fatal(err)
	}
	defer adapter.Close()
	// Model Float32, LoRA Float64: ditolak sebelum swap apa pun.
	_, err = InjectLoRAIntoDecoderOnly(model, adapter, InjectLoRAOptions{
		Rank: 2, Alpha: 4, DType: dtype.Float64, RNG: nn.NewRNG(11),
	})
	assertErrorIs(t, err, errs.ErrUnsupportedDType)
	if _, ok := model.Blocks[0].Attention.Query.(*nn.Linear); !ok {
		t.Fatalf("query projector termutasi: %T", model.Blocks[0].Attention.Query)
	}
	if got := adapter.Wrappers(); len(got) != 0 {
		t.Fatalf("adapter harus tanpa wrapper setelah rejeksi, dapat %d", len(got))
	}
	after := forwardTokens(t, model, []int64{1, 4, 2, 7})
	assertCloseFloat32(t, "model utuh setelah rejeksi dtype", after, before)
}

// TestAdapterMergeCycleAndInterleavedInference mempin T35.4:
// siklus merge/unmerge berulang idempoten dengan paritas output,
// disable mengembalikan output basis, dan dua model dengan adapter
// berbeda tidak saling membocorkan state antar-request.
func TestAdapterMergeCycleAndInterleavedInference(t *testing.T) {
	tokens := []int64{1, 4, 2, 7}
	modelA := tinyDecoderOnly(t)
	defer modelA.Close()
	baseA := forwardTokens(t, modelA, tokens)
	adapterA, err := NewAdapter("adapterA")
	if err != nil {
		t.Fatal(err)
	}
	defer adapterA.Close()
	if _, err := InjectLoRAIntoDecoderOnly(modelA, adapterA, InjectLoRAOptions{
		Rank: 2, Alpha: 4, DType: dtype.Float32, RNG: nn.NewRNG(11),
	}); err != nil {
		t.Fatal(err)
	}
	t35PerturbB(t, adapterA)
	unmergedA := forwardTokens(t, modelA, tokens)

	for cycle := 0; cycle < 2; cycle++ {
		if err := adapterA.Merge(); err != nil {
			t.Fatalf("Merge siklus %d: %v", cycle, err)
		}
		if err := adapterA.Merge(); err != nil {
			t.Fatalf("Merge ulang siklus %d: %v", cycle, err)
		}
		assertCloseFloat32(t, "paritas merged", forwardTokens(t, modelA, tokens), unmergedA)
		if err := adapterA.Unmerge(); err != nil {
			t.Fatalf("Unmerge siklus %d: %v", cycle, err)
		}
		if err := adapterA.Unmerge(); err != nil {
			t.Fatalf("Unmerge ulang siklus %d: %v", cycle, err)
		}
		assertCloseFloat32(t, "paritas unmerged", forwardTokens(t, modelA, tokens), unmergedA)
	}

	if err := adapterA.SetEnabled(false); err != nil {
		t.Fatal(err)
	}
	assertCloseFloat32(t, "disable = output basis", forwardTokens(t, modelA, tokens), baseA)
	if err := adapterA.SetEnabled(true); err != nil {
		t.Fatal(err)
	}

	modelB := tinyDecoderOnly(t)
	defer modelB.Close()
	adapterB, err := NewAdapter("adapterB")
	if err != nil {
		t.Fatal(err)
	}
	defer adapterB.Close()
	if _, err := InjectLoRAIntoDecoderOnly(modelB, adapterB, InjectLoRAOptions{
		Rank: 2, Alpha: 4, DType: dtype.Float32, RNG: nn.NewRNG(3),
	}); err != nil {
		t.Fatal(err)
	}
	if err := adapterB.Wrappers()[0].B.Update(func(values []float64) ([]float64, error) {
		for i := range values {
			values[i] -= 0.03
		}
		return values, nil
	}); err != nil {
		t.Fatal(err)
	}
	unmergedB := forwardTokens(t, modelB, tokens)
	same := true
	for i := range unmergedA {
		if unmergedA[i] != unmergedB[i] {
			same = false
			break
		}
	}
	if same {
		t.Fatal("dua adapter berbeda harus menghasilkan output berbeda")
	}
	for round := 0; round < 3; round++ {
		assertCloseFloat32(t, "interleaved A deterministik", forwardTokens(t, modelA, tokens), unmergedA)
		assertCloseFloat32(t, "interleaved B deterministik", forwardTokens(t, modelB, tokens), unmergedB)
	}
}
