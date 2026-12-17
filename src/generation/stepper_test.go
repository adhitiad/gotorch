package generation

import (
	"context"
	"math/rand"
	"testing"
)

// TestStepperMatchesGenerateStream adalah parity gate slice 1 B1: urutan
// langkah stepper menghasilkan token/logprob yang identik dengan
// GenerateStream lama untuk generator dan stop condition yang sama.
func TestStepperMatchesGenerateStream(t *testing.T) {
	newGen := func() *Generator {
		return &Generator{
			ForwardFn: mockForward,
			Config:    DefaultSamplingConfig(),
			RNG:       rand.New(rand.NewSource(7)),
		}
	}
	prompt := []int64{3, 5}
	// Dua generator terpisah dengan RNG seed sama harus menghasilkan urutan sama.
	want, err := newGen().Generate(context.Background(), prompt, StopOnMaxTokens(4))
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	state, err := newStepState(newGen(), context.Background(), prompt, StopOnMaxTokens(4), nil)
	if err != nil {
		t.Fatalf("newStepState: %v", err)
	}
	defer func() { _ = state.Close() }()
	var got []GenerationResult
	for steps := 0; ; steps++ {
		if steps > 100 {
			t.Fatal("stepper tidak berhenti")
		}
		done, err := state.Step()
		if err != nil {
			t.Fatalf("Step: %v", err)
		}
		if n := len(state.Results()); n > len(got) {
			got = append(got, state.Results()[n-1])
		}
		if done {
			if !state.Done() {
				t.Fatal("done=true tetapi Done()=false")
			}
			// Step setelah selesai harus no-op.
			again, err := state.Step()
			if err != nil || !again || len(state.Results()) != len(got) {
				t.Fatalf("Step setelah selesai = (%v,%v), results=%d", again, err, len(state.Results()))
			}
			break
		}
	}
	if len(got) != len(want) {
		t.Fatalf("stepper %d token, GenerateStream %d", len(got), len(want))
	}
	for i := range want {
		if got[i].TokenID != want[i].TokenID || got[i].LogProb != want[i].LogProb {
			t.Fatalf("token %d: stepper=%+v stream=%+v", i, got[i], want[i])
		}
	}
}
