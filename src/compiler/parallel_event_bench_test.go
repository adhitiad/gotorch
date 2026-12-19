package compiler

import (
	"context"
	"math"
	"testing"
)

// busyExec adalah executor sintetis untuk benchmark penjadwalan: tidak
// menghasilkan tensor nyata (output sentinel) dan mensimulasikan biaya per
// step dengan busy work (OpMatMul = heavy, selain itu = light). Angka bersifat
// host-dependent; benchmark ini mengukur penjadwalan (wave vs event), bukan
// komputasi kernel.
type busyExec struct {
	heavy, light int
}

func (b *busyExec) Execute(ctx context.Context, step *ExecutionStep, _ map[ValueID]any, outputs map[ValueID]any) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	iters := b.light
	if step.Op == OpMatMul {
		iters = b.heavy
	}
	acc := 0.0
	for i := 0; i < iters; i++ {
		acc += float64(i)*0.5 + 0.25
	}
	if acc == math.Inf(-1) {
		outputs[ValueID(-1)] = acc // cegah dead-code elimination
	}
	for _, outID := range step.Outputs {
		outputs[outID] = eventSentinel
	}
	return nil
}

// buildStragglerPlan membangun plan penjadwalan: satu step berat independen
// (OpMatMul, straggler) bila withHeavy, plus rantai light panjang yang input
// seed-nya independen dari straggler. Bentuk DAG klasik tempat wave barrier
// wave-based membuang paralelisme: rantai tertahan sampai straggler selesai
// walau producer rantai sendiri sudah selesai jauh lebih awal.
func buildStragglerPlan(chain, workers int, withHeavy bool) *ExecutionPlan {
	steps := make([]ExecutionStep, 0, chain+1)
	if withHeavy {
		// Straggler independen: outputnya tidak dikonsumsi rantai (cabang mati
		// yang sah pada plan penjadwalan sintetis), sehingga satu-satunya
		// keterikatan rantai pada straggler adalah wave barrier.
		steps = append(steps, ExecutionStep{ID: 1, Op: OpMatMul, Outputs: []ValueID{1000}})
	}
	prevID := NodeID(0)
	prevOut := ValueID(7000) // nilai seed input C1 (di-seed via SetInputValue)
	for i := 1; i <= chain; i++ {
		step := ExecutionStep{
			ID:      NodeID(10 + i),
			Op:      OpAdd,
			Inputs:  []ValueID{prevOut},
			Outputs: []ValueID{ValueID(2000 + i)},
		}
		if prevID != 0 {
			step.Dependencies = []NodeID{prevID}
		}
		steps = append(steps, step)
		prevID, prevOut = step.ID, step.Outputs[0]
	}
	return &ExecutionPlan{steps: steps, maxWorkers: workers}
}

func benchStraggler(b *testing.B, mode string, withHeavy bool) {
	b.Helper()
	const chain = 60
	plan := buildStragglerPlan(chain, 2, withHeavy)
	exec := &busyExec{heavy: 3_000_000, light: 40_000}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		engine := NewExecutionEngine(plan, exec)
		// Seed nilai input C1 (rantai selalu memakai nilai seed 7000).
		engine.SetInputValue(ValueID(7000), eventSentinel)
		var err error
		if mode == "wave" {
			err = engine.RunParallel(context.Background(), nil)
		} else {
			err = engine.RunParallelEventDriven(context.Background(), nil)
		}
		if err != nil {
			b.Fatalf("run %s: %v", mode, err)
		}
	}
}

// BenchmarkStragglerWave mengukur penjadwalan wave pada DAG straggler:
// rantai light tertahan wave barrier sampai step berat selesai.
func BenchmarkStragglerWave(b *testing.B) { benchStraggler(b, "wave", true) }

// BenchmarkStragglerEvent mengukur penjadwalan event-driven pada DAG straggler
// yang sama: rantai light maju segera saat producer-nya selesai.
func BenchmarkStragglerEvent(b *testing.B) { benchStraggler(b, "event", true) }

// BenchmarkUniformWave mengukur wave pada rantai light murni (tanpa straggler)
// sebagai pembanding regresi: tidak ada paralelisme yang dieksploitasi di DAG
// ini, sehingga kedua mode seharusnya berkecepatan serupa.
func BenchmarkUniformWave(b *testing.B) { benchStraggler(b, "wave", false) }

// BenchmarkUniformEvent mengukur event-driven pada rantai light murni.
func BenchmarkUniformEvent(b *testing.B) { benchStraggler(b, "event", false) }
