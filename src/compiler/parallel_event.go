package compiler

import (
	"context"
	"errors"
	"fmt"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

// Penjadwalan paralel event-driven: RunParallelEventDriven menghilangkan wave
// barrier RunParallel. Step dependen di-dispatch begitu producer terakhirnya
// selesai (bukan setelah seluruh wave selesai), dan pool worker persisten yang
// terbatas menarik tugas siap berikutnya dari antrean bersama (pull-based).
//
// Ini distribusi kerja berbasis pull — ekuivalen efek work-stealing untuk
// tugas tanpa afinitas (worker idle selalu mengambil tugas siap berikutnya),
// bukan work-stealing literal per-thread deque: tidak ada lokalitas tugas di
// sini, sehingga deque per-worker hanya menambah kompleksitas tanpa manfaat.
//
// Jaminan yang diwarisi RunParallel:
//   - Paling banyak plan.MaxWorkers() panggilan executor berjalan bersamaan.
//   - Dependensi data + rantai edge side-effect dihormati; step side-effect
//     mempertahankan urutan plan.
//   - Context turunan: kegagalan/pembatalan pertama menghentikan dispatch baru
//     dan membatalkan pekerjaan in-flight; tensor produksi ditutup pada jalur
//     gagal (closeProducedTensors).
//   - Deteksi siklus, error input hilang, dan pembungkusan error identik
//     dengan Run serial / RunParallel wave.
//
// Perbedaan yang terdokumentasi (dan diuji) dari RunParallel:
//   - Hasil dikirim dalam urutan penyelesaian (streaming), bukan per grup
//     wave; run yang gagal mungkin sudah mengirim hasil step yang selesai
//     sebelum kegagalan — konsumen harus memperlakukan channel sebagai
//     best-effort pada jalur error.
//   - Pemilihan error: di antara error step natural (non-pembatalan), indeks
//     step terkecil menang; abort plan-level (siklus/input hilang) lebih dulu;
//     sisanya error pembatalan.
//   - Worker adalah pool persisten (tanpa spawn goroutine per grup);
//     pembukuan antrean siap/hasil adalah O(len(steps)) dan keduanya berkapasitas
//     len(steps) sehingga pengiriman tidak pernah memblokir — worker tidak bisa
//     macet bahkan saat dispatcher berhenti membaca.
//
// RunParallelEventDriven mensyaratkan Executor yang aman untuk panggilan
// Execute konkuren (seperti RunParallel); CPUExecutor memenuhi syarat setelah
// LoadConstants selesai.
func (e *ExecutionEngine) RunParallelEventDriven(ctx context.Context, results chan<- ExecutionResult) error {
	_, err := e.runParallelEventDriven(ctx, results)
	return err
}

func (e *ExecutionEngine) runParallelEventDriven(ctx context.Context, results chan<- ExecutionResult) (map[ValueID]any, error) {
	if e == nil || e.plan == nil {
		return nil, fmt.Errorf("%w: nil engine", errs.ErrInvalidArgument)
	}
	if e.executor == nil {
		return nil, fmt.Errorf("%w: nil executor", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	steps := e.plan.Steps()
	if len(steps) == 0 {
		e.outputs = make(map[ValueID]any)
		for id, val := range e.inputs {
			e.outputs[id] = val
		}
		return e.outputs, nil
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	indegree, dependents := eventDependencyEdges(steps)

	workers := e.plan.MaxWorkers()
	if workers < 1 {
		workers = 1
	}
	if workers > len(steps) {
		workers = len(steps)
	}
	runCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	stepResults := make(map[ValueID]any, len(e.inputs)+len(steps))
	for id, val := range e.inputs {
		stepResults[id] = val
	}
	fail := func(err error) (map[ValueID]any, error) {
		e.closeProducedTensors(stepResults)
		return nil, err
	}

	// Keduanya berkapasitas len(steps): setiap tugas di-dispatch tepat sekali
	// dan menghasilkan tepat satu outcome, sehingga tidak ada pengiriman yang
	// pernah memblokir (bebas deadlock bahkan setelah dispatcher berhenti).
	readyCh := make(chan eventTask, len(steps))
	outcomeCh := make(chan eventOutcome, len(steps))

	pushed := 0
	// dispatch meng-snapshot input di goroutine dispatcher (satu-satunya
	// pemilik stepResults) sehingga worker tidak pernah mengaksesnya langsung.
	dispatch := func(idx int) error {
		step := steps[idx]
		inputs := make(map[ValueID]any, len(step.Inputs))
		for _, inID := range step.Inputs {
			val, ok := stepResults[inID]
			if !ok {
				return fmt.Errorf("%w: step %d input %d not available", errs.ErrInvalidArgument, step.ID, inID)
			}
			inputs[inID] = val
		}
		// Step tanpa input (mis. placeholder eksplisit) menerima nilai seeded
		// dengan kunci output value (sama seperti Run serial).
		if len(step.Inputs) == 0 {
			for _, outID := range step.Outputs {
				if val, ok := stepResults[outID]; ok {
					inputs[outID] = val
				}
			}
		}
		readyCh <- eventTask{idx: idx, step: step, inputs: inputs}
		pushed++
		return nil
	}

	for i := range steps {
		if indegree[i] != 0 {
			continue
		}
		if err := dispatch(i); err != nil {
			return fail(err)
		}
	}
	if pushed == 0 {
		return fail(fmt.Errorf("%w: execution plan dependencies contain a cycle", errs.ErrInvalidGraph))
	}

	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for task := range readyCh {
				// Short-circuit setelah pembatalan: tugas dalam antrean tidak
				// dieksekusi lagi, tetapi tetap menghasilkan outcome agar
				// dispatcher dapat drain tanpa macet.
				if err := runCtx.Err(); err != nil {
					outcomeCh <- eventOutcome{idx: task.idx, err: err}
					continue
				}
				outputs := make(map[ValueID]any, len(task.step.Outputs))
				err := e.executor.Execute(runCtx, &task.step, task.inputs, outputs)
				outcomeCh <- eventOutcome{idx: task.idx, outputs: outputs, err: err}
			}
		}()
	}

	remaining := len(steps)
	received := 0
	stopping := false
	var abortErr error // error plan-level yang sudah terbungkus (siklus/input hilang)
	var stepErr error  // error executor natural pertama (indeks terkecil menang)
	stepErrIdx := -1
	var cancelSeen error // error kelas-pembatalan pertama dari executor

	stop := func() {
		if !stopping {
			stopping = true
			cancel()
			close(readyCh)
		}
	}
	noteOutcome := func(oc eventOutcome) {
		for outID, val := range oc.outputs {
			stepResults[outID] = val
		}
		if oc.err == nil {
			return
		}
		if isEventCtxErr(oc.err) {
			if cancelSeen == nil {
				cancelSeen = oc.err
			}
			return
		}
		if stepErr == nil || oc.idx < stepErrIdx {
			stepErr = oc.err
			stepErrIdx = oc.idx
		}
	}

	for {
		if stopping {
			// Fase drain: kumpulkan outcome seluruh tugas yang sudah
			// di-dispatch (tanpa dispatch baru) agar tensor produksi
			// in-flight tetap ditutup fail().
			if received >= pushed {
				break
			}
			oc := <-outcomeCh
			received++
			noteOutcome(oc)
			continue
		}
		select {
		case oc := <-outcomeCh:
			received++
			noteOutcome(oc)
			if oc.err != nil {
				stop()
				continue
			}
			remaining--
			if results != nil {
				select {
				case results <- ExecutionResult{StepID: steps[oc.idx].ID, Outputs: steps[oc.idx].Outputs, Err: nil}:
				case <-ctx.Done():
					stop()
					continue
				}
			}
			if remaining == 0 {
				stop()
				continue
			}
			cycle := true
			for _, dep := range dependents[oc.idx] {
				indegree[dep]--
				if indegree[dep] != 0 {
					continue
				}
				if err := dispatch(dep); err != nil {
					abortErr = err
					stop()
					cycle = false
					break
				}
			}
			// Siklus: masih ada step tersisa tetapi tidak ada tugas siap,
			// tidak ada yang in-flight, dan tidak ada yang dalam antrean.
			if cycle && len(readyCh) == 0 && received == pushed {
				abortErr = fmt.Errorf("%w: execution plan dependencies contain a cycle", errs.ErrInvalidGraph)
				stop()
			}
		case <-ctx.Done():
			stop()
		}
	}
	wg.Wait()

	if remaining == 0 {
		e.outputs = stepResults
		return stepResults, nil
	}
	switch {
	case abortErr != nil:
		return fail(abortErr)
	case stepErr != nil:
		step := steps[stepErrIdx]
		return fail(fmt.Errorf("%w: step %d (%s): %w", errs.ErrInvalidArgument, step.ID, step.Op, stepErr))
	case ctx.Err() != nil:
		return fail(ctx.Err())
	case cancelSeen != nil:
		return fail(cancelSeen)
	default:
		// Tidak seharusnya tercapai: stopping dengan remaining > 0 selalu
		// menyisakan tercatat abort/step/cancel error. Pertahanan terakhir.
		err := ctx.Err()
		if err == nil {
			err = fmt.Errorf("%w: event-driven execution stopped without a recorded error", errs.ErrInvalidArgument)
		}
		return fail(err)
	}
}

// eventTask adalah snapshot tugas siap: indeks step, salinan step plan, dan
// input yang sudah di-snapshot dispatcher (worker hanya membaca).
type eventTask struct {
	idx    int
	step   ExecutionStep
	inputs map[ValueID]any
}

// eventOutcome adalah hasil satu tugas ter-dispatch dari worker.
type eventOutcome struct {
	idx     int
	outputs map[ValueID]any
	err     error
}

// isEventCtxErr mengklasifikasikan error executor sebagai akibat pembatalan
// (bukan kegagalan step natural).
func isEventCtxErr(err error) bool {
	return errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded)
}

// eventDependencyEdges membangun graph dependensi step: edge data dari
// step.Dependencies (yang ada dalam plan) + rantai urutan antar step
// side-effect berurutan, identik dengan yang dipakai RunParallel wave.
func eventDependencyEdges(steps []ExecutionStep) (indegree []int, dependents [][]int) {
	indexByID := make(map[NodeID]int, len(steps))
	for i, step := range steps {
		indexByID[step.ID] = i
	}
	indegree = make([]int, len(steps))
	dependents = make([][]int, len(steps))
	edgeSets := make([]map[int]bool, len(steps))
	for i := range steps {
		edgeSets[i] = make(map[int]bool)
	}
	addEdge := func(from, to int) {
		if from == to || edgeSets[to][from] {
			return
		}
		edgeSets[to][from] = true
		indegree[to]++
		dependents[from] = append(dependents[from], to)
	}
	for i, step := range steps {
		for _, depID := range step.Dependencies {
			if depIdx, ok := indexByID[depID]; ok {
				addEdge(depIdx, i)
			}
		}
	}
	prevSideEffect := -1
	for i, step := range steps {
		if step.SideEffects {
			if prevSideEffect >= 0 {
				addEdge(prevSideEffect, i)
			}
			prevSideEffect = i
		}
	}
	return indegree, dependents
}
