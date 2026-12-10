package rag

import (
	"context"
	"fmt"
	"sort"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

// Runnable adalah satuan komposisi ala LangChain:transformasi input
// menjadi output yang dapat dirangkai dengan Pipe dan Parallel.
type Runnable interface {
	Run(ctx context.Context, input any) (any, error)
}

// RunnableFunc menyesuaikan fungsi biasa menjadi Runnable.
type RunnableFunc func(ctx context.Context, input any) (any, error)

// Run menjalankan fungsi dengan pemeriksaan ctx dan nil.
func (f RunnableFunc) Run(ctx context.Context, input any) (any, error) {
	if f == nil {
		return nil, fmt.Errorf("%w: runnable function is nil", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return nil, errs.ErrInvalidArgument
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return f(ctx, input)
}

type pipeRunnable struct{ steps []Runnable }

// Pipe merangkai runnable secara berurutan: output tiap langkah menjadi
// input langkah berikutnya.
func Pipe(first Runnable, rest ...Runnable) (Runnable, error) {
	if first == nil {
		return nil, fmt.Errorf("%w: pipe first runnable is nil", errs.ErrInvalidArgument)
	}
	steps := make([]Runnable, 0, len(rest)+1)
	steps = append(steps, first)
	for _, step := range rest {
		if step == nil {
			return nil, fmt.Errorf("%w: pipe step is nil", errs.ErrInvalidArgument)
		}
		steps = append(steps, step)
	}
	return &pipeRunnable{steps: steps}, nil
}

func (p *pipeRunnable) Run(ctx context.Context, input any) (any, error) {
	current := input
	for _, step := range p.steps {
		next, err := step.Run(ctx, current)
		if err != nil {
			return nil, err
		}
		current = next
	}
	return current, nil
}

type parallelRunnable struct {
	keys     []string
	branches map[string]Runnable
	maxConc  int
}

// Parallel menjalankan cabang-cabang secara konkuren dengan batas
// konkurensi (nol berarti semua cabang sekaligus, dibatasi jumlah cabang)
// dan menggabungkan hasil sebagai map. Error deterministik: bila beberapa
// cabang gagal, error dari kunci terkecil (leksikografis) yang dilaporkan.
func Parallel(branches map[string]Runnable, maxConcurrent int) (Runnable, error) {
	if len(branches) == 0 {
		return nil, fmt.Errorf("%w: parallel requires at least one branch", errs.ErrInvalidArgument)
	}
	if maxConcurrent < 0 {
		return nil, fmt.Errorf("%w: parallel max concurrent must be non-negative", errs.ErrInvalidArgument)
	}
	keys := make([]string, 0, len(branches))
	for key, branch := range branches {
		if branch == nil {
			return nil, fmt.Errorf("%w: parallel branch %q is nil", errs.ErrInvalidArgument, key)
		}
		keys = append(keys, key)
	}
	sort.Strings(keys)
	copied := make(map[string]Runnable, len(branches))
	for k, v := range branches {
		copied[k] = v
	}
	limit := maxConcurrent
	if limit <= 0 || limit > len(keys) {
		limit = len(keys)
	}
	return &parallelRunnable{keys: keys, branches: copied, maxConc: limit}, nil
}

func (p *parallelRunnable) Run(ctx context.Context, input any) (any, error) {
	if ctx == nil {
		return nil, errs.ErrInvalidArgument
	}
	type slot struct {
		value any
		err   error
	}
	slots := make([]slot, len(p.keys))
	sem := make(chan struct{}, p.maxConc)
	var wg sync.WaitGroup
	for i, key := range p.keys {
		wg.Add(1)
		go func(idx int, branch Runnable) {
			defer wg.Done()
			// Panic cabang di goroutine sendiri tidak dapat direcover
			// pemanggil; ubah menjadi error slot cabang ini agar
			// proses tetap hidup dan error terlaporkan seperti cabang
			// biasa.
			defer func() {
				if recovered := recover(); recovered != nil {
					slots[idx].err = fmt.Errorf("parallel branch %q panicked: %v", p.keys[idx], recovered)
				}
			}()
			select {
			case sem <- struct{}{}:
			case <-ctx.Done():
				slots[idx].err = ctx.Err()
				return
			}
			defer func() { <-sem }()
			value, err := branch.Run(ctx, input)
			slots[idx] = slot{value: value, err: err}
		}(i, p.branches[key])
	}
	wg.Wait()
	for i, slot := range slots {
		if slot.err != nil {
			return nil, fmt.Errorf("parallel branch %q: %w", p.keys[i], slot.err)
		}
	}
	out := make(map[string]any, len(p.keys))
	for i, key := range p.keys {
		out[key] = slots[i].value
	}
	return out, nil
}
