package compute

import (
	"context"
	"math"
	"runtime"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

func scratchCoords(stack []int64, rank int) ([]int64, []int64) {
	if rank <= len(stack) {
		return stack[:rank], nil
	}
	heap := make([]int64, rank)
	return heap, heap
}

func putScratchCoords([]int64) {}

func byteOffset(base, element, width int64) (int64, error) {
	if base < 0 || element < 0 || width <= 0 || element > (math.MaxInt64-base)/width {
		return 0, errs.ErrShapeOverflow
	}
	delta := element * width
	if base > math.MaxInt64-delta {
		return 0, errs.ErrShapeOverflow
	}
	return base + delta, nil
}

func (b *ReferenceCPUBackend) parallelFor(ctx context.Context, total int64, fn func(int64, int64) error) error {
	if total <= 0 {
		return nil
	}
	workers := b.workers
	if workers < 1 {
		workers = 1
	}
	procs := runtime.GOMAXPROCS(0)
	if workers > procs {
		workers = procs
	}
	if workers == 1 || total == 1 {
		return fn(0, total)
	}
	if int64(workers) > total {
		workers = int(total)
	}
	chunk := (total + int64(workers) - 1) / int64(workers)
	if chunk < 1 {
		chunk = 1
	}
	var (
		wg       sync.WaitGroup
		mu       sync.Mutex
		firstErr error
	)
	setErr := func(err error) {
		if err == nil {
			return
		}
		mu.Lock()
		if firstErr == nil {
			firstErr = err
		}
		mu.Unlock()
	}
	for start := int64(0); start < total; start += chunk {
		end := start + chunk
		if end > total {
			end = total
		}
		if err := ctx.Err(); err != nil {
			setErr(err)
			break
		}
		s, e := start, end
		wg.Add(1)
		go func() {
			defer wg.Done()
			if err := ctx.Err(); err != nil {
				setErr(err)
				return
			}
			setErr(fn(s, e))
		}()
	}
	wg.Wait()
	return firstErr
}
