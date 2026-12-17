//go:build goexperiment.simd && (amd64 || arm64)

package compute

import (
	"context"
	"encoding/binary"
	"math"
	"runtime"
	"sync"
)

func writeSIMDFloat32(arg Argument, values []float32) error {
	// Jalur salin bertipe (T44.2): hasil lengkap sudah berada di values
	// sebelum penulisan dimulai, sehingga copy langsung ke span output
	// menggantikan alokasi buffer mentah + loop encode per elemen.
	if copyFloat32Direct(arg, values) {
		return nil
	}
	raw := make([]byte, len(values)*4)
	for i, value := range values {
		binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(value))
	}
	return writeSIMDBytes(arg, raw)
}

func writeSIMDFloat64(arg Argument, values []float64) error {
	// Pasangan float64 dari jalur salin bertipe di writeSIMDFloat32 (T44.2).
	if copyFloat64Direct(arg, values) {
		return nil
	}
	raw := make([]byte, len(values)*8)
	for i, value := range values {
		binary.LittleEndian.PutUint64(raw[i*8:], math.Float64bits(value))
	}
	return writeSIMDBytes(arg, raw)
}

// parallelFor membagi [0,total) ke worker berbatas dan menunggu semuanya.
// Kontraknya sama dengan ReferenceCPUBackend.parallelFor: cancellation
// kooperatif (output parsial harus dibuang), panic tidak di-recover (workers>1
// = proses berhenti), dan eksekusi bersamaan aman dengan storage output
// terpisah per invokasi.
func (b *simdCPUBackend) parallelFor(ctx context.Context, total int64, fn func(int64, int64) error) error {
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
