package nn

import (
	"fmt"
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

// TestDropoutConcurrentForwardRace adalah regresi bug-hunt 2026-12-12:
// Dropout.rng dikonsumsi tanpa sinkronisasi di Forward, sehingga
// Forward konkuren pada modul yang sama (tape terpisah per pemanggil)
// mengalami data race pada *rand.Rand. Test ini dijalankan bermakna
// di bawah -race.
func TestDropoutConcurrentForwardRace(t *testing.T) {
	dropout, err := NewDropout("dropout-race", DropoutConfig{Probability: 0.5, RNG: NewRNG(7)})
	if err != nil {
		t.Fatalf("NewDropout: %v", err)
	}
	defer dropout.Close()
	dropout.Train(true)

	const goroutines = 8
	const iterations = 40
	errCh := make(chan error, goroutines*iterations)
	var wg sync.WaitGroup
	for g := 0; g < goroutines; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < iterations; i++ {
				if err := dropoutForwardOnce(dropout); err != nil {
					errCh <- err
					return
				}
			}
		}()
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatalf("concurrent Dropbox Forward: %v", err)
	}
}

func dropoutForwardOnce(d *Dropout) error {
	tape, err := NewTape()
	if err != nil {
		return fmt.Errorf("NewTape: %w", err)
	}
	defer tape.Close()
	ctx, err := NewContext(tape)
	if err != nil {
		return fmt.Errorf("NewContext: %w", err)
	}
	values := make([]float64, 64)
	for i := range values {
		values[i] = 1
	}
	inputTensor, err := tensor.From(values, 64)
	if err != nil {
		return fmt.Errorf("tensor.From: %w", err)
	}
	input, err := tape.NewVariable(inputTensor, false)
	if err != nil {
		_ = inputTensor.Close()
		return fmt.Errorf("NewVariable: %w", err)
	}
	_, err = d.Forward(ctx, input)
	return err
}
