package quantization

import (
	"fmt"
	"sync"
	"testing"
)

func TestMixedPrecisionExecutorConcurrentAccess(t *testing.T) {
	exec, err := NewMixedPrecisionExecutor(DefaultMixedPrecisionPolicy())
	if err != nil {
		t.Fatalf("NewMixedPrecisionExecutor: %v", err)
	}
	var wg sync.WaitGroup
	errCh := make(chan error, 16)
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			name := fmt.Sprintf("p%d", worker)
			if err := exec.RegisterParameter(name, []float32{float32(worker), 1}); err != nil {
				errCh <- err
				return
			}
			for j := 0; j < 50; j++ {
				_, _ = exec.GetParameter(name)
				_ = exec.Stats()
			}
		}(i)
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatalf("concurrent executor access: %v", err)
	}
	_ = exec.Close()
}
