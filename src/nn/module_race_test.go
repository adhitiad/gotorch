package nn

import (
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

func TestModuleBaseConcurrentAccess(t *testing.T) {
	module, err := NewModule("race")
	if err != nil {
		t.Fatalf("NewModule: %v", err)
	}
	var wg sync.WaitGroup
	errCh := make(chan error, 16)
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			w, err := tensor.From[float32]([]float32{float32(worker), 1}, 2)
			if err != nil {
				errCh <- err
				return
			}
			p, err := NewParameter("p", w, true)
			if err != nil {
				errCh <- err
				return
			}
			name := "p" + string(rune('a'+worker))
			if err := module.RegisterParameter(name, p); err != nil {
				errCh <- err
				return
			}
			_ = module.Parameters()
			_ = module.IsTraining()
			module.Train(worker%2 == 0)
		}(i)
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatalf("concurrent module access: %v", err)
	}
	_ = module.Parameters()
}
