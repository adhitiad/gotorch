package optim

import (
	"sync"
	"testing"
)

func TestSGDConcurrentAccess(t *testing.T) {
	opt, err := NewSGD(SGDConfig{LearningRate: 0.01})
	if err != nil {
		t.Fatalf("NewSGD: %v", err)
	}
	var wg sync.WaitGroup
	errCh := make(chan error, 8)
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			for j := 0; j < 100; j++ {
				if err := opt.SetLearningRate(0.01 + float64(worker+j)*0.0001); err != nil {
					errCh <- err
					return
				}
				_ = opt.LearningRate()
				_ = opt.Name()
			}
		}(i)
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatalf("concurrent SGD access: %v", err)
	}
}
