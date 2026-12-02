package training

import (
	"sync"
	"testing"
)

func TestMetricSetConcurrentAccess(t *testing.T) {
	set := NewMetricSet(NewLossMetric())
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			for j := 0; j < 100; j++ {
				set.Update("loss", float64(worker+j), 1)
				_ = set.Values()
				_ = set.Value("loss")
				_ = set.Len()
			}
		}(i)
	}
	wg.Wait()
	set.Reset()
	if got := set.Len(); got < 1 {
		t.Fatalf("unexpected metric count: %d", got)
	}
}
