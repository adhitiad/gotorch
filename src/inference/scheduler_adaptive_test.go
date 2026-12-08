package inference

import "testing"

func TestAdaptiveLimitsBounded(t *testing.T) {
	if got := AdaptiveLimits(8, 1, PressureSample{}); got != 8 {
		t.Fatalf("got=%d", got)
	}
	if got := AdaptiveLimits(8, 2, PressureSample{MemoryPressure: 0.95}); got != 4 {
		t.Fatalf("got=%d", got)
	}
	if got := AdaptiveLimits(8, 2, PressureSample{MemoryPressure: 0.99}); got != 2 {
		t.Fatalf("got=%d", got)
	}
	if got := AdaptiveLimits(4, 10, PressureSample{}); got != 4 {
		t.Fatalf("min clamp got=%d", got)
	}
}
