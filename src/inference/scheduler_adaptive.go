package inference

// PressureSample adalah input untuk adaptive capacity.
type PressureSample struct {
	QueueLen       int
	Active         int
	QueueWaitP95MS int64
	MemoryPressure float64 // 0..1
}

// AdaptiveLimits menurunkan limit dari hard limit berdasarkan pressure.
// Hasil selalu bounded [min,maxHard].
func AdaptiveLimits(maxHard, min int, p PressureSample) int {
	if maxHard < 1 {
		maxHard = 1
	}
	if min < 1 {
		min = 1
	}
	if min > maxHard {
		min = maxHard
	}
	limit := maxHard
	if p.MemoryPressure > 0.9 || p.QueueWaitP95MS > 1000 {
		limit = maxHard / 2
	}
	if p.MemoryPressure > 0.97 {
		limit = min
	}
	if limit < min {
		limit = min
	}
	if limit > maxHard {
		limit = maxHard
	}
	return limit
}
