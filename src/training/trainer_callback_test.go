package training

import (
	"context"
	"sync"
)

// countingCallback melacak pemanggilan callback untuk pengujian.
type countingCallback struct {
	trainStart      int
	trainEnd        int
	epochStart      []int
	epochEnd        []int
	batchStart      [][2]int64   // [epoch, batchIndex]
	batchEnd        [][3]float64 // [epoch, batchIndex, loss]
	lastTrainResult *TrainResult
	mu              sync.Mutex
}

func (c *countingCallback) OnTrainStart(ctx context.Context, config *Config) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.trainStart++
	return nil
}

func (c *countingCallback) OnTrainEnd(ctx context.Context, result *TrainResult) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.trainEnd++
	c.lastTrainResult = result
	return nil
}

func (c *countingCallback) OnEpochStart(ctx context.Context, epoch int) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.epochStart = append(c.epochStart, epoch)
	return nil
}

func (c *countingCallback) OnEpochEnd(ctx context.Context, result *EpochResult) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.epochEnd = append(c.epochEnd, result.Epoch)
	return nil
}

func (c *countingCallback) OnBatchStart(ctx context.Context, epoch int, batchIndex int64) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.batchStart = append(c.batchStart, [2]int64{int64(epoch), batchIndex})
	return nil
}

func (c *countingCallback) OnBatchEnd(ctx context.Context, epoch int, batchIndex int64, loss float64, err error) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.batchEnd = append(c.batchEnd, [3]float64{float64(epoch), float64(batchIndex), loss})
	return nil
}

func (c *countingCallback) snapshot() (trainStart, trainEnd int, epochStart, epochEnd []int, batchStart [][2]int64, batchEnd [][3]float64) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.trainStart, c.trainEnd, append([]int(nil), c.epochStart...), append([]int(nil), c.epochEnd...),
		append([][2]int64(nil), c.batchStart...), append([][3]float64(nil), c.batchEnd...)
}
