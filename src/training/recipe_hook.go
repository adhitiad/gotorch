package training

import (
	"context"
)

// epochHookCallback membungkus Callback pengguna dengan kait akhir epok dan
// akhir pelatihan milik resep. Kait resep berjalan sebelum callback
// pengguna pada titik yang sama; error dari kait resep diteruskan sebagai
// error callback (yang menghentikan run sesuai semantik driver) tanpa
// memanggil callback pengguna pada titik itu.
type epochHookCallback struct {
	next       Callback
	onEpochEnd func(ctx context.Context, result *EpochResult) error
	onTrainEnd func(ctx context.Context, result *TrainResult)
}

func newEpochHookCallback(next Callback, onEpochEnd func(ctx context.Context, result *EpochResult) error, onTrainEnd func(ctx context.Context, result *TrainResult)) Callback {
	if next == nil {
		next = CallbackFunc(func(ctx context.Context, hook string, args ...any) error { return nil })
	}
	return &epochHookCallback{next: next, onEpochEnd: onEpochEnd, onTrainEnd: onTrainEnd}
}

// OnTrainStart implements Callback.
func (c *epochHookCallback) OnTrainStart(ctx context.Context, config *Config) error {
	return c.next.OnTrainStart(ctx, config)
}

// OnTrainEnd implements Callback.
func (c *epochHookCallback) OnTrainEnd(ctx context.Context, result *TrainResult) error {
	if c.onTrainEnd != nil {
		c.onTrainEnd(ctx, result)
	}
	return c.next.OnTrainEnd(ctx, result)
}

// OnEpochStart implements Callback.
func (c *epochHookCallback) OnEpochStart(ctx context.Context, epoch int) error {
	return c.next.OnEpochStart(ctx, epoch)
}

// OnEpochEnd implements Callback.
func (c *epochHookCallback) OnEpochEnd(ctx context.Context, result *EpochResult) error {
	if c.onEpochEnd != nil {
		if err := c.onEpochEnd(ctx, result); err != nil {
			return err
		}
	}
	return c.next.OnEpochEnd(ctx, result)
}

// OnBatchStart implements Callback.
func (c *epochHookCallback) OnBatchStart(ctx context.Context, epoch int, batchIndex int64) error {
	return c.next.OnBatchStart(ctx, epoch, batchIndex)
}

// OnBatchEnd implements Callback.
func (c *epochHookCallback) OnBatchEnd(ctx context.Context, epoch int, batchIndex int64, loss float64, err error) error {
	return c.next.OnBatchEnd(ctx, epoch, batchIndex, loss, err)
}

// recipeTrackingPolicy menyelesaikan kebijakan tracking resep: kebijakan
// eksplisit pemanggil bila ada, selain itu pelacakan best-only dengan arah
// minimize dan patience tak terhingga efektif.
func recipeTrackingPolicy(policy *EarlyStoppingPolicy) (EarlyStoppingPolicy, bool) {
	if policy != nil {
		return *policy, true
	}
	return EarlyStoppingPolicy{Metric: "loss", Direction: MetricMinimize, Patience: 1 << 30}, false
}
