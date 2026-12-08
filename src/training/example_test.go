package training_test

import (
	"context"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/training"
)

// ExampleNewTrainLoop demonstrates a bounded metric-aware training loop whose
// step returns a deterministic loss.
func ExampleNewTrainLoop() {
	config, err := training.NewConfig(2, 0.01)
	if err != nil {
		panic(err)
	}
	metrics := training.NewMetricSet(training.NewLossMetric())
	step := func(ctx context.Context, epoch int, batchIndex int64) (float64, error) {
		return 1.0 / float64(batchIndex+1), nil
	}

	loop, err := training.NewTrainLoop(config.Epochs, 2, step, metrics, nil)
	if err != nil {
		panic(err)
	}
	defer loop.Close()

	result, err := loop.Run(context.Background())
	if err != nil {
		panic(err)
	}
	fmt.Println(result.EpochsCompleted, result.FinalLoss, metrics.Value("loss"))
	// Output:
	// 2 0.75 0.75
}

// ExampleGradientClipConfig_Validate shows typed configuration validation for
// gradient clipping bounds.
func ExampleGradientClipConfig_Validate() {
	valid := training.GradientClipConfig{MaxNorm: 1.5, MaxValue: 0.5}
	invalid := training.GradientClipConfig{MaxNorm: math.Inf(1)}
	fmt.Println(valid.Validate() == nil)
	fmt.Println(invalid.Validate() != nil)
	// Output:
	// true
	// true
}
