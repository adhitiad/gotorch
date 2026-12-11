package training

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Train mengumpulkan batch berlabel dari loader lalu menjalankan
// SFTTrainer jalur batch pada model hasil load.
func (r *LoadedModelRecipe) Train(ctx context.Context) (*TrainResult, error) {
	if r == nil {
		return nil, fmt.Errorf("%w: nil loaded model recipe", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return nil, context.Canceled
	}
	batches, err := r.collectBatches(ctx)
	if err != nil {
		return nil, err
	}
	if r.trainer == nil {
		if err := r.buildTrainer(int64(len(batches))); err != nil {
			return nil, err
		}
	}
	result, err := r.trainer.TrainBatches(ctx, batches)
	r.lastResult = result
	return result, err
}

// Evaluate menjalankan evaluasi streaming batch berlabel pada loader
// resep dalam mode eval; loss adalah cross-entropy kausal rata-rata
// berbobot token valid.
func (r *LoadedModelRecipe) Evaluate(ctx context.Context) (*EvalResult, error) {
	if r == nil {
		return nil, fmt.Errorf("%w: nil loaded model recipe", errs.ErrInvalidArgument)
	}
	restoreMode := enforceModuleMode(r.model, false)
	defer restoreMode()

	step := func(ctx context.Context, batch *data.Batch) (float64, int64, error) {
		converted, err := labeledBatchFromData(batch)
		if err != nil {
			return 0, 0, err
		}
		nnCtx, err := nn.NewContext(r.tape)
		if err != nil {
			return 0, 0, err
		}
		inputTensor, err := tensor.From[int64](converted.InputIDs, int64(converted.BatchSize), int64(converted.SeqLen))
		if err != nil {
			return 0, 0, err
		}
		inputVar, err := r.tape.NewVariable(inputTensor, false)
		_ = inputTensor.Close()
		if err != nil {
			return 0, 0, err
		}
		logitsVar, err := r.model.Forward(nnCtx, inputVar, append([]int64(nil), converted.AttentionMask...))
		if err != nil {
			return 0, 0, err
		}
		logitsTensor, err := logitsVar.Value()
		if err != nil {
			return 0, 0, err
		}
		metadata, err := logitsTensor.Metadata()
		if err != nil {
			_ = logitsTensor.Close()
			return 0, 0, err
		}
		if metadata.DType() != dtype.Float32 {
			_ = logitsTensor.Close()
			return 0, 0, fmt.Errorf("%w: logits dtype %s, want float32", errs.ErrUnsupportedDType, metadata.DType())
		}
		values, err := tensor.Read[float32](logitsTensor)
		_ = logitsTensor.Close()
		if err != nil {
			return 0, 0, err
		}
		loss, _, tokens, lossErr := computeCausalCrossEntropyLoss(values, metadata.Shape().Dims(), converted.Labels)
		if lossErr != nil {
			return 0, 0, lossErr
		}
		return loss, int64(tokens), nil
	}
	return EvaluateBatches(ctx, r.loader, step, nil)
}
