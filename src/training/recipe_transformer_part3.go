package training

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Evaluate menjalankan evaluasi streaming pada loader resep dalam mode
// eval; loss adalah cross-entropy rata-rata berbobot token.
func (r *TransformerRecipe) Evaluate(ctx context.Context) (*EvalResult, error) {
	if r == nil {
		return nil, fmt.Errorf("%w: nil transformer recipe", errs.ErrInvalidArgument)
	}
	restoreMode := enforceModuleMode(r.model, false)
	defer restoreMode()

	step := func(ctx context.Context, batch *data.Batch) (float64, int64, error) {
		var weightedLoss float64
		var totalTokens int64
		for _, sample := range batch.Samples() {
			inputValue, ok := sample.Value("input_ids")
			if !ok {
				return 0, 0, fmt.Errorf("%w: sample has no input_ids field", errs.ErrInvalidArgument)
			}
			inputIDs, ok := inputValue.([]int64)
			if !ok {
				return 0, 0, fmt.Errorf("%w: input_ids must be []int64", errs.ErrInvalidArgument)
			}
			// Kontrak T34.1 berlabel didahulukan: labels sejajar input_ids
			// (padding di akhir dibuang lewat attention_mask bila ada).
			// Kontrak legacy input_ids/target_ids dibangun menjadi labels
			// sejajar yang sama.
			var fullSeq []int64
			var labels []int64
			if labelsValue, hasLabels := sample.Value("labels"); hasLabels && labelsValue != nil {
				allLabels, ok := labelsValue.([]int64)
				if !ok {
					return 0, 0, fmt.Errorf("%w: labels must be []int64", errs.ErrInvalidArgument)
				}
				if len(allLabels) != len(inputIDs) {
					return 0, 0, fmt.Errorf("%w: labels length %d != input_ids length %d", errs.ErrInvalidArgument, len(allLabels), len(inputIDs))
				}
				var realLen int
				if attentionValue, hasAttention := sample.Value("attention_mask"); hasAttention && attentionValue != nil {
					attention, ok := attentionValue.([]int64)
					if !ok || len(attention) != len(inputIDs) {
						return 0, 0, fmt.Errorf("%w: attention_mask must be []int64 with input_ids length", errs.ErrInvalidArgument)
					}
					if !isRightPaddedAttention(attention) {
						return 0, 0, fmt.Errorf("%w: attention_mask is not right-padded (1s then 0s)", errs.ErrInvalidArgument)
					}
					realLen = 0
					for _, a := range attention {
						if a == 1 {
							realLen++
						}
					}
				} else {
					realLen = 0
					for i, label := range allLabels {
						if label != data.LabelIgnoreIndex {
							realLen = i + 1
						}
					}
				}
				fullSeq = append([]int64(nil), inputIDs[:realLen]...)
				labels = append([]int64(nil), allLabels[:realLen]...)
			} else {
				targetValue, ok := sample.Value("target_ids")
				if !ok {
					return 0, 0, fmt.Errorf("%w: sample has no target_ids field", errs.ErrInvalidArgument)
				}
				targetIDs, ok := targetValue.([]int64)
				if !ok {
					return 0, 0, fmt.Errorf("%w: target_ids must be []int64", errs.ErrInvalidArgument)
				}
				fullSeq = make([]int64, 0, len(inputIDs)+len(targetIDs))
				fullSeq = append(fullSeq, inputIDs...)
				fullSeq = append(fullSeq, targetIDs...)
				labels = make([]int64, len(fullSeq))
				for i := range labels {
					labels[i] = data.LabelIgnoreIndex
				}
				copy(labels[len(inputIDs):], targetIDs)
			}

			nnCtx, err := nn.NewContext(r.tape)
			if err != nil {
				return 0, 0, err
			}
			inputTensor, err := tensor.From[int64](fullSeq, 1, int64(len(fullSeq)))
			if err != nil {
				return 0, 0, err
			}
			inputVar, err := r.tape.NewVariable(inputTensor, false)
			_ = inputTensor.Close()
			if err != nil {
				return 0, 0, err
			}
			logitsVar, err := r.model.Forward(nnCtx, inputVar, nil)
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
			values, err := tensor.Read[float32](logitsTensor)
			_ = logitsTensor.Close()
			if err != nil {
				return 0, 0, err
			}
			loss, _, tokens, lossErr := computeCausalCrossEntropyLoss(values, metadata.Shape().Dims(), labels)
			if lossErr != nil {
				return 0, 0, lossErr
			}
			weightedLoss += loss * float64(tokens)
			totalTokens += int64(tokens)
		}
		if totalTokens == 0 {
			return 0, 0, nil
		}
		return weightedLoss / float64(totalTokens), totalTokens, nil
	}
	return EvaluateBatches(ctx, r.loader, step, nil)
}

func (r *TransformerRecipe) saveCheckpoint(path string, epoch int64) error {
	params := optim.Parameters(r.model)
	modelState, err := nn.StateDictOf(r.model)
	if err != nil {
		return err
	}
	defer modelState.Close()
	optBytes, err := r.opt.MarshalState(params)
	if err != nil {
		return err
	}
	statefulScheduler, ok := r.sched.(optim.StatefulScheduler)
	if !ok {
		return fmt.Errorf("%w: recipe scheduler does not implement StatefulScheduler", errs.ErrUnsupportedOperation)
	}
	schedBytes, err := statefulScheduler.MarshalState()
	if err != nil {
		return err
	}
	decodedSched, err := optim.DecodeSchedulerState(schedBytes)
	if err != nil {
		return err
	}
	var samplerBytes []byte
	if r.sampler != nil {
		samplerBytes, err = r.sampler.MarshalState()
		if err != nil {
			return err
		}
	}
	genState := r.gen.State()
	checkpoint := NewCheckpoint(epoch+r.epochBase, r.totalBatches, r.opt.LearningRate(), genState.Seed, modelState)
	checkpoint.RNGDrawCount = int64(genState.DrawCount)
	checkpoint.SchedulerStep = decodedSched.Step
	checkpoint.SchedulerLR = decodedSched.CurrentLearningRate
	checkpoint.Optimizer = optBytes
	checkpoint.WithSchedulerState(schedBytes)
	if samplerBytes != nil {
		checkpoint.WithSamplerState(samplerBytes)
	}
	return checkpoint.Save(path)
}

// Checkpoint menyimpan state resep setelah run terakhir. Memerlukan Train
// yang sudah pernah berjalan agar progres terekam.
func (r *TransformerRecipe) Checkpoint(path string) error {
	if r == nil {
		return fmt.Errorf("%w: nil transformer recipe", errs.ErrInvalidArgument)
	}
	if r.lastResult == nil {
		return fmt.Errorf("%w: no training run yet", errs.ErrInvalidState)
	}
	return r.saveCheckpoint(path, int64(r.lastResult.EpochsCompleted))
}
