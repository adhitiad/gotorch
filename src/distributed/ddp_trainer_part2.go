package distributed

import (
	"context"
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/training"
)

// Train menjalankan loop pelatihan DDP.
func (d *DDPTrainer) Train(ctx context.Context, samples []DDPSample) (*training.TrainResult, error) {
	if d == nil {
		return nil, fmt.Errorf("%w: DDP trainer must not be nil", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return nil, context.Canceled
	}

	start := time.Now()
	result := &training.TrainResult{}

	if err := d.callback.OnTrainStart(ctx, nil); err != nil {
		return result, err
	}

	for epoch := 1; epoch <= d.config.Epochs; epoch++ {
		if err := ctx.Err(); err != nil {
			result.Error = err
			break
		}

		epochStart := time.Now()
		epochResult := &training.EpochResult{Epoch: epoch}

		if err := d.callback.OnEpochStart(ctx, epoch); err != nil {
			return result, err
		}

		var epochLoss float64
		var batchCount int64
		var active *DDPStepResources
		var activeOwned bool

		d.dist.SetEpoch(int64(epoch - 1))
		indices := d.dist.Indices()
		if len(indices) > 0 && len(samples) == 0 {
			result.Error = fmt.Errorf("%w: samples must not be empty when the sampler has data", errs.ErrInvalidArgument)
			break
		}
		// Semua rank harus mengeluarkan jumlah operasi kolektif yang sama
		// per epok. Rank dengan shard lebih pendek ikut serta pada window
		// kosong (stepFn tidak dipanggil; gradien tertangkap sebagai nol
		// dan bobot nol) sampai shard terpanjang selesai, sehingga urutan
		// kolektif selaras di semua rank.
		maxCount := d.maxShardCount(len(indices))
		for batchIndex := 0; batchIndex < maxCount; batchIndex++ {
			hasSample := batchIndex < len(indices)
			dataIndex := 0
			if hasSample {
				dataIndex = indices[batchIndex]
			}
			if err := ctx.Err(); err != nil {
				result.Error = err
				break
			}
			if err := d.callback.OnBatchStart(ctx, epoch, int64(batchIndex)); err != nil {
				if active != nil {
					d.releaseStepResources(*active, activeOwned)
					active = nil
				}
				return result, err
			}

			if active == nil {
				resources, owned, err := d.acquireStepResources()
				if err != nil {
					result.Error = err
					epochResult.Error = err
					break
				}
				active = &resources
				activeOwned = owned
			}

			loss := 0.0
			if hasSample {
				sample := samples[dataIndex%len(samples)]
				stepLoss, err := d.runStep(ctx, *active, DDPStepSample{
					Input:  sample.InputIDs,
					Target: sample.TargetIDs,
					Label:  sample.Target,
				})
				if err != nil {
					d.releaseStepResources(*active, activeOwned)
					active = nil
					if cbErr := d.callback.OnBatchEnd(ctx, epoch, int64(batchIndex), 0, err); cbErr != nil {
						return result, cbErr
					}
					result.Error = err
					epochResult.Error = err
					break
				}
				loss = stepLoss

				switch d.config.GradientWeighting {
				case GradientWeightingSamples:
					d.windowWeight++
				case GradientWeightingTokens:
					d.windowWeight += float64(len(sample.InputIDs) + len(sample.TargetIDs))
				}
			}

			// Sinkronisasi gradien dan optimizer step terjadi setelah window
			// gradient accumulation selesai. Sebelum itu gradien di-unscale
			// oleh loss scaler dan diperiksa finite; keputusan melewati
			// langkah disepakati semua rank agar tidak ada yang melangkah
			// sendiri saat rank lain melewatkan.
			if d.config.GradientAccumulationSteps <= 1 || d.accumStep >= d.config.GradientAccumulationSteps-1 {
				foundInf, scalerErr := d.scaler.UnscaleAndCheck(active.Context, optim.Parameters(d.model))
				if scalerErr != nil {
					d.releaseStepResources(*active, activeOwned)
					active = nil
					if cbErr := d.callback.OnBatchEnd(ctx, epoch, int64(batchIndex), loss, scalerErr); cbErr != nil {
						return result, cbErr
					}
					result.Error = scalerErr
					epochResult.Error = scalerErr
					break
				}
				anyInf, consensusErr := d.consensusNonFinite(ctx, foundInf)
				if consensusErr != nil {
					d.releaseStepResources(*active, activeOwned)
					active = nil
					if cbErr := d.callback.OnBatchEnd(ctx, epoch, int64(batchIndex), loss, consensusErr); cbErr != nil {
						return result, cbErr
					}
					result.Error = consensusErr
					epochResult.Error = consensusErr
					break
				}
				if d.scaler.Update(anyInf) {
					// Langkah dilewati di semua rank: tidak ada
					// sinkronisasi maupun optimizer step pada window ini.
					d.windowWeight = 0
					d.releaseStepResources(*active, activeOwned)
					active = nil
					activeOwned = false
				} else if d.config.GradientWeighting != GradientWeightingWorldAverage {
					// Pembobotan eksak: gradien lokal diskalakan bobot
					// window lokal, dijumlahkan semua rank, lalu
					// dinormalisasi bobot total. Window tanpa bobot
					// (atau total nol) melewatkan langkah tanpa error.
					localWeight := d.windowWeight
					d.windowWeight = 0
					var stepErr error
					if localWeight > 0 {
						stepErr = training.ScaleGradients(active.Context, optim.Parameters(d.model), localWeight)
					}
					// Sinkronisasi selalu diikuti semua rank (termasuk
					// window kosong rank lain) agar urutan kolektif selaras.
					if stepErr == nil {
						stepErr = d.syncGradientsWith(ctx, active.Context)
					}
					var totalWeight float32
					if stepErr == nil {
						totalWeight, stepErr = d.allReduceWeight(ctx, float32(localWeight))
					}
					if stepErr == nil && localWeight > 0 && totalWeight > 0 {
						stepErr = training.ScaleGradients(active.Context, optim.Parameters(d.model), 1/float64(totalWeight))
					}
					if stepErr == nil && localWeight > 0 && totalWeight > 0 {
						_, _, stepErr = d.clipper.Clip(active.Context, optim.Parameters(d.model))
					}
					if stepErr == nil && localWeight > 0 && totalWeight > 0 {
						stepErr = d.optimizer.Step(active.Context, optim.Parameters(d.model))
					}
					if stepErr != nil {
						d.releaseStepResources(*active, activeOwned)
						active = nil
						if cbErr := d.callback.OnBatchEnd(ctx, epoch, int64(batchIndex), loss, stepErr); cbErr != nil {
							return result, cbErr
						}
						result.Error = stepErr
						epochResult.Error = stepErr
						break
					}
					d.releaseStepResources(*active, activeOwned)
					active = nil
					activeOwned = false
				} else {
					if err := d.syncGradientsWith(ctx, active.Context); err != nil {
						d.releaseStepResources(*active, activeOwned)
						active = nil
						if cbErr := d.callback.OnBatchEnd(ctx, epoch, int64(batchIndex), loss, err); cbErr != nil {
							return result, cbErr
						}
						result.Error = err
						epochResult.Error = err
						break
					}
					if _, _, clipErr := d.clipper.Clip(active.Context, optim.Parameters(d.model)); clipErr != nil {
						d.releaseStepResources(*active, activeOwned)
						active = nil
						if cbErr := d.callback.OnBatchEnd(ctx, epoch, int64(batchIndex), loss, clipErr); cbErr != nil {
							return result, cbErr
						}
						result.Error = clipErr
						epochResult.Error = clipErr
						break
					}
					if err := d.optimizer.Step(active.Context, optim.Parameters(d.model)); err != nil {
						d.releaseStepResources(*active, activeOwned)
						active = nil
						if cbErr := d.callback.OnBatchEnd(ctx, epoch, int64(batchIndex), loss, err); cbErr != nil {
							return result, cbErr
						}
						result.Error = err
						epochResult.Error = err
						break
					}
					d.releaseStepResources(*active, activeOwned)
					active = nil
					activeOwned = false
				}
			}

			if err := d.callback.OnBatchEnd(ctx, epoch, int64(batchIndex), loss, nil); err != nil {
				return result, err
			}

			if hasSample {
				epochLoss += loss
				batchCount++
			}

			d.accumStep++
			if d.config.GradientAccumulationSteps > 1 && d.accumStep >= d.config.GradientAccumulationSteps {
				d.accumStep = 0
			}
		}
		if active != nil {
			d.releaseStepResources(*active, activeOwned)
			active = nil
		}

		if result.Error != nil {
			break
		}

		// Agregasi loss antar worker dengan bobot jumlah batch.
		// Global loss = sum(loss_i) / sum(batchCount_i), bukan rata-rata dari rata-rata lokal.
		aggregatedLoss, aggregatedCount, aggErr := d.aggregateLoss(ctx, epochLoss, batchCount)
		if aggErr != nil {
			result.Error = aggErr
			epochResult.Error = aggErr
			break
		}
		epochLoss = WeightedLoss(aggregatedLoss, aggregatedCount)
		epochResult.Loss = epochLoss
		epochResult.BatchCount = batchCount
		epochResult.Duration = time.Since(epochStart)

		if err := d.callback.OnEpochEnd(ctx, epochResult); err != nil {
			return result, err
		}

		result.EpochsCompleted = epoch
		result.FinalLoss = epochLoss
		result.EpochResults = append(result.EpochResults, *epochResult)
	}

	result.Duration = time.Since(start)

	if cbErr := d.callback.OnTrainEnd(ctx, result); cbErr != nil {
		return result, cbErr
	}

	return result, result.Error
}

// allReduceSumFloat32 menjumlahkan satu nilai float32 di semua rank.
// World size 1 atau engine nil mengembalikan nilai lokal apa adanya.
func (d *DDPTrainer) allReduceSumFloat32(ctx context.Context, value float32) (float32, error) {
	if d.worldSize <= 1 || d.engine == nil {
		return value, nil
	}
	reduced, err := d.engine.AllReduce(ctx, &Tensor{
		Data:  float32sToBytes([]float32{value}),
		DType: "float32",
		Shape: []int64{1},
	})
	if err != nil {
		return 0, err
	}
	values := bytesToFloat32s(reduced.Data)
	if len(values) < 1 {
		return 0, fmt.Errorf("%w: float32 all-reduce payload invalid", errs.ErrInvalidState)
	}
	return values[0], nil
}

// consensusNonFinite menyepakati (lewat all-reduce satu flag float32)
// apakah rank mana pun menemukan gradien tak hingga/NaN pada window ini,
// sehingga update loss scaler dan keputusan skip identik di semua rank.
// World size 1 atau engine nil memakai keputusan lokal.
func (d *DDPTrainer) consensusNonFinite(ctx context.Context, localFound bool) (bool, error) {
	flag := float32(0)
	if localFound {
		flag = 1
	}
	total, err := d.allReduceSumFloat32(ctx, flag)
	if err != nil {
		return false, fmt.Errorf("loss scale consensus: %w", err)
	}
	return localFound || total > 0, nil
}

// allReduceWeight menjumlahkan bobot window semua rank untuk normalisasi
// weighting sampel/token.
func (d *DDPTrainer) allReduceWeight(ctx context.Context, local float32) (float32, error) {
	total, err := d.allReduceSumFloat32(ctx, local)
	if err != nil {
		return 0, fmt.Errorf("weight all-reduce: %w", err)
	}
	return total, nil
}

// maxShardCount menghitung jumlah window maksimum per epok di semua rank
// dari konfigurasi sampler, untuk penyelarasan jumlah kolektif antar-rank.
func (d *DDPTrainer) maxShardCount(localCount int) int {
	s := d.dist
	if s == nil || s.WorldSize <= 0 {
		return localCount
	}
	effective := s.NumData
	if s.DropLast && effective%s.WorldSize != 0 {
		effective -= effective % s.WorldSize
	}
	per := effective / s.WorldSize
	if effective%s.WorldSize != 0 {
		per++
	}
	if per < localCount {
		return localCount
	}
	return per
}

// syncGradients melakukan all-reduce gradien dari semua parameter model pada
// Context yang tersimpan di trainer. Dipertahankan untuk loop pelatihan kustom
// yang mengelola Context sendiri.
func (d *DDPTrainer) syncGradients(ctx context.Context) error {
	return d.syncGradientsWith(ctx, d.ctx)
}

// syncGradientsWith melakukan all-reduce gradien autograd dari nn.Context yang
// diberikan, lalu menulis gradien global kembali ke Context tersebut.
func (d *DDPTrainer) syncGradientsWith(ctx context.Context, nnCtx *nn.Context) error {
	if d.gradSync == nil {
		return fmt.Errorf("%w: gradient synchronizer is nil", errs.ErrInvalidArgument)
	}
	if nnCtx == nil {
		return fmt.Errorf("%w: nn context is nil", errs.ErrInvalidArgument)
	}
	return d.gradSync.Sync(ctx, nnCtx, d.model.Parameters())
}

// WeightedLoss menghitung loss rata-rata tertimbang dari total loss dan total count.
// Definisi: global_loss = sum(local_loss_sum_i) / sum(local_batch_count_i).
// Mengembalikan 0 jika totalCount <= 0.
func WeightedLoss(totalLoss float64, totalCount int64) float64 {
	if totalCount <= 0 {
		return 0
	}
	return totalLoss / float64(totalCount)
}
