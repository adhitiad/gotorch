package training

import (
	"context"
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// TrainStep memproses satu batch pelatihan: forward, hitung loss, backward,
// dan kembalikan loss. Implementasi bertanggung jawab untuk nol-kan gradien
// sebelum backward jika diperlukan oleh optimizer.
type TrainStep func(ctx context.Context, epoch int, batchIndex int64) (float64, error)

// Trainer menjalankan siklus pelatihan dengan konfigurasi, callback, dan
// pengelolaan loop yang terdefinisi. Nilai nol tidak valid; gunakan NewTrainer.
type Trainer struct {
	config     *Config
	step       TrainStep
	callback   Callback
	numBatches int64
	lc         *lifecycle
}

// NewTrainer membentuk Trainer baru. config, step, dan callback harus non-nil.
// Callback nil diubah menjadi no-op CallbackFunc. numBatches adalah jumlah
// batch dalam satu epok dan harus positif.
func NewTrainer(config *Config, step TrainStep, callback Callback, numBatches int64) (*Trainer, error) {
	if config == nil {
		return nil, fmt.Errorf("%w: nil config", errs.ErrInvalidArgument)
	}
	if err := config.Validate(); err != nil {
		return nil, err
	}
	if step == nil {
		return nil, fmt.Errorf("%w: nil train step", errs.ErrInvalidArgument)
	}
	if numBatches <= 0 {
		return nil, fmt.Errorf("%w: numBatches must be positive, got %d", errs.ErrInvalidArgument, numBatches)
	}
	if callback == nil {
		callback = CallbackFunc(func(ctx context.Context, hook string, args ...any) error { return nil })
	}
	configCopy := *config
	return &Trainer{
		config:     &configCopy,
		step:       step,
		callback:   callback,
		numBatches: numBatches,
		lc:         newLifecycle(),
	}, nil
}

// Config mengembalikan salinan konfigurasi pelatihan.
func (t *Trainer) Config() *Config {
	if t == nil {
		return nil
	}
	configCopy := *t.config
	return &configCopy
}

// Train menjalankan loop pelatihan untuk jumlah epok yang dikonfigurasi.
// Setiap epok memproses semua batch melalui TrainStep. Context diteruskan ke
// semua langkah dan callback; pembatalan dihormati pada batas aman.
// Loop berhenti pada error fatal atau pembatalan konteks.
//
// Siklus hidup: Train hanya berjalan dari status initialized atau status
// terminal (completed/cancelled/failed) sebagai restart dari epok pertama;
// panggilan saat run lain masih aktif atau setelah Close ditolak dengan
// errs.ErrInvalidState. Status akhir run adalah completed, cancelled
// (konteks batal), atau failed (error langkah/callback). Lihat State dan
// Progress untuk potret berjalan.
func (t *Trainer) Train(ctx context.Context) (*TrainResult, error) {
	if t == nil {
		return nil, fmt.Errorf("%w: nil trainer", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return &TrainResult{Error: context.Canceled}, context.Canceled
	}
	if err := t.lc.begin(StateTraining, t.config.Epochs, t.numBatches); err != nil {
		return &TrainResult{Error: err}, err
	}
	if err := ctx.Err(); err != nil {
		t.lc.finish(ctx, err)
		return &TrainResult{Error: err}, err
	}

	start := time.Now()
	result := &TrainResult{}

	// Panggil OnTrainStart.
	if err := t.callback.OnTrainStart(ctx, t.config); err != nil {
		t.lc.finish(ctx, err)
		return result, fmt.Errorf("%w: OnTrainStart: %v", err, err)
	}

	for epoch := 1; epoch <= t.config.Epochs; epoch++ {
		if t.lc.stopRequested() {
			break
		}
		// Periksa pembatalan sebelum setiap epok.
		if err := ctx.Err(); err != nil {
			result.Error = err
			break
		}

		epochStart := time.Now()
		epochResult := &EpochResult{Epoch: epoch}

		t.lc.setEpoch(epoch)
		if err := t.callback.OnEpochStart(ctx, epoch); err != nil {
			t.lc.finish(ctx, err)
			return result, fmt.Errorf("%w: OnEpochStart epoch %d: %v", err, epoch, err)
		}

		var epochLoss float64
		var batchCount int64
		stopped := false

		for batchIndex := int64(0); batchIndex < t.numBatches; batchIndex++ {
			if t.lc.stopRequested() {
				stopped = true
				break
			}
			// Periksa pembatalan sebelum setiap batch.
			if err := ctx.Err(); err != nil {
				result.Error = err
				break
			}

			t.lc.setBatch(batchIndex)
			if err := t.callback.OnBatchStart(ctx, epoch, batchIndex); err != nil {
				t.lc.finish(ctx, err)
				return result, fmt.Errorf("%w: OnBatchStart epoch %d batch %d: %v", err, epoch, batchIndex, err)
			}

			loss, err := t.step(ctx, epoch, batchIndex)
			if err != nil {
				if cbErr := t.callback.OnBatchEnd(ctx, epoch, batchIndex, 0, err); cbErr != nil {
					t.lc.finish(ctx, cbErr)
					return result, fmt.Errorf("%w: OnBatchEnd epoch %d batch %d: %v", cbErr, epoch, batchIndex, cbErr)
				}
				if ctx.Err() != nil {
					result.Error = ctx.Err()
				} else {
					result.Error = err
				}
				epochResult.Error = err
				if cbErr := t.callback.OnEpochEnd(ctx, epochResult); cbErr != nil {
					t.lc.finish(ctx, cbErr)
					return result, fmt.Errorf("%w: OnEpochEnd epoch %d: %v", cbErr, epoch, cbErr)
				}
				break
			}

			if err := t.callback.OnBatchEnd(ctx, epoch, batchIndex, loss, nil); err != nil {
				t.lc.finish(ctx, err)
				return result, fmt.Errorf("%w: OnBatchEnd epoch %d batch %d: %v", err, epoch, batchIndex, err)
			}
			t.lc.completeBatch()

			epochLoss += loss
			batchCount++
		}

		if stopped || result.Error != nil {
			break
		}

		if batchCount > 0 {
			epochLoss /= float64(batchCount)
		}
		epochResult.Loss = epochLoss
		epochResult.BatchCount = batchCount
		epochResult.Duration = time.Since(epochStart)

		if err := t.callback.OnEpochEnd(ctx, epochResult); err != nil {
			t.lc.finish(ctx, err)
			return result, fmt.Errorf("%w: OnEpochEnd epoch %d: %v", err, epoch, err)
		}

		result.EpochsCompleted = epoch
		result.FinalLoss = epochLoss
		result.EpochResults = append(result.EpochResults, *epochResult)
		t.lc.completeEpoch(epoch)
	}

	result.Duration = time.Since(start)

	// Panggil OnTrainEnd selalu, meski pelatihan gagal.
	if cbErr := t.callback.OnTrainEnd(ctx, result); cbErr != nil {
		t.lc.finish(ctx, cbErr)
		return result, cbErr
	}

	t.lc.finish(ctx, result.Error)
	return result, result.Error
}

// State mengembalikan status siklus hidup trainer.
func (t *Trainer) State() TrainerState {
	if t == nil {
		return StateInitialized
	}
	return t.lc.State()
}

// Progress mengembalikan potret progres trainer saat ini.
func (t *Trainer) Progress() Progress {
	if t == nil {
		return Progress{State: StateInitialized}
	}
	return t.lc.Snapshot()
}

// Reset mengembalikan trainer ke status initialized dengan progres nol.
// Reset saat run aktif atau setelah Close ditolak; jalankan Train lagi
// setelah status terminal juga berarti restart tanpa perlu Reset.
func (t *Trainer) Reset() error {
	if t == nil {
		return fmt.Errorf("%w: nil trainer", errs.ErrInvalidArgument)
	}
	return t.lc.reset()
}

// Close menutup trainer secara permanen. Setelah Close, Train selalu
// ditolak dengan errs.ErrInvalidState. Close saat run aktif ditolak;
// batalkan konteks run terlebih dahulu.
func (t *Trainer) Close() error {
	if t == nil {
		return fmt.Errorf("%w: nil trainer", errs.ErrInvalidArgument)
	}
	return t.lc.close()
}

// RequestStop meminta run yang sedang berjalan berhenti secara anggun
// pada batas batch/epok berikutnya. Run berakhir dengan status completed
// dan hasil parsial tanpa error. Aman dipanggil dari goroutine mana pun
// (termasuk callback); flag direset setiap run dimulai.
func (t *Trainer) RequestStop() {
	if t == nil {
		return
	}
	t.lc.requestStop()
}
