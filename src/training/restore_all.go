package training

import (
	"errors"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
)

// RestoreAll memulihkan model, optimizer (termasuk learning rate),
// scheduler, dan sampler dari checkpoint secara atomik sebagai satu
// kesatuan.
//
// Semantiknya dua fase. Fase validasi memeriksa kecukupan komponen
// (checkpoint yang merekam state scheduler/sampler mewajibkan komponen
// terkait diberikan; optimizer memerlukan parameters bila checkpoint
// membawa optimizer state) dan mengambil snapshot komponen yang akan
// diubah. Fase terapkan menjalankan RestoreModel, RestoreOptimizer,
// penetapan learning rate checkpoint, RestoreScheduler, lalu
// RestoreSampler. Bila langkah mana pun gagal, komponen yang sudah
// terapkan dipulihkan dari snapshot dalam urutan sebaliknya dan error
// asli dikembalikan (digabung dengan error rollback bila ada). Dengan
// demikian kegagalan di tengah jalan tidak meninggalkan state pelatihan
// terisi sebagian.
//
// Komponen opsional: scheduler boleh nil bila checkpoint tidak merekam
// state/skalar scheduler; sampler harus nil hanya bila checkpoint tidak
// merekam state sampler. Optimizer state kosong berarti komponen optimizer
// dilewati.
func (r *ResumeResult) RestoreAll(
	module nn.Module,
	optimizer optim.Optimizer,
	parameters []optim.Param,
	scheduler optim.Scheduler,
	sampler data.StatefulSampler,
) error {
	if r == nil || r.Checkpoint == nil {
		return errs.ErrInvalidArgument
	}
	checkpoint := r.Checkpoint
	if module == nil {
		return fmt.Errorf("%w: nil module", errs.ErrInvalidArgument)
	}
	// LR tak finite ditolak di sini (bug-hunt F4): tanpa guard ini,
	// NaN lolos dari kedua perbandingan (> 0 untuk menetapkan,
	// <= 0 untuk menolak) dan restore diam-diam mempertahankan LR
	// lama. Jalur lewat Resume() sudah ditolak Validate; guard ini
	// menutup jalur Load+RestoreAll langsung.
	if math.IsNaN(checkpoint.LearningRate) || math.IsInf(checkpoint.LearningRate, 0) ||
		math.IsNaN(checkpoint.SchedulerLR) || math.IsInf(checkpoint.SchedulerLR, 0) {
		return fmt.Errorf("%w: checkpoint learning rate harus finite", errs.ErrInvalidArgument)
	}

	restoreOptimizer := len(checkpoint.Optimizer) > 0
	if restoreOptimizer {
		if optimizer == nil {
			return fmt.Errorf("%w: optimizer required to restore checkpoint optimizer state", errs.ErrInvalidArgument)
		}
		if len(parameters) == 0 {
			return fmt.Errorf("%w: parameters required to restore checkpoint optimizer state", errs.ErrInvalidArgument)
		}
	}

	schedulerRecorded := len(checkpoint.SchedulerState) > 0 ||
		checkpoint.SchedulerStep > 0 || checkpoint.SchedulerLR > 0
	if scheduler == nil && schedulerRecorded {
		return fmt.Errorf("%w: scheduler required to restore checkpoint scheduler state", errs.ErrInvalidArgument)
	}
	var statefulScheduler optim.StatefulScheduler
	restoreScheduler := false
	if scheduler != nil && schedulerRecorded {
		stateful, ok := scheduler.(optim.StatefulScheduler)
		if !ok {
			return fmt.Errorf("%w: scheduler does not implement optim.StatefulScheduler", errs.ErrUnsupportedOperation)
		}
		statefulScheduler = stateful
		restoreScheduler = true
	}

	if sampler == nil && len(checkpoint.SamplerState) > 0 {
		return fmt.Errorf("%w: sampler required to restore checkpoint sampler state", errs.ErrInvalidArgument)
	}
	if sampler != nil && len(checkpoint.SamplerState) == 0 {
		return fmt.Errorf("%w: checkpoint has no sampler state", errs.ErrUnsupportedOperation)
	}
	restoreSampler := sampler != nil

	// Snapshot fase: tidak ada mutasi yang terjadi sebelum seluruh
	// snapshot berhasil diambil.
	modelSnapshot, err := nn.StateDictOf(module)
	if err != nil {
		return err
	}
	defer modelSnapshot.Close()

	var optimizerSnapshot []byte
	var previousLearningRate float64
	if restoreOptimizer {
		optimizerSnapshot, err = optimizer.MarshalState(parameters)
		if err != nil {
			return err
		}
		previousLearningRate = optimizer.LearningRate()
	}
	var schedulerSnapshot []byte
	if restoreScheduler {
		schedulerSnapshot, err = statefulScheduler.MarshalState()
		if err != nil {
			return err
		}
	}
	var samplerSnapshot []byte
	if restoreSampler {
		samplerSnapshot, err = sampler.MarshalState()
		if err != nil {
			return err
		}
	}

	var rollbacks []func() error
	rollback := func(cause error) error {
		combined := cause
		for index := len(rollbacks) - 1; index >= 0; index-- {
			if rollbackErr := rollbacks[index](); rollbackErr != nil {
				combined = errors.Join(combined, rollbackErr)
			}
		}
		return combined
	}

	if err := r.RestoreModel(module); err != nil {
		return rollback(err)
	}
	rollbacks = append(rollbacks, func() error { return nn.LoadStateDict(module, modelSnapshot) })

	if restoreOptimizer {
		if err := r.RestoreOptimizer(optimizer, parameters); err != nil {
			return rollback(err)
		}
		rollbacks = append(rollbacks, func() error {
			return optimizer.UnmarshalState(parameters, optimizerSnapshot)
		})
		if checkpoint.LearningRate > 0 {
			if err := optimizer.SetLearningRate(checkpoint.LearningRate); err != nil {
				return rollback(err)
			}
			rollbacks = append(rollbacks, func() error {
				return optimizer.SetLearningRate(previousLearningRate)
			})
		}
	}

	if restoreScheduler {
		if err := r.RestoreScheduler(scheduler); err != nil {
			return rollback(err)
		}
		rollbacks = append(rollbacks, func() error {
			return statefulScheduler.UnmarshalState(schedulerSnapshot)
		})
	}

	if restoreSampler {
		if err := r.RestoreSampler(sampler); err != nil {
			return rollback(err)
		}
		rollbacks = append(rollbacks, func() error {
			return sampler.UnmarshalState(samplerSnapshot)
		})
	}

	return nil
}
