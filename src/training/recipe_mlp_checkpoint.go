package training

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
)

func (r *MLPRegressor) saveCheckpoint(path string, epoch int64) error {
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
	// Epoch parameter adalah epok run ini; base kumulatif dari
	// Restore ditambahkan di sini (satu titik untuk semua pemanggil:
	// Checkpoint dan best-checkpoint hook).
	checkpoint := NewCheckpoint(epoch+r.epochBase, r.stepBase+r.trainer.Progress().Step, r.opt.LearningRate(), genState.Seed, modelState)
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

// Checkpoint menyimpan state resep saat ini (model, optimizer, scheduler,
// sampler, RNG, progres trainer) sebagai checkpoint versi 3.
func (r *MLPRegressor) Checkpoint(path string) error {
	if r == nil {
		return fmt.Errorf("%w: nil mlp regressor", errs.ErrInvalidArgument)
	}
	return r.saveCheckpoint(path, int64(r.trainer.Progress().EpochsCompleted))
}

// Restore memulihkan resep dari checkpoint versi 3 di path. Run berikutnya
// melanjutkan dari state tersebut; loader resep harus menghasilkan urutan
// batch yang sama (sampler dipulihkan dari state sampler checkpoint).
func (r *MLPRegressor) Restore(path string) error {
	if r == nil {
		return fmt.Errorf("%w: nil mlp regressor", errs.ErrInvalidArgument)
	}
	manager := NewResumeManager(path)
	result, err := manager.Resume()
	if err != nil {
		return err
	}
	if !result.Resumed {
		return fmt.Errorf("%w: no checkpoint at %q", errs.ErrInvalidState, path)
	}
	if err := result.RestoreAll(r.model, r.opt, optim.Parameters(r.model), r.sched, r.sampler); err != nil {
		return err
	}
	r.gen = result.RestoreRNG()
	// Pulihkan progres kumulatif agar Checkpoint segera sesudah
	// Restore (dan sesudah training lanjutan) menulis lineage yang
	// benar, bukan nol/run-terakhir saja (regresi D5-1).
	r.epochBase = result.Checkpoint.Epoch
	r.stepBase = result.Checkpoint.Step
	return nil
}
