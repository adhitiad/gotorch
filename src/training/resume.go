package training

import (
	"errors"
	"fmt"
	"math/rand"
	"os"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
)

// ResumeResult adalah hasil dari operasi resume: checkpoint yang dimuat,
// status yang dipulihkan, dan apakah resume berhasil dari checkpoint yang ada.
type ResumeResult struct {
	// Checkpoint yang dimuat dari file.
	Checkpoint *Checkpoint
	// Resumed berarti resume berhasil dari checkpoint yang ada (bukan awal dari nol).
	Resumed bool
	// EpochFollowing adalah epoch berikutnya yang harus dijalankan (Epoch + 1).
	EpochFollowing int64
	// StepFollowing adalah langkah berikutnya yang harus dijalankan (Step + 1).
	StepFollowing int64
}

// ResumeManager mengelola operasi resume training dari checkpoint.
type ResumeManager struct {
	checkpointPath string
}

// NewResumeManager membentuk ResumeManager untuk path checkpoint yang diberikan.
func NewResumeManager(checkpointPath string) *ResumeManager {
	return &ResumeManager{checkpointPath: checkpointPath}
}

// CheckpointExists melaporkan apakah file checkpoint sudah ada dan dapat dibaca.
func (r *ResumeManager) CheckpointExists() bool {
	_, err := os.Stat(r.checkpointPath)
	return err == nil
}

// Resume memuat checkpoint dan mengembalikan ResumeResult. Jika checkpoint
// tidak ada, mengembalikan ResumeResult dengan Resumed=false. Jika checkpoint
// rusak atau tidak valid, mengembalikan error.
func (r *ResumeManager) Resume() (*ResumeResult, error) {
	if r == nil {
		return nil, errs.ErrInvalidArgument
	}
	if !r.CheckpointExists() {
		return &ResumeResult{
			Checkpoint:     nil,
			Resumed:        false,
			EpochFollowing: 1,
			StepFollowing:  0,
		}, nil
	}

	cp, err := Load(r.checkpointPath)
	if err != nil {
		// Coba deteksi apakah file checkpoint tertulis secara parsial (interupsi).
		if errors.Is(err, errs.ErrInvalidSerialization) {
			return nil, fmt.Errorf("%w: checkpoint file may be corrupted due to interrupted save: %w", errs.ErrInvalidState, err)
		}
		return nil, err
	}

	// Validasi konsistensi checkpoint.
	if err := cp.Validate(); err != nil {
		return nil, fmt.Errorf("%w: checkpoint validation failed: %w", errs.ErrInvalidState, err)
	}

	return &ResumeResult{
		Checkpoint:     cp,
		Resumed:        true,
		EpochFollowing: cp.Epoch + 1,
		StepFollowing:  cp.Step + 1,
	}, nil
}

// RestoreModel memuat state model dari checkpoint ke modul yang diberikan.
func (r *ResumeResult) RestoreModel(module nn.Module) error {
	if r == nil || r.Checkpoint == nil || r.Checkpoint.Model == nil {
		return errs.ErrInvalidArgument
	}
	if module == nil {
		return errs.ErrInvalidArgument
	}
	return nn.LoadStateDict(module, r.Checkpoint.Model)
}

// RestoreOptimizer memuat state optimizer dari checkpoint.
func (r *ResumeResult) RestoreOptimizer(optimizer optim.Optimizer, parameters []optim.Param) error {
	if r == nil || r.Checkpoint == nil {
		return errs.ErrInvalidArgument
	}
	if optimizer == nil {
		return errs.ErrInvalidArgument
	}
	if len(parameters) == 0 {
		return errs.ErrInvalidArgument
	}
	if len(r.Checkpoint.Optimizer) == 0 {
		// Tidak ada state optimizer untuk dimuat (tidak fatal).
		return nil
	}
	return optimizer.UnmarshalState(parameters, r.Checkpoint.Optimizer)
}

// RestoreRNGState merekonstruksi state RNG dari seed dan jumlah pemanggilan.
func (r *ResumeResult) RestoreRNGState() *rand.Rand {
	if r == nil || r.Checkpoint == nil {
		return rand.New(rand.NewSource(42))
	}
	src := rand.NewSource(r.Checkpoint.RNGSeed)
	// Fast-forward ke posisi yang sesuai dengan jumlah pemanggilan RNG.
	rng := rand.New(src)
	for i := int64(0); i < r.Checkpoint.RNGDrawCount; i++ {
		rng.Int63()
	}
	return rng
}

// RestoreSchedulerState mengembalikan langkah dan learning rate scheduler.
func (r *ResumeResult) RestoreSchedulerState() (step int64, lr float64) {
	if r == nil || r.Checkpoint == nil {
		return 0, 0
	}
	return r.Checkpoint.SchedulerStep, r.Checkpoint.SchedulerLR
}

// Validate memeriksa konsistensi checkpoint: model tidak nil, epoch/step
// non-negatif, learning rate valid, dan optimizer state dapat di-parse jika ada.
func (c *Checkpoint) Validate() error {
	if c == nil {
		return errs.ErrInvalidArgument
	}
	if c.Model == nil {
		return fmt.Errorf("%w: model state is required", errs.ErrInvalidArgument)
	}
	if c.Epoch < 0 {
		return fmt.Errorf("%w: epoch must be non-negative, got %d", errs.ErrInvalidArgument, c.Epoch)
	}
	if c.Step < 0 {
		return fmt.Errorf("%w: step must be non-negative, got %d", errs.ErrInvalidArgument, c.Step)
	}
	if c.LearningRate <= 0 {
		return fmt.Errorf("%w: learning rate must be positive, got %g", errs.ErrInvalidArgument, c.LearningRate)
	}
	if c.RNGSeed == 0 && c.RNGDrawCount == 0 {
		// Seed 0 adalah valid tetapi tidak ideal untuk reproduktivitas.
		// Tidak dianggap error, hanya peringatan dalam dokumentasi.
	}
	// Jika optimizer state ada, coba parse untuk memastikan valid.
	if len(c.Optimizer) > 0 {
		if len(c.Optimizer) < 8 {
			return fmt.Errorf("%w: optimizer state too short", errs.ErrInvalidSerialization)
		}
	}
	return nil
}

// CleanPartialCheckpoint menghapus file checkpoint jika ada, biasanya
// dipanggil sebelum mulai training baru setelah deteksi interupsi.
func CleanPartialCheckpoint(path string) error {
	if path == "" {
		return errs.ErrInvalidArgument
	}
	if err := os.Remove(path); err != nil && !os.IsNotExist(err) {
		return err
	}
	return nil
}

// SaveResumePoint menyimpan checkpoint sebagai titik resume. Ini adalah
// wrapper di sekitar Checkpoint.Save untuk operasi resume.
func SaveResumePoint(path string, epoch, step int64, learningRate float64, rngSeed, rngDrawCount, schedulerStep int64, schedulerLR float64, model *nn.StateDict, optimizer []byte, metadata map[string]string) error {
	cp := NewCheckpoint(epoch, step, learningRate, rngSeed, model)
	cp.RNGDrawCount = rngDrawCount
	cp.SchedulerStep = schedulerStep
	cp.SchedulerLR = schedulerLR
	cp.Optimizer = optimizer
	cp.Metadata = metadata
	return cp.Save(path)
}
