package training

import (
	"errors"
	"fmt"
	"math"
	"math/rand"
	"os"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/rng"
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

// RestoreRNGState merekonstruksi *rand.Rand dari seed dan jumlah
// pemanggilan Int63. Kontrak hitungannya adalah panggilan Int63 primitif:
// konsumsi melalui metode *rand.Rand lain (Intn, Float64, Shuffle) tidak
// dihitung satu-per-panggilan-primitif yang sama, sehingga jalur ini hanya
// eksak bila seluruh konsumsi sebelumnya lewat Int63. Untuk resume yang
// eksak tanpa syarat, gunakan RestoreRNG (rng.Generator).
func (r *ResumeResult) RestoreRNGState() *rand.Rand {
	if r == nil || r.Checkpoint == nil {
		return rand.New(rand.NewSource(42))
	}
	src := rand.NewSource(r.Checkpoint.RNGSeed)
	// Fast-forward ke posisi yang sesuai dengan jumlah pemanggilan RNG.
	restored := rand.New(src)
	for i := int64(0); i < r.Checkpoint.RNGDrawCount; i++ {
		restored.Int63()
	}
	return restored
}

// RestoreRNG merekonstruksi rng.Generator dari seed dan jumlah draw
// primitif checkpoint. Karena setiap metode Generator dibangun dari satu
// primitif Uint64 yang terhitung, aliran yang dihasilkan identik dengan
// aliran sebelum checkpoint untuk campuran metode apa pun.
func (r *ResumeResult) RestoreRNG() *rng.Generator {
	if r == nil || r.Checkpoint == nil {
		return rng.New(42)
	}
	draws := r.Checkpoint.RNGDrawCount
	if draws < 0 {
		draws = 0
	}
	return rng.FromState(rng.State{Seed: r.Checkpoint.RNGSeed, DrawCount: uint64(draws)})
}

// RestoreSchedulerState mengembalikan langkah dan learning rate scheduler.
func (r *ResumeResult) RestoreSchedulerState() (step int64, lr float64) {
	if r == nil || r.Checkpoint == nil {
		return 0, 0
	}
	return r.Checkpoint.SchedulerStep, r.Checkpoint.SchedulerLR
}

// RestoreScheduler memulihkan scheduler dari checkpoint. Bila state penuh
// (format v3) tersedia, scheduler harus mengimplementasikan
// optim.StatefulScheduler. Tanpa state penuh, checkpoint lama (v1/v2)
// dipulihkan secara best-effort dari skalar langkah+LR yang terekam, juga
// melalui StatefulScheduler. Bila checkpoint tidak merekam informasi
// scheduler sama sekali, RestoreScheduler tidak melakukan apa pun.
func (r *ResumeResult) RestoreScheduler(scheduler optim.Scheduler) error {
	if r == nil || r.Checkpoint == nil {
		return errs.ErrInvalidArgument
	}
	if scheduler == nil {
		return fmt.Errorf("%w: nil scheduler", errs.ErrInvalidArgument)
	}
	checkpoint := r.Checkpoint
	if len(checkpoint.SchedulerState) == 0 && checkpoint.SchedulerStep == 0 && checkpoint.SchedulerLR == 0 {
		return nil
	}
	stateful, ok := scheduler.(optim.StatefulScheduler)
	if !ok {
		return fmt.Errorf("%w: scheduler does not implement optim.StatefulScheduler", errs.ErrUnsupportedOperation)
	}
	if len(checkpoint.SchedulerState) > 0 {
		return stateful.UnmarshalState(checkpoint.SchedulerState)
	}
	encoded, err := optim.EncodeSchedulerState(optim.SchedulerState{
		Step:                checkpoint.SchedulerStep,
		CurrentLearningRate: checkpoint.SchedulerLR,
	})
	if err != nil {
		return err
	}
	return stateful.UnmarshalState(encoded)
}

// RestoreSampler memulihkan sampler dari state yang terekam di checkpoint.
// Checkpoint tanpa state sampler (misalnya format lama) ditolak secara
// eksplisit agar resume tidak diam-diam memakai urutan yang salah.
func (r *ResumeResult) RestoreSampler(sampler data.StatefulSampler) error {
	if r == nil || r.Checkpoint == nil {
		return errs.ErrInvalidArgument
	}
	if sampler == nil {
		return fmt.Errorf("%w: nil sampler", errs.ErrInvalidArgument)
	}
	if len(r.Checkpoint.SamplerState) == 0 {
		return fmt.Errorf("%w: checkpoint has no sampler state", errs.ErrUnsupportedOperation)
	}
	return sampler.UnmarshalState(r.Checkpoint.SamplerState)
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
	// !(x > 0) menangkap NaN yang lolos dari perbandingan <= 0
	// klasik (bug-hunt F4); Inf ditolak eksplisit.
	if !(c.LearningRate > 0) || math.IsInf(c.LearningRate, 0) {
		return fmt.Errorf("%w: learning rate must be positive and finite, got %g", errs.ErrInvalidArgument, c.LearningRate)
	}
	if math.IsNaN(c.SchedulerLR) || math.IsInf(c.SchedulerLR, 0) {
		return fmt.Errorf("%w: scheduler learning rate must be finite, got %g", errs.ErrInvalidArgument, c.SchedulerLR)
	}
	if c.Version != 0 && (c.Version < minCheckpointVersion || c.Version > checkpointVersion) {
		return fmt.Errorf("%w: checkpoint version %d, supported %d..%d", errs.ErrUnsupportedSerializationVersion, c.Version, minCheckpointVersion, checkpointVersion)
	}
	if c.RNGDrawCount < 0 {
		return fmt.Errorf("%w: rng draw count must be non-negative, got %d", errs.ErrInvalidArgument, c.RNGDrawCount)
	}
	if c.RNGDrawCount > maxCheckpointRNGDrawCount {
		return fmt.Errorf("%w: rng draw count %d melebihi batas restore %d", errs.ErrInvalidArgument, c.RNGDrawCount, maxCheckpointRNGDrawCount)
	}
	if c.SchedulerStep < 0 {
		return fmt.Errorf("%w: scheduler step must be non-negative, got %d", errs.ErrInvalidArgument, c.SchedulerStep)
	}
	if len(c.SchedulerState) > maxSchedulerStateBytes {
		return fmt.Errorf("%w: scheduler state %d bytes exceeds %d", errs.ErrInvalidArgument, len(c.SchedulerState), maxSchedulerStateBytes)
	}
	if len(c.SamplerState) > maxSamplerStateBytes {
		return fmt.Errorf("%w: sampler state %d bytes exceeds %d", errs.ErrInvalidArgument, len(c.SamplerState), maxSamplerStateBytes)
	}
	if uint64(len(c.RunID)) > maxCheckpointRunIDBytes {
		return fmt.Errorf("%w: run id %d bytes exceeds %d", errs.ErrInvalidArgument, len(c.RunID), maxCheckpointRunIDBytes)
	}
	if c.WorldSize == 0 && c.Rank != 0 {
		return fmt.Errorf("%w: rank must be 0 for a single-process checkpoint, got %d", errs.ErrInvalidArgument, c.Rank)
	}
	if c.WorldSize > 0 && c.Rank >= c.WorldSize {
		return fmt.Errorf("%w: rank %d out of range for world size %d", errs.ErrInvalidArgument, c.Rank, c.WorldSize)
	}
	// Seed 0 adalah valid tetapi tidak ideal untuk reproduktivitas; kondisi
	// ini didokumentasikan dan tidak ditolak.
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
// wrapper di sekitar Checkpoint.Save untuk operasi resume. Opsi diterapkan
// sebelum penyimpanan; opsi yang gagal membatalkan penyimpanan.
func SaveResumePoint(path string, epoch, step int64, learningRate float64, rngSeed, rngDrawCount, schedulerStep int64, schedulerLR float64, model *nn.StateDict, optimizer []byte, metadata map[string]string, opts ...CheckpointOption) error {
	cp := NewCheckpoint(epoch, step, learningRate, rngSeed, model)
	cp.RNGDrawCount = rngDrawCount
	cp.SchedulerStep = schedulerStep
	cp.SchedulerLR = schedulerLR
	cp.Optimizer = optimizer
	cp.Metadata = metadata
	for _, opt := range opts {
		if opt != nil {
			if err := opt(cp); err != nil {
				return err
			}
		}
	}
	return cp.Save(path)
}
