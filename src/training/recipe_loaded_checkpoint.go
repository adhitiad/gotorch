package training

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
)

// Checkpoint menyimpan seluruh state pelatihan yang dapat dipulihkan
// dari resep model hasil load ke file checkpoint v3 (tulis atomik,
// trailer SHA-256): bobot model (StateDict), state optimizer, state
// scheduler penuh, state sampler bila recipe memilikinya, seed dan
// jumlah draw RNG recipe, epoch dan total batch, learning rate, serta
// metadata identitas (source revision, tokenizer revision, template
// version, arsitektur, vocab, dtype, optimizer, langkah akumulasi).
//
// Checkpoint hanya sah di batas langkah optimizer: ia harus dipanggil
// di antara panggilan Train (setelah flush/discard kelompok selesai).
// Keadaan yang TIDAK disimpan dan tidak dipulihkan: graf/gradien tape
// dan kelompok akumulasi yang terbuka (dicegah oleh guard accumStep),
// posisi iterator DataLoader selain state sampler milik recipe,
// durasi/waktu, state callback, mode train/eval model, dan RNG
// inisialisasi model (bobot sudah terkandung di StateDict).
func (r *LoadedModelRecipe) Checkpoint(path string) error {
	if r == nil {
		return fmt.Errorf("%w: nil loaded model recipe", errs.ErrInvalidArgument)
	}
	if r.lastResult == nil {
		return fmt.Errorf("%w: no training run yet", errs.ErrInvalidState)
	}
	if r.trainer != nil && r.trainer.accumStep != 0 {
		return fmt.Errorf("%w: checkpoint during an open accumulation group is not supported", errs.ErrInvalidState)
	}
	return r.saveCheckpoint(path, int64(r.lastResult.EpochsCompleted))
}

func (r *LoadedModelRecipe) saveCheckpoint(path string, epoch int64) error {
	params, err := r.checkpointParams()
	if err != nil {
		return err
	}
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
	checkpoint := NewCheckpoint(epoch, r.totalBatches, r.opt.LearningRate(), genState.Seed, modelState)
	checkpoint.RNGDrawCount = int64(genState.DrawCount)
	checkpoint.SchedulerStep = decodedSched.Step
	checkpoint.SchedulerLR = decodedSched.CurrentLearningRate
	checkpoint.Optimizer = optBytes
	checkpoint.WithSchedulerState(schedBytes)
	if samplerBytes != nil {
		checkpoint.WithSamplerState(samplerBytes)
	}
	if r.adapter != nil {
		adapterBytes, err := r.adapter.MarshalState()
		if err != nil {
			return err
		}
		// Format v4 (versi saat ini) membawa field ini; NewCheckpoint
		// sudah menandai versi saat ini.
		checkpoint.AdapterState = adapterBytes
	}
	r.appendIdentityMetadata(checkpoint)
	return checkpoint.Save(path)
}

func (r *LoadedModelRecipe) appendIdentityMetadata(checkpoint *Checkpoint) {
	resolved := r.model.ResolvedConfig()
	effectiveDType := resolved.DType
	if effectiveDType == dtype.Invalid {
		effectiveDType = dtype.Float64
	}
	checkpoint.WithMetadata("source_revision", r.identity.SourceRevision)
	checkpoint.WithMetadata("tokenizer_revision", r.identity.TokenizerRevision)
	if r.identity.TemplateVersion != "" {
		checkpoint.WithMetadata("template_version", r.identity.TemplateVersion)
	}
	checkpoint.WithMetadata("architecture", r.model.Descriptor().ID)
	checkpoint.WithMetadata("vocab_size", strconv.FormatInt(resolved.VocabularySize, 10))
	checkpoint.WithMetadata("dtype", effectiveDType.String())
	checkpoint.WithMetadata("optimizer", r.opt.Name())
	checkpoint.WithMetadata("accumulation_steps", strconv.Itoa(r.cfg.GradientAccumulationSteps))
	checkpoint.WithMetadata("schema_version", data.InstructionSchemaVersion)
	if r.adapter != nil {
		checkpoint.WithMetadata("adapter_name", r.adapter.Name())
		targets := make([]string, 0)
		for _, wrapper := range r.adapter.Wrappers() {
			target := wrapper.LogicalTarget()
			if target == "" {
				target = wrapper.Name()
			}
			targets = append(targets, target)
		}
		checkpoint.WithMetadata("lora_targets", strings.Join(targets, ","))
	}
}

// Restore memulihkan resep dari checkpoint v3 di path. Identitas
// checkpoint (source revision, tokenizer revision, template version,
// arsitektur) diverifikasi terhadap binding recipe sebelum state apa
// pun diubah; ketidakcocokan ditolak tanpa mutasi. Pemulihan komponen
// memakai RestoreAll yang atomik dengan rollback: model, optimizer
// (termasuk learning rate), scheduler, dan sampler. RNG recipe
// dipulihkan persis dari seed+draw count.
func (r *LoadedModelRecipe) Restore(path string) error {
	if r == nil {
		return fmt.Errorf("%w: nil loaded model recipe", errs.ErrInvalidArgument)
	}
	manager := NewResumeManager(path)
	result, err := manager.Resume()
	if err != nil {
		return err
	}
	if !result.Resumed {
		return fmt.Errorf("%w: no checkpoint at %q", errs.ErrInvalidState, path)
	}
	if err := r.validateCheckpointIdentity(result.Checkpoint); err != nil {
		return err
	}
	params, err := r.checkpointParams()
	if err != nil {
		return err
	}
	if r.adapter != nil {
		if err := r.restoreAdapter(result, params); err != nil {
			return err
		}
	} else if err := result.RestoreAll(r.model, r.opt, params, r.sched, r.sampler); err != nil {
		return err
	}
	r.gen = result.RestoreRNG()
	r.totalBatches = result.Checkpoint.Step
	r.lastResult = &TrainResult{EpochsCompleted: int(result.Checkpoint.Epoch)}
	if r.trainer != nil {
		r.trainer.discardAccumulation()
	}
	return nil
}

func (r *LoadedModelRecipe) validateCheckpointIdentity(checkpoint *Checkpoint) error {
	metadata := checkpoint.Metadata
	requireEqual := func(key, want string) error {
		got, ok := metadata[key]
		if !ok || got != want {
			return fmt.Errorf("%w: checkpoint %s %q does not match recipe identity %q", errs.ErrInvalidArgument, key, got, want)
		}
		return nil
	}
	if err := requireEqual("source_revision", r.identity.SourceRevision); err != nil {
		return err
	}
	if err := requireEqual("tokenizer_revision", r.identity.TokenizerRevision); err != nil {
		return err
	}
	gotTemplate := metadata["template_version"]
	if gotTemplate != r.identity.TemplateVersion {
		return fmt.Errorf("%w: checkpoint template_version %q does not match recipe identity %q", errs.ErrInvalidArgument, gotTemplate, r.identity.TemplateVersion)
	}
	if err := requireEqual("architecture", r.model.Descriptor().ID); err != nil {
		return err
	}
	if vocabText, ok := metadata["vocab_size"]; ok {
		vocab, err := strconv.ParseInt(strings.TrimSpace(vocabText), 10, 64)
		if err != nil || vocab != r.model.ResolvedConfig().VocabularySize {
			return fmt.Errorf("%w: checkpoint vocab_size %q does not match model vocabulary %d", errs.ErrInvalidArgument, vocabText, r.model.ResolvedConfig().VocabularySize)
		}
	}
	return nil
}

// restoreAdapter memulihkan state adapter dan komponen lain untuk
// recipe LoRA. Urutan: validasi payload adapter tanpa mutasi,
// snapshot adapter hidup, LoadState adapter, lalu RestoreAll.
// Kegagalan LoadState atau RestoreAll mengembalikan adapter ke
// snapshot; RestoreAll menangani rollback komponennya sendiri.
// Checkpoint tanpa state adapter (v4 kosong atau versi < 4) ditolak
// eksplisit sebelum mutasi apa pun.
func (r *LoadedModelRecipe) restoreAdapter(result *ResumeResult, params []optim.Param) error {
	checkpoint := result.Checkpoint
	if len(checkpoint.AdapterState) == 0 {
		return fmt.Errorf("%w: checkpoint tidak memiliki state adapter LoRA", errs.ErrInvalidArgument)
	}
	for _, wrapper := range r.adapter.Wrappers() {
		if !wrapper.IsEnabled() {
			return fmt.Errorf("%w: LoRA wrapper %q nonaktif saat restore", errs.ErrInvalidState, wrapper.Name())
		}
		if wrapper.IsMerged() {
			return fmt.Errorf("%w: LoRA wrapper %q merged saat restore", errs.ErrInvalidState, wrapper.Name())
		}
	}
	if err := validateAdapterStateBytes(r.adapter, checkpoint.AdapterState); err != nil {
		return err
	}
	snapshot, err := r.adapter.MarshalState()
	if err != nil {
		return err
	}
	rollback := func() { _ = r.adapter.LoadState(snapshot) }
	if err := r.adapter.LoadState(checkpoint.AdapterState); err != nil {
		rollback()
		return err
	}
	if err := result.RestoreAll(r.model, r.opt, params, r.sched, r.sampler); err != nil {
		rollback()
		return err
	}
	return nil
}
