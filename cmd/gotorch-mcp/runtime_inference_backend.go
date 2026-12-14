// Package main — runtime_inference_backend.go mengadaptasi generator GGUF
// yang sudah ada (src/inference, TASK_14/TASK_30) ke kontrak ModelBackend
// ModelRuntime (src/inference/model_runtime.go) dan menyediakan manajer
// alias-ke-runtime yang minimal untuk alat MCP run_bounded_inference
// (TASK_46 T46.3). Manajer ini bukan scheduler umum: ia hanya memetakan
// alias allowlist operator ke ModelRuntime yang sudah dimuat saat startup
// dan meneruskan panggilan ke ModelRuntime.Run, yang menegakkan batas
// in-flight, antrean, dan reservasi workspace yang ada.
package main

import (
	"context"
	"fmt"
	"sort"
	"sync"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/inference"
)

// boundedGenerateInput adalah input kanonik satu panggilan inferensi MCP.
// Hanya prompt terbatasi dan batas token output eksplisit yang diterima;
// tidak ada jalur, URL, opsi loader, atau override backend.
type boundedGenerateInput struct {
	Prompt          string
	MaxOutputTokens int
}

// boundedGenerateOutput adalah output kanonik backend inferensi MCP.
type boundedGenerateOutput struct {
	Text            string
	TokensGenerated int
}

// textGenerator adalah subset GGUFGenerator yang dipakai adapter. Dibuat
// baru per panggilan agar MaxNewTokens per-request berlaku tanpa mengubah
// state generator bersama.
type textGenerator interface {
	Generate(ctx context.Context, prompt string) (*inference.TextResult, error)
}

// generateFunc adalah pabrik generation per panggilan untuk pengujian adapter
// tanpa bobot model.
type generateFunc func(ctx context.Context, prompt string, maxOutputTokens int) (*inference.TextResult, error)

// ggufTextBackend membungkus LoadedModel GGUF sebagai inference.ModelBackend.
// Kepemilikan: backend memiliki model dan file GGUF sumber; Close menutup
// model lalu berkas sumber tepat sekali melalui jalur ModelRuntime.
type ggufTextBackend struct {
	model     inference.LoadedModel
	tokenizer data.Tokenizer
	limits    inference.TextLimits
	file      interface{ Close() error }
	generate  generateFunc
}

var _ inference.ModelBackend = (*ggufTextBackend)(nil)

// greedySamplingConfig adalah sampling deterministik yang sama dengan CLI
// cmd/gguf: temperature 0 berarti decoding greedy (argmax), independen seed.
func greedySamplingConfig() generation.SamplingConfig {
	return generation.SamplingConfig{Temperature: 0, RepetitionPenalty: 1.0, Seed: 42}
}

func (b *ggufTextBackend) Validate(_ context.Context) error {
	if b == nil || b.model == nil {
		return fmt.Errorf("%w: loaded GGUF model is required", errs.ErrInvalidArgument)
	}
	if b.tokenizer == nil && b.generate == nil {
		return fmt.Errorf("%w: model tokenizer is required for text generation", errs.ErrInvalidArgument)
	}
	descriptor := b.model.Descriptor()
	if descriptor == nil {
		return fmt.Errorf("%w: loaded model descriptor is required", errs.ErrInvalidArgument)
	}
	if err := descriptor.Validate(); err != nil {
		return err
	}
	return b.limits.Validate()
}

// Prepare tidak melakukan pekerjaan tambahan: model sudah dimuat operator
// saat startup dan tidak ada alokasi per-backend yang tertunda.
func (b *ggufTextBackend) Prepare(_ context.Context) error { return nil }

// Warmup sengaja no-op: menjalankan forward dummy saat startup akan
// membakar compute tanpa bukti manfaat, dan kesiapan dibuktikan oleh
// transisi Load oleh ModelRuntime, bukan oleh forward tiruan.
func (b *ggufTextBackend) Warmup(_ context.Context) error { return nil }

// Infer menjalankan satu generation terbatasi. Konteks diteruskan apa adanya
// ke tokenizer dan generation loop sehingga pembatalan MCP menghentikan
// pekerjaan secepat aman.
func (b *ggufTextBackend) Infer(ctx context.Context, input any) (any, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	request, ok := input.(boundedGenerateInput)
	if !ok {
		return nil, fmt.Errorf("%w: unsupported inference input type", errs.ErrInvalidArgument)
	}
	if request.Prompt == "" {
		return nil, fmt.Errorf("%w: prompt is required", errs.ErrInvalidArgument)
	}
	limits := withDefaultsForBackend(b.limits)
	if request.MaxOutputTokens < 1 || request.MaxOutputTokens > limits.MaxNewTokens {
		return nil, fmt.Errorf("%w: max_output_tokens %d outside [1, %d]", errs.ErrInvalidArgument, request.MaxOutputTokens, limits.MaxNewTokens)
	}
	var result *inference.TextResult
	var err error
	if b.generate != nil {
		result, err = b.generate(ctx, request.Prompt, request.MaxOutputTokens)
	} else {
		var generator textGenerator
		generator, err = b.newGenerator(request.MaxOutputTokens)
		if err == nil {
			result, err = generator.Generate(ctx, request.Prompt)
		}
	}
	if err != nil {
		return nil, err
	}
	if result == nil {
		return nil, fmt.Errorf("%w: generation returned no result", errs.ErrInternal)
	}
	return boundedGenerateOutput{Text: result.Text, TokensGenerated: len(result.GeneratedIDs)}, nil
}

func (b *ggufTextBackend) newGenerator(maxOutputTokens int) (textGenerator, error) {
	limits := withDefaultsForBackend(b.limits)
	limits.MaxNewTokens = maxOutputTokens
	return inference.NewGGUFGenerator(b.model, b.tokenizer, inference.GGUFGeneratorOptions{
		Limits:   limits,
		Sampling: greedySamplingConfig(),
	})
}

// Close menutup model termuat lalu berkas sumber. ModelRuntime menjamin
// Close backend dipanggil tepat sekali; penutupan berkas mengikuti model
// agar tidak ada pembacaan tensor yang tertunda setelah model dilepas.
func (b *ggufTextBackend) Close(ctx context.Context) error {
	if b == nil {
		return nil
	}
	var modelErr error
	if b.model != nil {
		modelErr = b.model.Close(ctx)
	}
	if b.file != nil {
		if err := b.file.Close(); err != nil && modelErr == nil {
			modelErr = err
		}
	}
	return modelErr
}

// withDefaultsForBackend menerapkan default TextLimits yang sama dengan
// inference.TextLimits.withDefaults bila field belum diatur wiring.
func withDefaultsForBackend(l inference.TextLimits) inference.TextLimits {
	if l.MaxBatchSize <= 0 {
		l.MaxBatchSize = 1
	}
	if l.MaxPromptTokens <= 0 {
		l.MaxPromptTokens = 2048
	}
	if l.MaxNewTokens <= 0 {
		l.MaxNewTokens = 128
	}
	if l.MaxTotalTokens <= 0 {
		l.MaxTotalTokens = l.MaxPromptTokens + l.MaxNewTokens
	}
	return l
}

// BoundedInferenceModels adalah manajer minimal alias -> ModelRuntime yang
// sudah dimuat. Ia tidak memuat model sendiri, tidak menjadwalkan antrean
// umum, dan tidak menerima identitas model dari pemanggil selain alias
// allowlist yang sudah diverifikasi handler.
type BoundedInferenceModels struct {
	mu      sync.RWMutex
	byAlias map[string]*inference.ModelRuntime
}

func NewBoundedInferenceModels() *BoundedInferenceModels {
	return &BoundedInferenceModels{byAlias: make(map[string]*inference.ModelRuntime)}
}

// Add mendaftarkan runtime untuk alias. Alias duplikat menggantikan entri
// lama hanya bila runtime lama sudah ditutup pemanggil; pemanggil wiring
// bertanggung jawab atas urutan tersebut.
func (m *BoundedInferenceModels) Add(alias string, runtime *inference.ModelRuntime) {
	if m == nil || runtime == nil || alias == "" {
		return
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	m.byAlias[alias] = runtime
}

// Len melaporkan jumlah model terikat.
func (m *BoundedInferenceModels) Len() int {
	if m == nil {
		return 0
	}
	m.mu.RLock()
	defer m.mu.RUnlock()
	return len(m.byAlias)
}

// Ready melaporkan apakah alias terikat pada runtime berstatus Ready.
func (m *BoundedInferenceModels) Ready(alias string) bool {
	runtime := m.get(alias)
	return runtime != nil && runtime.State() == inference.RuntimeStateReady
}

// ReadyCount melaporkan jumlah alias terikat yang runtime-nya Ready.
func (m *BoundedInferenceModels) ReadyCount() int {
	if m == nil {
		return 0
	}
	m.mu.RLock()
	runtimes := make([]*inference.ModelRuntime, 0, len(m.byAlias))
	for _, runtime := range m.byAlias {
		runtimes = append(runtimes, runtime)
	}
	m.mu.RUnlock()
	count := 0
	for _, runtime := range runtimes {
		if runtime.State() == inference.RuntimeStateReady {
			count++
		}
	}
	return count
}

// QueueDepth melaporkan kedalaman antrean inferensi terukur saat ini:
// jumlahan InFlight+Queued seluruh runtime terikat dari Stats
// ModelRuntime. Ini pengukuran titik-waktu, bukan kapasitas.
func (m *BoundedInferenceModels) QueueDepth() int64 {
	if m == nil {
		return 0
	}
	m.mu.RLock()
	runtimes := make([]*inference.ModelRuntime, 0, len(m.byAlias))
	for _, runtime := range m.byAlias {
		runtimes = append(runtimes, runtime)
	}
	m.mu.RUnlock()
	var depth int64
	for _, runtime := range runtimes {
		stats := runtime.Snapshot().Stats
		depth += stats.InFlight + stats.Queued
	}
	return depth
}

// Capabilities mengembalikan snapshot kapasitas runtime terikat.
func (m *BoundedInferenceModels) Capabilities(alias string) (inference.CapabilitySnapshot, bool) {
	runtime := m.get(alias)
	if runtime == nil {
		return inference.CapabilitySnapshot{}, false
	}
	return runtime.Capabilities(), true
}

func (m *BoundedInferenceModels) get(alias string) *inference.ModelRuntime {
	if m == nil {
		return nil
	}
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.byAlias[alias]
}

// Run menjalankan satu panggilan terbatasi melalui ModelRuntime.Run milik
// alias. Panic pada backend dipulihkan di sini dan dikembalikan sebagai
// ErrInternal generik agar tidak ada detail internal yang bocor dan
// reservasi ModelRuntime tetap dilepas oleh defer internalnya.
func (m *BoundedInferenceModels) Run(ctx context.Context, alias string, input boundedGenerateInput) (boundedGenerateOutput, inference.CapabilitySnapshot, error) {
	runtime := m.get(alias)
	if runtime == nil {
		return boundedGenerateOutput{}, inference.CapabilitySnapshot{}, fmt.Errorf("%w: model runtime not bound", errs.ErrInvalidState)
	}
	caps := runtime.Capabilities()
	output, err := runModelRuntimeSafely(ctx, runtime, input)
	if err != nil {
		return boundedGenerateOutput{}, caps, err
	}
	generated, ok := output.(boundedGenerateOutput)
	if !ok {
		return boundedGenerateOutput{}, caps, fmt.Errorf("%w: unexpected inference output type", errs.ErrInternal)
	}
	return generated, caps, nil
}

func runModelRuntimeSafely(ctx context.Context, runtime *inference.ModelRuntime, input boundedGenerateInput) (output any, err error) {
	defer func() {
		if recovered := recover(); recovered != nil {
			output = nil
			err = fmt.Errorf("%w: inference backend failure", errs.ErrInternal)
		}
	}()
	return runtime.Run(ctx, input)
}

// Close menutup semua runtime terikat dalam urutan alias deterministik dan
// mengembalikan error pertama yang dibatasi.
func (m *BoundedInferenceModels) Close(ctx context.Context) error {
	if m == nil {
		return nil
	}
	m.mu.RLock()
	aliases := make([]string, 0, len(m.byAlias))
	runtimes := make(map[string]*inference.ModelRuntime, len(m.byAlias))
	for alias, runtime := range m.byAlias {
		aliases = append(aliases, alias)
		runtimes[alias] = runtime
	}
	m.mu.RUnlock()
	sort.Strings(aliases)
	var firstErr error
	for _, alias := range aliases {
		if err := runtimes[alias].Close(ctx); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}

// estimateWorkspaceBytes menghitung estimasi konservatif byte workspace per
// run dari deskriptor model: cache KV F32 untuk konteks penuh ditambah
// staging teks. Estimasi ini dipakai sebagai reservasi ModelRuntime.Run
// (workspace per run dan batas memori total), bukan klaim pengukuran eksak.
// Overflow atau dimensi tidak valid menghasilkan error (fail closed).
func estimateWorkspaceBytes(descriptor *inference.ModelDescriptor, maxContextTokens, maxInputBytes int) (int64, error) {
	if descriptor == nil {
		return 0, fmt.Errorf("%w: model descriptor is required", errs.ErrInvalidArgument)
	}
	if err := descriptor.Validate(); err != nil {
		return 0, err
	}
	if maxContextTokens < 1 {
		return 0, fmt.Errorf("%w: max context tokens must be positive", errs.ErrInvalidArgument)
	}
	if maxInputBytes < 0 {
		return 0, fmt.Errorf("%w: max input bytes must not be negative", errs.ErrInvalidArgument)
	}
	kvHeads := descriptor.KeyValueHeads
	if kvHeads <= 0 {
		kvHeads = descriptor.QueryHeads
	}
	headDim := descriptor.HiddenSize
	if descriptor.QueryHeads > 0 && descriptor.HiddenSize%descriptor.QueryHeads == 0 {
		headDim = descriptor.HiddenSize / descriptor.QueryHeads
	}
	kvBytes, err := checkedMulInt64(descriptor.Layers, kvHeads)
	if err != nil {
		return 0, err
	}
	kvBytes, err = checkedMulInt64(kvBytes, headDim)
	if err != nil {
		return 0, err
	}
	kvBytes, err = checkedMulInt64(kvBytes, int64(maxContextTokens))
	if err != nil {
		return 0, err
	}
	kvBytes, err = checkedMulInt64(kvBytes, 2*4) // K dan V, F32.
	if err != nil {
		return 0, err
	}
	workspace, err := checkedAddInt64(kvBytes, int64(maxInputBytes))
	if err != nil {
		return 0, err
	}
	// Staging output teks: perkiraan kasar 16 byte per token output.
	staging, err := checkedMulInt64(int64(maxContextTokens), 16)
	if err != nil {
		return 0, err
	}
	return checkedAddInt64(workspace, staging)
}

func checkedMulInt64(a, b int64) (int64, error) {
	if a < 0 || b < 0 {
		return 0, fmt.Errorf("%w: negative workspace dimension", errs.ErrInvalidArgument)
	}
	if a > 0 && b > (1<<63-1)/a {
		return 0, fmt.Errorf("%w: workspace estimate overflow", errs.ErrShapeOverflow)
	}
	return a * b, nil
}

func checkedAddInt64(a, b int64) (int64, error) {
	if a < 0 || b < 0 {
		return 0, fmt.Errorf("%w: negative workspace dimension", errs.ErrInvalidArgument)
	}
	if a > (1<<63-1)-b {
		return 0, fmt.Errorf("%w: workspace estimate overflow", errs.ErrShapeOverflow)
	}
	return a + b, nil
}
