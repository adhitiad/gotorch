// Package main — runtime_inference_load.go memuat model GGUF ter-provision
// operator saat startup server untuk alat run_bounded_inference (TASK_46
// T46.3). Pemuatan hanya terjadi dari konfigurasi dan registry milik
// operator; tidak ada panggilan alat MCP yang dapat memicu pemuatan artefak
// baru. Model yang gagal dimuat dilewati (degraded) dan tidak pernah
// diiklankan sebagai dapat dieksekusi. Wiring pemuatan meniru jalur kanonis
// CLI cmd/gguf (ParseGGUFFile -> NewGGUFModelLoader.Load -> generator),
// dengan bobot strict dan tokenizer wajib dari metadata model itu sendiri.
package main

import (
	"context"
	"fmt"
	"path/filepath"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/inference"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/registry"
)

// inferenceToolPolicy mengembalikan kebijakan alat run_bounded_inference.
func inferenceToolPolicy(policy *RuntimePolicy) (ToolPolicy, bool) {
	if policy == nil {
		return ToolPolicy{}, false
	}
	for _, tool := range policy.Config().ToolPolicies {
		if tool.Name == "run_bounded_inference" {
			return tool, true
		}
	}
	return ToolPolicy{}, false
}

// attachBoundedInferenceModels memuat model GGUF untuk alias allowlist yang
// memiliki entri registry ter-provision, mendaftarkannya pada manajer baru,
// dan mengikat ReadyFn sumber inspeksi ke manajer. Mengembalikan daftar
// alias degraded (tanpa jalur) untuk logging operator.
func attachBoundedInferenceModels(policy *RuntimePolicy, source RuntimeInspectionSource, reg *registry.Registry, registryDir string) (*BoundedInferenceModels, []string, error) {
	if policy == nil || reg == nil || !policy.Enabled() {
		return nil, nil, nil
	}
	tool, ok := inferenceToolPolicy(policy)
	if !ok || !tool.Enabled {
		return nil, nil, nil
	}
	models := NewBoundedInferenceModels()
	var degraded []string
	ctx := context.Background()
	for _, alias := range policy.Aliases() {
		entryAlias, ok := policy.ModelAliasFor(alias)
		if !ok {
			continue
		}
		entry, resolved := reg.Resolve(entryAlias.ModelName + "@" + entryAlias.Revision)
		if !resolved || entry.Name != entryAlias.ModelName || entry.Revision != entryAlias.Revision {
			degraded = append(degraded, alias+": registry entry missing")
			continue
		}
		if !strings.EqualFold(entry.ArtifactFormat, "gguf") {
			degraded = append(degraded, alias+": unsupported artifact format for bounded inference")
			continue
		}
		artifactPath, contained := containedGGUFArtifactPath(registryDir, entry)
		if !contained {
			degraded = append(degraded, alias+": artifact path invalid")
			continue
		}
		runtime, err := loadGGUFBoundedRuntime(ctx, entry, artifactPath, tool, policy.Config().Concurrency, inference.LoadOptions{})
		if err != nil {
			degraded = append(degraded, alias+": model load failed")
			continue
		}
		models.Add(alias, runtime)
	}
	if models.Len() == 0 {
		return nil, degraded, nil
	}
	if registrySource, ok := source.(*RegistryRuntimeSource); ok {
		registrySource.ReadyFn = models.Ready
	}
	return models, degraded, nil
}

// containedGGUFArtifactPath memilih artefak .gguf pertama entri dan
// memastikan jalur akhirnya berada di dalam direktori registry, termasuk
// setelah evaluasi symlink.
func containedGGUFArtifactPath(registryDir string, entry registry.Entry) (string, bool) {
	var artifactRel string
	for _, artifact := range entry.Artifacts {
		if strings.HasSuffix(strings.ToLower(artifact.Path), ".gguf") {
			artifactRel = artifact.Path
			break
		}
	}
	if artifactRel == "" || filepath.IsAbs(entry.Directory) || filepath.IsAbs(artifactRel) {
		return "", false
	}
	registryAbs, err := filepath.Abs(registryDir)
	if err != nil {
		return "", false
	}
	joined := filepath.Clean(filepath.Join(registryAbs, entry.Directory, artifactRel))
	rel, err := filepath.Rel(registryAbs, joined)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return "", false
	}
	evaluatedDir, err := filepath.EvalSymlinks(registryAbs)
	if err != nil {
		return "", false
	}
	evaluatedPath, err := filepath.EvalSymlinks(joined)
	if err != nil {
		return "", false
	}
	rel, err = filepath.Rel(evaluatedDir, evaluatedPath)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return "", false
	}
	return evaluatedPath, true
}

// loadGGUFBoundedRuntime memuat satu model GGUF dan membungkusnya dalam
// ModelRuntime dengan batas policy. Opsi loader pemanggil dihormati kecuali
// StrictWeights yang selalu dipaksakan true (fail closed). Kepemilikan
// berkas sumber berpindah ke backend; pada kegagalan semua sumber daya yang
// sudah dibuka ditutup.
func loadGGUFBoundedRuntime(ctx context.Context, entry registry.Entry, artifactPath string, tool ToolPolicy, concurrency ConcurrencyConfig, loadOptions inference.LoadOptions) (*inference.ModelRuntime, error) {
	file, err := interop.ParseGGUFFile(artifactPath, interop.DefaultGGUFLimits())
	if err != nil {
		return nil, err
	}
	tensorInfos := make([]inference.TensorInfo, 0, len(file.TensorNames()))
	for _, name := range file.TensorNames() {
		info, ok := file.Tensor(name)
		if !ok {
			_ = file.Close()
			return nil, fmt.Errorf("%w: tensor %q not found in GGUF artifact", errs.ErrMissingWeights, name)
		}
		dimensions := make([]int64, len(info.Dimensions))
		for i, dimension := range info.Dimensions {
			dimensions[i] = int64(dimension)
		}
		tensorInfos = append(tensorInfos, inference.TensorInfo{
			Name:       info.Name,
			DType:      "F32",
			Dimensions: dimensions,
			ByteSize:   info.ByteSize,
			QuantType:  "none",
		})
	}
	artifact := &inference.ModelArtifact{Format: inference.ModelFormatGGUF, Path: artifactPath, TensorInfos: tensorInfos}
	loadOptions.StrictWeights = true
	loader, err := inference.NewGGUFModelLoader(artifact, file, loadOptions)
	if err != nil {
		_ = file.Close()
		return nil, err
	}
	model, err := loader.Load(ctx)
	if err != nil {
		_ = file.Close()
		return nil, err
	}
	closeLoaded := func() {
		_ = model.Close(ctx)
		_ = file.Close()
	}
	tokenizer := model.Tokenizer()
	if tokenizer == nil {
		closeLoaded()
		return nil, fmt.Errorf("%w: GGUF model has no bound tokenizer", errs.ErrUnsupportedTokenizer)
	}
	descriptor := model.Descriptor()
	if descriptor == nil {
		closeLoaded()
		return nil, fmt.Errorf("%w: GGUF model has no descriptor", errs.ErrInvalidArgument)
	}
	maxContextTokens := tool.MaxContextTokens
	if maxContextTokens <= 0 {
		maxContextTokens = DefaultMaxContextTokens
	}
	if descriptor.ContextLimit > 0 && descriptor.ContextLimit < int64(maxContextTokens) {
		maxContextTokens = int(descriptor.ContextLimit)
	}
	if descriptor.MaxPositionEmbeddings > 0 && descriptor.MaxPositionEmbeddings < int64(maxContextTokens) {
		maxContextTokens = int(descriptor.MaxPositionEmbeddings)
	}
	maxOutputTokens := tool.MaxOutputTokens
	if maxOutputTokens <= 0 {
		maxOutputTokens = DefaultMaxOutputTokens
	}
	maxInputBytes := tool.MaxInputBytes
	if maxInputBytes <= 0 {
		maxInputBytes = DefaultMaxInputBytes
	}
	workspaceBytes, err := estimateWorkspaceBytes(descriptor, maxContextTokens, int(maxInputBytes))
	if err != nil {
		closeLoaded()
		return nil, err
	}
	maxInFlight := concurrency.MaxInFlight
	if maxInFlight <= 0 {
		maxInFlight = DefaultMaxConcurrentCalls
	}
	maxQueue := concurrency.MaxQueueDepth
	if maxQueue < 0 {
		maxQueue = 0
	}
	memoryLimitBytes, err := checkedMulInt64(workspaceBytes, int64(maxInFlight+maxQueue))
	if err != nil {
		closeLoaded()
		return nil, err
	}
	textLimits := inference.TextLimits{
		MaxBatchSize:    1,
		MaxPromptTokens: maxContextTokens,
		MaxNewTokens:    maxOutputTokens,
		MaxTotalTokens:  maxContextTokens,
	}
	backend := &ggufTextBackend{model: model, tokenizer: tokenizer, limits: textLimits, file: file}
	runtime, err := inference.NewModelRuntime(
		inference.ModelIdentity{ModelID: entry.Name, Version: entry.Version, Revision: entry.Revision},
		inference.CapabilitySnapshot{
			Backend:           "gguf",
			DType:             descriptor.DType,
			SupportsBatch:     false,
			SupportsStreaming: false,
			MaxBatchSize:      1,
			MaxSequenceLength: maxContextTokens,
		},
		inference.ModelLimits{
			MaxInFlight:          maxInFlight,
			MaxQueue:             maxQueue,
			MemoryLimitBytes:     memoryLimitBytes,
			WorkspaceBytesPerRun: workspaceBytes,
		},
		backend,
	)
	if err != nil {
		closeLoaded()
		return nil, err
	}
	if err := runtime.Load(ctx); err != nil {
		// Load yang gagal sudah menutup backend tepat sekali di
		// ModelRuntime; jangan tutup model/berkas kedua kali.
		return nil, err
	}
	return runtime, nil
}
