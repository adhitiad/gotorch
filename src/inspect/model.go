package inspect

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/interop"
)

// ConfigInfo adalah ringkasan config.json yang sudah divalidasi.
type ConfigInfo struct {
	ModelType     string   `json:"model_type"`
	Architectures []string `json:"architectures"`
	GoTorchArch   string   `json:"gotorch_arch"`
	Status        string   `json:"status"`
	TorchDType    string   `json:"torch_dtype"`
	DType         string   `json:"dtype"`
	VocabSize     int64    `json:"vocab_size"`
	HiddenSize    int64    `json:"hidden_size"`
	Layers        int64    `json:"layers"`
}

// GenerationInfo adalah ringkasan generation_config.json.
type GenerationInfo struct {
	MaxLength    int64   `json:"max_length"`
	MaxNewTokens int64   `json:"max_new_tokens"`
	DoSample     bool    `json:"do_sample"`
	EOS          []int64 `json:"eos"`
}

// ManifestInfo adalah ringkasan manifest kompatibilitas beserta hasil
// verifikasi fixture-nya.
type ManifestInfo struct {
	Version       uint32          `json:"version"`
	MatrixVersion uint32          `json:"matrix_version"`
	Architecture  string          `json:"architecture"`
	Status        string          `json:"status"`
	Parity        map[string]bool `json:"parity"`
	Operations    []string        `json:"operations"`
	Fixtures      []string        `json:"fixtures"`
	Verified      bool            `json:"verified"`
}

// WeightsInfo adalah ringkasan tata letak bobot tanpa memuat tensor.
type WeightsInfo struct {
	Layout       string   `json:"layout"`
	IndexVersion uint32   `json:"index_version"`
	TotalSize    int64    `json:"total_size"`
	WeightCount  int      `json:"weight_count"`
	ShardCount   int      `json:"shard_count"`
	Shards       []string `json:"shards"`
	SingleBytes  int64    `json:"single_bytes"`
}

// ModelInfo adalah hasil inspeksi satu direktori model.
type ModelInfo struct {
	Directory  string          `json:"directory"`
	Config     *ConfigInfo     `json:"config,omitempty"`
	Generation *GenerationInfo `json:"generation,omitempty"`
	Manifest   *ManifestInfo   `json:"manifest,omitempty"`
	Weights    *WeightsInfo    `json:"weights,omitempty"`
	Problems   []Problem       `json:"problems"`
}

// Model membaca metadata model dari dir. Berkas yang tidak ada dicatat sebagai
// problem, bukan error; berkas yang ada tetapi rusak menghasilkan error.
func Model(dir string, limits Limits) (ModelInfo, error) {
	info := ModelInfo{Directory: dir, Problems: []Problem{}}
	if err := validateDirectory(dir); err != nil {
		return info, err
	}
	if err := limits.Validate(); err != nil {
		return info, err
	}
	stat, err := os.Stat(dir)
	if err != nil {
		return info, fmt.Errorf("inspect model directory: %w", err)
	}
	if !stat.IsDir() {
		return info, fmt.Errorf("%w: model path %q is not a directory", errs.ErrInvalidArgument, dir)
	}

	if err := inspectConfig(dir, limits, &info); err != nil {
		return info, err
	}
	if err := inspectGeneration(dir, limits, &info); err != nil {
		return info, err
	}
	if err := inspectManifest(dir, limits, &info); err != nil {
		return info, err
	}
	if err := inspectWeights(dir, limits, &info); err != nil {
		return info, err
	}
	sortProblems(info.Problems)
	return info, nil
}

func inspectConfig(dir string, limits Limits, info *ModelInfo) error {
	path := filepath.Join(dir, interop.HuggingFaceConfigFileName)
	exists, err := fileExists(path)
	if err != nil {
		return err
	}
	if !exists {
		info.Problems = append(info.Problems, newProblem(ProblemMissingConfig, "config.json was not found"))
		return nil
	}
	cfg, err := interop.ReadHuggingFaceConfigFile(path, limits.HuggingFace)
	if err != nil {
		return fmt.Errorf("inspect %s: %w", interop.HuggingFaceConfigFileName, err)
	}
	info.Config = &ConfigInfo{
		ModelType:     cfg.ModelType,
		Architectures: append([]string(nil), cfg.Architectures...),
		GoTorchArch:   cfg.Architecture.GoTorchArch,
		Status:        cfg.Architecture.Status.String(),
		TorchDType:    cfg.TorchDType,
		DType:         fmt.Sprint(cfg.GoTorchDType),
		VocabSize:     cfg.VocabSize,
		HiddenSize:    cfg.HiddenSize,
		Layers:        cfg.NumHiddenLayers,
	}
	switch cfg.Architecture.Status {
	case interop.StatusPlanned:
		info.Problems = append(info.Problems, newProblem(ProblemPlannedArchitecture,
			"architecture mapping "+cfg.Architecture.GoTorchArch+" is planned"))
	case interop.StatusUnsupported:
		info.Problems = append(info.Problems, newProblem(ProblemUnsupportedArchitecture,
			"architecture mapping "+cfg.Architecture.GoTorchArch+" is unsupported"))
	}
	return nil
}

func inspectGeneration(dir string, limits Limits, info *ModelInfo) error {
	path := filepath.Join(dir, interop.HuggingFaceGenerationFileName)
	exists, err := fileExists(path)
	if err != nil || !exists {
		return err
	}
	generation, err := interop.ReadHuggingFaceGenerationFile(path, limits.HuggingFace)
	if err != nil {
		return fmt.Errorf("inspect %s: %w", interop.HuggingFaceGenerationFileName, err)
	}
	info.Generation = &GenerationInfo{
		MaxLength:    generation.MaxLength,
		MaxNewTokens: generation.MaxNewTokens,
		DoSample:     generation.DoSample,
		EOS:          append([]int64(nil), generation.EOS...),
	}
	return nil
}

func inspectManifest(dir string, limits Limits, info *ModelInfo) error {
	path := filepath.Join(dir, interop.ManifestFileName)
	exists, err := fileExists(path)
	if err != nil {
		return err
	}
	if !exists {
		info.Problems = append(info.Problems, newProblem(ProblemMissingManifest,
			"compatibility.manifest.json was not found"))
		return nil
	}
	manifest, err := interop.ReadModelCompatibilityManifestFile(path, limits.Manifest)
	if err != nil {
		return fmt.Errorf("inspect %s: %w", interop.ManifestFileName, err)
	}
	parity := make(map[string]bool, 5)
	for _, dimension := range []interop.ManifestDimension{
		interop.ManifestConfig, interop.ManifestTokenizer, interop.ManifestWeights,
		interop.ManifestDType, interop.ManifestInference,
	} {
		parity[string(dimension)] = manifest.Parity.Has(dimension)
	}
	info.Manifest = &ManifestInfo{
		Version:       manifest.Version,
		MatrixVersion: manifest.MatrixVersion,
		Architecture:  manifest.Architecture,
		Status:        manifest.Status.String(),
		Parity:        parity,
		Operations:    manifest.OperationNames(),
		Fixtures:      manifest.FixturePaths(),
	}
	if err := interop.VerifyManifestFixtures(manifest, dir, limits.Manifest); err != nil {
		info.Problems = append(info.Problems, newProblem(ProblemManifestFixture, err.Error()))
		return nil
	}
	info.Manifest.Verified = true
	return nil
}

func inspectWeights(dir string, limits Limits, info *ModelInfo) error {
	indexPath := filepath.Join(dir, interop.SafetensorsIndexFileName)
	exists, err := fileExists(indexPath)
	if err != nil {
		return err
	}
	if exists {
		index, err := interop.ReadSafetensorsIndexFile(indexPath, limits.Index)
		if err != nil {
			return fmt.Errorf("inspect %s: %w", interop.SafetensorsIndexFileName, err)
		}
		info.Weights = &WeightsInfo{
			Layout:       string(interop.ManifestLayoutSharded),
			IndexVersion: interop.SafetensorsIndexVersion,
			TotalSize:    index.TotalSize,
			WeightCount:  len(index.WeightNames()),
			ShardCount:   len(index.ShardFiles()),
			Shards:       index.ShardFiles(),
		}
		return nil
	}
	singlePath := filepath.Join(dir, SingleSafetensorsFileName)
	exists, err = fileExists(singlePath)
	if err != nil {
		return err
	}
	if !exists {
		info.Problems = append(info.Problems, newProblem(ProblemMissingWeights,
			"no safetensors index or single weight file was found"))
		return nil
	}
	stat, err := os.Stat(singlePath)
	if err != nil {
		return fmt.Errorf("inspect single weight file: %w", err)
	}
	info.Weights = &WeightsInfo{
		Layout:      string(interop.ManifestLayoutSingle),
		WeightCount: 0,
		Shards:      []string{},
		SingleBytes: stat.Size(),
	}
	return nil
}

func fileExists(path string) (bool, error) {
	_, err := os.Stat(path)
	if err == nil {
		return true, nil
	}
	if errors.Is(err, os.ErrNotExist) {
		return false, nil
	}
	return false, err
}
