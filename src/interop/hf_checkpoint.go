package interop

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"

	"github.com/adhitiad/gotorch/src/errs"
)

// CheckpointLayout menyatakan tata letak berkas bobot checkpoint HF
// yang diterima resolver T32.1. Layout ditentukan oleh berkas indeks
// yang benar-benar ada, bukan oleh tebakan nama.
type CheckpointLayout string

const (
	// CheckpointLayoutSingleFile adalah satu berkas model.safetensors
	// tanpa safetensors.index.json (tata letak target SmolLM2).
	CheckpointLayoutSingleFile CheckpointLayout = "single-file"
	// CheckpointLayoutSharded adalah banyak berkas shard yang dirujuk
	// oleh safetensors.index.json.
	CheckpointLayoutSharded CheckpointLayout = "sharded"
)

// String mengembalikan nama kanonik layout checkpoint.
func (l CheckpointLayout) String() string { return string(l) }

// Validate memeriksa apakah layout termasuk daftar tertutup.
func (l CheckpointLayout) Validate() error {
	switch l {
	case CheckpointLayoutSingleFile, CheckpointLayoutSharded:
		return nil
	default:
		return fmt.Errorf("%w: unknown checkpoint layout %q", errs.ErrInvalidArgument, string(l))
	}
}

// CheckpointShardInfo merangkum satu shard yang telah diresolusi:
// nama berkas polos, ukuran berkas, dan jumlah tensor yang dinyatakan
// indeks/header untuk shard itu.
type CheckpointShardInfo struct {
	Name        string `json:"name"`
	SizeBytes   int64  `json:"size_bytes"`
	TensorCount int    `json:"tensor_count"`
}

// CheckpointIndexResolution adalah hasil resolusi layout checkpoint:
// indeks SafeTensors yang dapat langsung dipakai loader yang ada,
// daftar shard terurut deterministik, dan metadata tensor kanonik
// turunan header. Resolver hanya membaca header shard; payload tensor
// tidak dimuat di sini.
type CheckpointIndexResolution struct {
	Layout         CheckpointLayout      `json:"layout"`
	Directory      string                `json:"directory"`
	IndexFile      string                `json:"index_file,omitempty"`
	Shards         []CheckpointShardInfo `json:"shards"`
	TotalSizeBytes int64                 `json:"total_size_bytes"`
	Index          *SafetensorsIndex     `json:"-"`

	tensors []CanonicalTensor
	files   []ArtifactFile
}

func checkpointStatRegularFile(path string) (int64, bool, error) {
	info, err := os.Stat(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return 0, false, nil
		}
		return 0, false, fmt.Errorf("%w: stat checkpoint file failed", errs.ErrInvalidState)
	}
	if info.IsDir() {
		return 0, true, fmt.Errorf("%w: checkpoint path is a directory", errs.ErrInvalidArgument)
	}
	return info.Size(), true, nil
}

func sameArtifactStringSlices(a []string, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func sortedSafetensorsEntryNames(entries []safetensorsOffset) []string {
	names := make([]string, len(entries))
	for i, entry := range entries {
		names[i] = entry.name
	}
	sort.Strings(names)
	return names
}

// ResolveCheckpointIndex menerapkan semantik manifest/index T32.1:
//
//   - Bila safetensors.index.json ada, ia adalah satu-satunya sumber
//     kebenaran: setiap shard yang dirujuk harus ada, menjadi berkas
//     biasa, dan himpunan nama tensor pada header shard harus sama
//     persis dengan himpunan yang dinyatakan indeks untuk shard itu.
//     Nama duplikat antar-shard, tensor yang hilang dari header, dan
//     tensor ekstra dalam header semuanya gagal eksplisit.
//   - Bila hanya model.safetensors yang ada, indeks dibangun dari
//     header berkas itu saja (nama duplikat di dalam satu header sudah
//     ditolak decoder header), dengan total_size metadata dari jumlah
//     byte payload tensor.
//   - Kedua bentuk sekaligus adalah layout yang ambigu dan gagal;
//     tidak adanya keduanya gagal sebagai bobot yang hilang.
//
// Urutan hasil deterministik: shard terurut nama berkas dan nama bobot
// terurut nama tensor. Fungsi ini tidak memuat payload tensor.
func ResolveCheckpointIndex(dir string, indexLimits SafetensorsIndexLimits, fileLimits SafetensorsLimits) (*CheckpointIndexResolution, error) {
	if err := indexLimits.Validate(); err != nil {
		return nil, err
	}
	if err := fileLimits.Validate(); err != nil {
		return nil, err
	}
	if dir == "" {
		return nil, fmt.Errorf("%w: checkpoint directory is required", errs.ErrInvalidArgument)
	}
	info, err := os.Stat(dir)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, fmt.Errorf("%w: checkpoint directory does not exist", errs.ErrInvalidArgument)
		}
		return nil, fmt.Errorf("%w: stat checkpoint directory failed", errs.ErrInvalidState)
	}
	if !info.IsDir() {
		return nil, fmt.Errorf("%w: checkpoint path is not a directory", errs.ErrInvalidArgument)
	}
	indexPath := filepath.Join(dir, SafetensorsIndexFileName)
	singlePath := filepath.Join(dir, ModelBundleWeightsFile)
	_, indexExists, err := checkpointStatRegularFile(indexPath)
	if err != nil {
		return nil, err
	}
	_, singleExists, err := checkpointStatRegularFile(singlePath)
	if err != nil {
		return nil, err
	}
	if indexExists && singleExists {
		return nil, fmt.Errorf("%w: checkpoint directory contains both %s and %s; remove one layout before loading", errs.ErrInvalidArgument, SafetensorsIndexFileName, ModelBundleWeightsFile)
	}
	if indexExists {
		return resolveShardedCheckpointIndex(dir, indexLimits, fileLimits)
	}
	if singleExists {
		return resolveSingleFileCheckpointIndex(dir, singlePath, fileLimits)
	}
	return nil, fmt.Errorf("%w: checkpoint directory contains neither %s nor %s", errs.ErrMissingWeights, SafetensorsIndexFileName, ModelBundleWeightsFile)
}

func resolveShardedCheckpointIndex(dir string, indexLimits SafetensorsIndexLimits, fileLimits SafetensorsLimits) (*CheckpointIndexResolution, error) {
	// Berkas indeks dan shard wajib berada di dalam direktori
	// checkpoint setelah resolusi symlink; nama polos saja tidak
	// mencegah symlink keluar direktori.
	indexPath, err := resolveContainedFile(dir, SafetensorsIndexFileName)
	if err != nil {
		return nil, err
	}
	index, err := ReadSafetensorsIndexFile(indexPath, indexLimits)
	if err != nil {
		return nil, err
	}
	names := index.WeightNames()
	if len(names) == 0 {
		return nil, fmt.Errorf("%w: checkpoint index %s declares no tensors", errs.ErrMissingWeights, SafetensorsIndexFileName)
	}
	shards := make([]CheckpointShardInfo, 0)
	files := make([]ArtifactFile, 0)
	var tensors []CanonicalTensor
	var total int64
	for _, shard := range index.ShardFiles() {
		shardPath, err := resolveContainedFile(dir, shard)
		if err != nil {
			return nil, err
		}
		headerFile, err := readSafetensorsHeaderFile(shardPath, fileLimits)
		if err != nil {
			return nil, err
		}
		expected := make([]string, 0)
		for _, name := range names {
			if owner, ok := index.ShardFor(name); ok && owner == shard {
				expected = append(expected, name)
			}
		}
		if !sameArtifactStringSlices(sortedSafetensorsEntryNames(headerFile.entries), expected) {
			return nil, fmt.Errorf("%w: shard %q tensor names do not exactly match checkpoint index", errs.ErrInvalidSerialization, shard)
		}
		next, err := checkedArtifactAdd(total, headerFile.fileSize)
		if err != nil {
			return nil, err
		}
		total = next
		shards = append(shards, CheckpointShardInfo{Name: shard, SizeBytes: headerFile.fileSize, TensorCount: len(expected)})
		files = append(files, ArtifactFile{Name: shard, Role: ArtifactFileRoleWeights, SizeBytes: headerFile.fileSize})
		tensors = append(tensors, safetensorsEntriesToCanonicalTensors(headerFile.entries, shard, headerFile.headerLen)...)
	}
	sort.Slice(tensors, func(i, j int) bool { return tensors[i].Name < tensors[j].Name })
	return &CheckpointIndexResolution{
		Layout:         CheckpointLayoutSharded,
		Directory:      dir,
		IndexFile:      SafetensorsIndexFileName,
		Shards:         shards,
		TotalSizeBytes: total,
		Index:          index,
		tensors:        tensors,
		files:          files,
	}, nil
}

func resolveSingleFileCheckpointIndex(dir string, singlePath string, fileLimits SafetensorsLimits) (*CheckpointIndexResolution, error) {
	resolvedSinglePath, err := resolveContainedFile(dir, filepath.Base(singlePath))
	if err != nil {
		return nil, err
	}
	headerFile, err := readSafetensorsHeaderFile(resolvedSinglePath, fileLimits)
	if err != nil {
		return nil, err
	}
	if len(headerFile.entries) == 0 {
		return nil, fmt.Errorf("%w: checkpoint file %s declares no tensors", errs.ErrMissingWeights, ModelBundleWeightsFile)
	}
	weightMap := make(map[string]string, len(headerFile.entries))
	var totalTensorBytes int64
	for _, entry := range headerFile.entries {
		weightMap[entry.name] = ModelBundleWeightsFile
		next, err := checkedArtifactAdd(totalTensorBytes, entry.end-entry.begin)
		if err != nil {
			return nil, err
		}
		totalTensorBytes = next
	}
	index := &SafetensorsIndex{
		TotalSize:    totalTensorBytes,
		HasTotalSize: true,
		weightMap:    weightMap,
		shards:       []string{ModelBundleWeightsFile},
	}
	fileEntry := ArtifactFile{Name: ModelBundleWeightsFile, Role: ArtifactFileRoleWeights, SizeBytes: headerFile.fileSize}
	return &CheckpointIndexResolution{
		Layout:         CheckpointLayoutSingleFile,
		Directory:      dir,
		Shards:         []CheckpointShardInfo{{Name: ModelBundleWeightsFile, SizeBytes: headerFile.fileSize, TensorCount: len(headerFile.entries)}},
		TotalSizeBytes: headerFile.fileSize,
		Index:          index,
		tensors:        safetensorsEntriesToCanonicalTensors(headerFile.entries, ModelBundleWeightsFile, headerFile.headerLen),
		files:          []ArtifactFile{fileEntry},
	}, nil
}

// WeightNames mengembalikan nama bobot terurut deterministik dari
// indeks yang telah diresolusi.
func (r *CheckpointIndexResolution) WeightNames() []string {
	if r == nil || r.Index == nil {
		return nil
	}
	return r.Index.WeightNames()
}
