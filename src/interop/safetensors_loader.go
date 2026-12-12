package interop

import (
	"context"
	"errors"
	"fmt"
	"os"
	"sort"
	"strings"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
)

// SafetensorsLoadLimits membatasi memori saat memuat bobot dari shard.
type SafetensorsLoadLimits struct {
	MaxShardFileBytes int64 `json:"max_shard_file_bytes"`
	MaxHeaderBytes    int64 `json:"max_header_bytes"`
	MaxTotalBytes     int64 `json:"max_total_bytes"`
	MaxTensors        int   `json:"max_tensors"`
	MaxElements       int64 `json:"max_elements"`
	MaxShapeRank      int   `json:"max_shape_rank"`
	MaxStringBytes    int   `json:"max_string_bytes"`
}

// DefaultSafetensorsLoadLimits mengembalikan batas konservatif untuk pemuatan lokal.
func DefaultSafetensorsLoadLimits() SafetensorsLoadLimits {
	return SafetensorsLoadLimits{
		MaxShardFileBytes: 1 << 30,
		MaxHeaderBytes:    1 << 20,
		MaxTotalBytes:     4 << 30,
		MaxTensors:        4096,
		MaxElements:       1 << 26,
		MaxShapeRank:      8,
		MaxStringBytes:    4096,
	}
}

// Validate memeriksa bahwa semua batas pemuatan positif dan konsisten.
func (l SafetensorsLoadLimits) Validate() error {
	if l.MaxShardFileBytes <= 0 || l.MaxHeaderBytes <= 0 || l.MaxTotalBytes <= 0 || l.MaxElements <= 0 {
		return fmt.Errorf("%w: safetensors load size limits are invalid", errs.ErrInvalidArgument)
	}
	if l.MaxTensors <= 0 || l.MaxShapeRank <= 0 || l.MaxStringBytes <= 0 {
		return fmt.Errorf("%w: safetensors load count limits must be positive", errs.ErrInvalidArgument)
	}
	if l.MaxHeaderBytes > l.MaxShardFileBytes {
		return fmt.Errorf("%w: header limit must not exceed shard file limit", errs.ErrInvalidArgument)
	}
	return nil
}

func (l SafetensorsLoadLimits) safetensorsLimits() SafetensorsLimits {
	defaults := DefaultSafetensorsLimits()
	metadataBytes := defaults.MaxMetadataBytes
	if metadataBytes > l.MaxHeaderBytes {
		metadataBytes = l.MaxHeaderBytes
	}
	return SafetensorsLimits{
		MaxFileBytes:     l.MaxShardFileBytes,
		MaxHeaderBytes:   l.MaxHeaderBytes,
		MaxTensors:       l.MaxTensors,
		MaxShapeRank:     l.MaxShapeRank,
		MaxDimension:     defaults.MaxDimension,
		MaxElements:      l.MaxElements,
		MaxStringBytes:   l.MaxStringBytes,
		MaxMetadataBytes: metadataBytes,
	}
}

// SafetensorsWeightMapper menerjemahkan nama bobot sumber ke nama state GoTorch.
// Implementasi harus murni dan deterministik karena dipanggil sekali per nama.
type SafetensorsWeightMapper interface {
	Map(source string) (target string, ok bool)
}

// SafetensorsWeightMapFunc menyesuaikan fungsi menjadi SafetensorsWeightMapper.
type SafetensorsWeightMapFunc func(source string) (target string, ok bool)

// Map memetakan satu nama bobot.
func (f SafetensorsWeightMapFunc) Map(source string) (string, bool) { return f(source) }

// SafetensorsLoadPhase mengidentifikasi tahap LoadSafetensorsWeights
// untuk hook observasi OnPhaseStart.
type SafetensorsLoadPhase string

const (
	SafetensorsPhaseSelecting SafetensorsLoadPhase = "selecting"
	SafetensorsPhaseMapping   SafetensorsLoadPhase = "mapping"
	SafetensorsPhaseReading   SafetensorsLoadPhase = "reading"
)

// String mengembalikan nama kanonik tahap muat.
func (p SafetensorsLoadPhase) String() string { return string(p) }

// SafetensorsLoadOptions menentukan kunci yang dimuat dan cara memetakannya.
type SafetensorsLoadOptions struct {
	// Expected adalah nama bobot sumber yang diinginkan. Nilai nil memuat
	// seluruh nama dalam indeks dan tidak menghasilkan diagnostik unexpected.
	Expected []string
	// Mapper memetakan nama sumber ke nama state. Nilai nil memakai identitas.
	Mapper SafetensorsWeightMapper
	// Strict mengubah diagnostik menjadi WeightKeyError.
	Strict bool
	// ExpectedDType memverifikasi dtype setiap tensor bila tidak Invalid.
	ExpectedDType dtype.DType
	// OnPhaseStart dipanggil pada awal setiap tahap muat (selecting,
	// mapping, reading) bila tidak nil. Hook harus cepat, tidak boleh
	// memblokir, dan tidak boleh mengubah perilaku muat.
	OnPhaseStart func(phase SafetensorsLoadPhase)
}

func callSafetensorsPhaseHook(options SafetensorsLoadOptions, phase SafetensorsLoadPhase) {
	if options.OnPhaseStart != nil {
		options.OnPhaseStart(phase)
	}
}

// WeightKeyDiagnostics merangkum ketidaksesuaian kunci tanpa membuang data.
type WeightKeyDiagnostics struct {
	Missing          []string
	Unexpected       []string
	Unmapped         []string
	Duplicates       []string
	DuplicateTargets []string
}

// Empty melaporkan apakah tidak ada diagnostik.
func (d *WeightKeyDiagnostics) Empty() bool {
	return d == nil || (len(d.Missing) == 0 && len(d.Unexpected) == 0 && len(d.Unmapped) == 0 &&
		len(d.Duplicates) == 0 && len(d.DuplicateTargets) == 0)
}

func (d *WeightKeyDiagnostics) sortAll() {
	if d == nil {
		return
	}
	d.Missing = sortedUniqueStrings(d.Missing)
	d.Unexpected = sortedUniqueStrings(d.Unexpected)
	d.Unmapped = sortedUniqueStrings(d.Unmapped)
	d.Duplicates = sortedUniqueStrings(d.Duplicates)
	d.DuplicateTargets = sortedUniqueStrings(d.DuplicateTargets)
}

func sortedUniqueStrings(values []string) []string {
	if len(values) == 0 {
		return nil
	}
	sort.Strings(values)
	result := values[:0]
	for _, value := range values {
		if len(result) == 0 || result[len(result)-1] != value {
			result = append(result, value)
		}
	}
	return result
}

// WeightKeyError adalah kegagalan validasi kunci saat mode Strict aktif.
type WeightKeyError struct {
	Diagnostics WeightKeyDiagnostics
}

// Error mengembalikan ringkasan jumlah diagnostik.
func (e *WeightKeyError) Error() string {
	if e == nil {
		return "gotorch: weight key error"
	}
	d := e.Diagnostics
	return fmt.Sprintf("gotorch: weight keys: missing=%d unexpected=%d unmapped=%d duplicates=%d duplicate_targets=%d",
		len(d.Missing), len(d.Unexpected), len(d.Unmapped), len(d.Duplicates), len(d.DuplicateTargets))
}

// Unwrap memungkinkan errors.Is terhadap kesalahan argumen umum.
func (e *WeightKeyError) Unwrap() error { return errs.ErrInvalidArgument }

type safetensorsWeightLoad struct {
	source string
	target string
}

// validateShardFileName menolak nama shard yang bukan nama berkas polos:
// nama kosong, ".", "..", atau mengandung separator path mana pun ('/' atau
// '\\', di semua platform) ditolak agar shard tidak dapat keluar dari
// direktori muatan (manifest/indeks adalah data tak tepercaya). Symlink
// di dalam direktori yang menunjuk keluar ditolak terpisah oleh
// resolveContainedFile pada titik resolusi path.
func validateShardFileName(name string) error {
	if name == "" || name == "." || name == ".." || strings.ContainsAny(name, `/\`) {
		return fmt.Errorf("%w: shard name %q must be a plain file name", errs.ErrInvalidArgument, name)
	}
	return nil
}

// LoadSafetensorsWeights mewujudkan tensor bernama dari shard yang direferensikan
// indeks. Fungsi ini tidak membangun model, tokenizer atau jalur inferensi.
func LoadSafetensorsWeights(ctx context.Context, dir string, index *SafetensorsIndex, options SafetensorsLoadOptions, limits SafetensorsLoadLimits) (*nn.StateDict, *WeightKeyDiagnostics, error) {
	if ctx == nil {
		return nil, nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if index == nil {
		return nil, nil, fmt.Errorf("%w: nil safetensors index", errs.ErrInvalidArgument)
	}
	if err := limits.Validate(); err != nil {
		return nil, nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}

	diagnostics := &WeightKeyDiagnostics{}
	callSafetensorsPhaseHook(options, SafetensorsPhaseSelecting)
	selected, err := selectSafetensorsWeights(index.WeightNames(), options.Expected, limits.MaxStringBytes, diagnostics)
	if err != nil {
		return nil, diagnostics, err
	}
	callSafetensorsPhaseHook(options, SafetensorsPhaseMapping)
	mapped, err := mapSafetensorsWeights(selected, options.Mapper, limits.MaxStringBytes, diagnostics)
	if err != nil {
		return nil, diagnostics, err
	}
	byShard := make(map[string][]safetensorsWeightLoad)
	for _, item := range mapped {
		shard, ok := index.ShardFor(item.source)
		if !ok {
			return nil, diagnostics, fmt.Errorf("%w: weight %q is not in index", errs.ErrInvalidSerialization, item.source)
		}
		byShard[shard] = append(byShard[shard], item)
	}
	shards := make([]string, 0, len(byShard))
	for shard := range byShard {
		shards = append(shards, shard)
	}
	sort.Strings(shards)

	if index.HasTotalSize && index.TotalSize > limits.MaxTotalBytes {
		return nil, diagnostics, resourceCountLimit64("safetensors_load_total_bytes", index.TotalSize, limits.MaxTotalBytes)
	}

	state := nn.NewStateDict()
	committed := false
	defer func() {
		if !committed {
			if closeErr := state.Close(); closeErr != nil {
				err = errors.Join(err, closeErr)
			}
		}
	}()

	callSafetensorsPhaseHook(options, SafetensorsPhaseReading)
	shardLimits := limits.safetensorsLimits()
	var shardBytes int64
	loaded := 0
	for _, shard := range shards {
		if err := ctx.Err(); err != nil {
			return nil, diagnostics, err
		}
		if err := validateShardFileName(shard); err != nil {
			return nil, diagnostics, err
		}
		// Nama polos saja tidak mencegah symlink keluar direktori
		// muatan; selesaikan containment setelah resolusi symlink.
		path, err := resolveContainedFile(dir, shard)
		if err != nil {
			return nil, diagnostics, err
		}
		info, statErr := os.Stat(path)
		if statErr != nil {
			return nil, diagnostics, fmt.Errorf("stat shard %q: %w", shard, statErr)
		}
		if info.Size() > limits.MaxShardFileBytes {
			return nil, diagnostics, resourceCountLimit64("safetensors_shard_file_bytes", info.Size(), limits.MaxShardFileBytes)
		}
		if info.Size() > limits.MaxTotalBytes-shardBytes {
			return nil, diagnostics, resourceCountLimit64("safetensors_load_total_bytes", shardBytes+info.Size(), limits.MaxTotalBytes)
		}
		file, readErr := ReadSafetensorsFile(path, shardLimits)
		if readErr != nil {
			return nil, diagnostics, fmt.Errorf("read shard %q: %w", shard, readErr)
		}
		shardBytes += info.Size()
		for _, item := range byShard[shard] {
			if err := ctx.Err(); err != nil {
				return nil, diagnostics, err
			}
			entry, ok := file.Metadata(item.source)
			if !ok {
				return nil, diagnostics, fmt.Errorf("%w: shard %q has no tensor %q", errs.ErrInvalidSerialization, shard, item.source)
			}
			if options.ExpectedDType != dtype.Invalid && entry.DType != options.ExpectedDType {
				return nil, diagnostics, fmt.Errorf("%w: tensor %q has dtype %s, want %s", errs.ErrUnsupportedDType, item.source, entry.DType, options.ExpectedDType)
			}
			elements, numelErr := entry.Shape.Numel()
			if numelErr != nil {
				return nil, diagnostics, numelErr
			}
			if elements > limits.MaxElements {
				return nil, diagnostics, resourceCountLimit64("safetensors_load_elements", elements, limits.MaxElements)
			}
			loaded++
			if loaded > limits.MaxTensors {
				return nil, diagnostics, resourceCountLimit("safetensors_load_tensors", loaded, limits.MaxTensors)
			}
			value, tensorErr := file.Tensor(item.source)
			if tensorErr != nil {
				return nil, diagnostics, tensorErr
			}
			putErr := state.Put(item.target, value)
			closeErr := value.Close()
			if putErr != nil {
				return nil, diagnostics, putErr
			}
			if closeErr != nil {
				return nil, diagnostics, closeErr
			}
		}
	}
	diagnostics.sortAll()
	if options.Strict && !diagnostics.Empty() {
		return nil, diagnostics, &WeightKeyError{Diagnostics: *diagnostics}
	}
	committed = true
	return state, diagnostics, nil
}

func selectSafetensorsWeights(names, expected []string, maxStringBytes int, diagnostics *WeightKeyDiagnostics) ([]string, error) {
	if expected == nil {
		result := append([]string(nil), names...)
		sort.Strings(result)
		return result, nil
	}
	available := make(map[string]struct{}, len(names))
	for _, name := range names {
		available[name] = struct{}{}
	}
	seen := make(map[string]struct{}, len(expected))
	selected := make([]string, 0, len(expected))
	for _, name := range expected {
		if err := validateSafetensorsIndexWeightName(name, SafetensorsIndexLimits{MaxStringBytes: maxStringBytes}); err != nil {
			return nil, err
		}
		if _, duplicate := seen[name]; duplicate {
			diagnostics.Duplicates = append(diagnostics.Duplicates, name)
			continue
		}
		seen[name] = struct{}{}
		if _, ok := available[name]; !ok {
			diagnostics.Missing = append(diagnostics.Missing, name)
			continue
		}
		selected = append(selected, name)
	}
	for _, name := range names {
		if _, ok := seen[name]; !ok {
			diagnostics.Unexpected = append(diagnostics.Unexpected, name)
		}
	}
	sort.Strings(selected)
	return selected, nil
}

func mapSafetensorsWeights(selected []string, mapper SafetensorsWeightMapper, maxStringBytes int, diagnostics *WeightKeyDiagnostics) ([]safetensorsWeightLoad, error) {
	result := make([]safetensorsWeightLoad, 0, len(selected))
	targets := make(map[string]struct{}, len(selected))
	for _, source := range selected {
		target := source
		if mapper != nil {
			var ok bool
			target, ok = mapper.Map(source)
			if !ok {
				diagnostics.Unmapped = append(diagnostics.Unmapped, source)
				continue
			}
		}
		if err := validateSafetensorsIndexWeightName(target, SafetensorsIndexLimits{MaxStringBytes: maxStringBytes}); err != nil {
			return nil, err
		}
		if _, duplicate := targets[target]; duplicate {
			diagnostics.DuplicateTargets = append(diagnostics.DuplicateTargets, target)
			continue
		}
		targets[target] = struct{}{}
		result = append(result, safetensorsWeightLoad{source: source, target: target})
	}
	return result, nil
}
