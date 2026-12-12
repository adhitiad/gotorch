package interop

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/adhitiad/gotorch/src/errs"
)

const (
	// SafetensorsIndexFileName adalah nama indeks shard yang dikenal.
	SafetensorsIndexFileName = "safetensors.index.json"
	// SafetensorsIndexVersion adalah versi kontrak subset indeks yang diterima.
	SafetensorsIndexVersion uint32 = 1

	safetensorsShardSuffix = ".safetensors"
)

// SafetensorsIndexLimits membatasi alokasi saat mengurai indeks shard.
type SafetensorsIndexLimits struct {
	MaxFileBytes    int64 `json:"max_file_bytes"`
	MaxObjectFields int   `json:"max_object_fields"`
	MaxEntries      int   `json:"max_entries"`
	MaxStringBytes  int   `json:"max_string_bytes"`
	MaxDepth        int   `json:"max_depth"`
	MaxShardFiles   int   `json:"max_shard_files"`
}

// DefaultSafetensorsIndexLimits mengembalikan batas konservatif untuk indeks lokal.
func DefaultSafetensorsIndexLimits() SafetensorsIndexLimits {
	return SafetensorsIndexLimits{
		MaxFileBytes:    1 << 20,
		MaxObjectFields: 16,
		MaxEntries:      65536,
		MaxStringBytes:  4096,
		MaxDepth:        4,
		MaxShardFiles:   512,
	}
}

// Validate memeriksa bahwa semua batas indeks positif.
func (l SafetensorsIndexLimits) Validate() error {
	if l.MaxFileBytes <= 0 || l.MaxFileBytes >= maxSafetensorsInt64 {
		return fmt.Errorf("%w: safetensors index size limits are invalid", errs.ErrInvalidArgument)
	}
	if l.MaxObjectFields <= 0 || l.MaxEntries <= 0 || l.MaxStringBytes <= 0 || l.MaxDepth < 2 || l.MaxShardFiles <= 0 {
		return fmt.Errorf("%w: safetensors index count limits are invalid", errs.ErrInvalidArgument)
	}
	return nil
}

// SafetensorsIndex adalah representasi tervalidasi dari safetensors.index.json.
// Peta bobot disimpan privat dan hanya dibagikan lewat salinan.
type SafetensorsIndex struct {
	TotalSize    int64
	HasTotalSize bool

	weightMap map[string]string
	shards    []string
}

// Clone mengembalikan salinan indeks yang tidak berbagi peta atau slice.
func (i *SafetensorsIndex) Clone() *SafetensorsIndex {
	if i == nil {
		return nil
	}
	result := &SafetensorsIndex{
		TotalSize:    i.TotalSize,
		HasTotalSize: i.HasTotalSize,
		weightMap:    make(map[string]string, len(i.weightMap)),
		shards:       append([]string(nil), i.shards...),
	}
	for name, shard := range i.weightMap {
		result.weightMap[name] = shard
	}
	return result
}

// WeightNames mengembalikan nama bobot secara terurut.
func (i *SafetensorsIndex) WeightNames() []string {
	if i == nil {
		return nil
	}
	names := make([]string, 0, len(i.weightMap))
	for name := range i.weightMap {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}

// ShardFor mengembalikan nama berkas shard untuk sebuah bobot.
func (i *SafetensorsIndex) ShardFor(name string) (string, bool) {
	if i == nil {
		return "", false
	}
	shard, ok := i.weightMap[name]
	return shard, ok
}

// ShardFiles mengembalikan nama berkas shard unik secara terurut.
func (i *SafetensorsIndex) ShardFiles() []string {
	if i == nil {
		return nil
	}
	return append([]string(nil), i.shards...)
}

// ParseSafetensorsIndex mengurai subset indeks yang dikenal dengan batas ketat.
func ParseSafetensorsIndex(data []byte, limits SafetensorsIndexLimits) (*SafetensorsIndex, error) {
	if err := limits.Validate(); err != nil {
		return nil, err
	}
	if int64(len(data)) > limits.MaxFileBytes {
		return nil, &ResourceLimitError{
			Limit: "safetensors_index_file_bytes", Actual: int64(len(data)), Allowed: limits.MaxFileBytes,
		}
	}
	if !utf8.Valid(data) {
		return nil, fmt.Errorf("%w: safetensors index is not valid UTF-8", errs.ErrInvalidSerialization)
	}
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.UseNumber()
	token, err := decoder.Token()
	if err != nil || token != json.Delim('{') {
		return nil, fmt.Errorf("%w: safetensors index must be a JSON object", errs.ErrInvalidSerialization)
	}
	index := &SafetensorsIndex{weightMap: make(map[string]string)}
	seen := make(map[string]struct{})
	fields := 0
	for decoder.More() {
		key, err := decodeSafetensorsIndexKey(decoder, limits, seen, &fields, "safetensors_index_object_fields")
		if err != nil {
			return nil, err
		}
		switch key {
		case "metadata":
			if err := decodeSafetensorsIndexMetadata(decoder, limits, index); err != nil {
				return nil, fmt.Errorf("safetensors index metadata: %w", err)
			}
		case "weight_map":
			if err := decodeSafetensorsIndexWeightMap(decoder, limits, index); err != nil {
				return nil, fmt.Errorf("safetensors index weight_map: %w", err)
			}
		default:
			return nil, fmt.Errorf("%w: unsupported safetensors index field %q", errs.ErrUnsupportedOperation, key)
		}
	}
	if closing, err := decoder.Token(); err != nil || closing != json.Delim('}') {
		return nil, fmt.Errorf("%w: safetensors index object is not closed", errs.ErrInvalidSerialization)
	}
	if err := requireJSONEOF(decoder); err != nil {
		return nil, err
	}
	shards := make(map[string]struct{})
	for _, shard := range index.weightMap {
		shards[shard] = struct{}{}
	}
	if len(shards) > limits.MaxShardFiles {
		return nil, resourceCountLimit("safetensors_index_shards", len(shards), limits.MaxShardFiles)
	}
	index.shards = make([]string, 0, len(shards))
	for shard := range shards {
		index.shards = append(index.shards, shard)
	}
	sort.Strings(index.shards)
	return index, nil
}

// ReadSafetensorsIndexFile membaca indeks dari berkas dengan batas ukuran.
func ReadSafetensorsIndexFile(path string, limits SafetensorsIndexLimits) (*SafetensorsIndex, error) {
	if err := limits.Validate(); err != nil {
		return nil, err
	}
	if _, err := statRegularFile(path); err != nil {
		return nil, err
	}
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	data, err := io.ReadAll(io.LimitReader(file, limits.MaxFileBytes+1))
	if err != nil {
		return nil, err
	}
	if int64(len(data)) > limits.MaxFileBytes {
		return nil, &ResourceLimitError{
			Limit: "safetensors_index_file_bytes", Actual: int64(len(data)), Allowed: limits.MaxFileBytes,
		}
	}
	return ParseSafetensorsIndex(data, limits)
}

func decodeSafetensorsIndexKey(decoder *json.Decoder, limits SafetensorsIndexLimits, seen map[string]struct{}, fields *int, limitLabel string) (string, error) {
	token, err := decoder.Token()
	if err != nil {
		return "", fmt.Errorf("%w: malformed safetensors index key: %v", errs.ErrInvalidSerialization, err)
	}
	key, ok := token.(string)
	if !ok {
		return "", fmt.Errorf("%w: safetensors index key is not a string", errs.ErrInvalidSerialization)
	}
	if err := validateSafetensorsIndexString(key, limits, "index key"); err != nil {
		return "", err
	}
	if _, duplicate := seen[key]; duplicate {
		return "", fmt.Errorf("%w: duplicate safetensors index field %q", errs.ErrInvalidSerialization, key)
	}
	seen[key] = struct{}{}
	*fields++
	if *fields > limits.MaxObjectFields {
		return "", resourceCountLimit(limitLabel, *fields, limits.MaxObjectFields)
	}
	return key, nil
}

func decodeSafetensorsIndexMetadata(decoder *json.Decoder, limits SafetensorsIndexLimits, index *SafetensorsIndex) error {
	token, err := decoder.Token()
	if err != nil || token != json.Delim('{') {
		return fmt.Errorf("%w: safetensors index metadata must be an object", errs.ErrInvalidSerialization)
	}
	seen := make(map[string]struct{})
	fields := 0
	for decoder.More() {
		key, err := decodeSafetensorsIndexKey(decoder, limits, seen, &fields, "safetensors_index_object_fields")
		if err != nil {
			return err
		}
		if key != "total_size" {
			return fmt.Errorf("%w: unsupported safetensors index metadata field %q", errs.ErrUnsupportedOperation, key)
		}
		var raw json.RawMessage
		if err := decoder.Decode(&raw); err != nil {
			return fmt.Errorf("%w: malformed safetensors index total_size", errs.ErrInvalidSerialization)
		}
		total, err := decodeSafetensorsIndexInt(raw, "total_size")
		if err != nil {
			return err
		}
		if total < 0 {
			return fmt.Errorf("%w: safetensors index total_size is negative", errs.ErrInvalidArgument)
		}
		index.TotalSize = total
		index.HasTotalSize = true
	}
	if closing, err := decoder.Token(); err != nil || closing != json.Delim('}') {
		return fmt.Errorf("%w: safetensors index metadata is not closed", errs.ErrInvalidSerialization)
	}
	return nil
}

func decodeSafetensorsIndexWeightMap(decoder *json.Decoder, limits SafetensorsIndexLimits, index *SafetensorsIndex) error {
	token, err := decoder.Token()
	if err != nil || token != json.Delim('{') {
		return fmt.Errorf("%w: safetensors index weight_map must be an object", errs.ErrInvalidSerialization)
	}
	mapLimits := limits
	mapLimits.MaxObjectFields = limits.MaxEntries
	seen := make(map[string]struct{})
	count := 0
	for decoder.More() {
		name, err := decodeSafetensorsIndexKey(decoder, mapLimits, seen, &count, "safetensors_index_entries")
		if err != nil {
			return err
		}
		if err := validateSafetensorsIndexWeightName(name, limits); err != nil {
			return err
		}
		var shard string
		if err := decoder.Decode(&shard); err != nil {
			return fmt.Errorf("%w: safetensors index shard for %q is not a string", errs.ErrInvalidSerialization, name)
		}
		if err := validateSafetensorsIndexShard(shard, limits); err != nil {
			return err
		}
		index.weightMap[name] = shard
	}
	if closing, err := decoder.Token(); err != nil || closing != json.Delim('}') {
		return fmt.Errorf("%w: safetensors index weight_map is not closed", errs.ErrInvalidSerialization)
	}
	return nil
}

func decodeSafetensorsIndexInt(raw json.RawMessage, field string) (int64, error) {
	if isHuggingFaceNull(raw) {
		return 0, fmt.Errorf("%w: safetensors index %s must be an integer", errs.ErrInvalidSerialization, field)
	}
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.UseNumber()
	var number json.Number
	if err := decoder.Decode(&number); err != nil {
		return 0, fmt.Errorf("%w: safetensors index %s must be an integer", errs.ErrInvalidSerialization, field)
	}
	value, err := number.Int64()
	if err != nil {
		return 0, fmt.Errorf("%w: safetensors index %s must be an integer", errs.ErrInvalidSerialization, field)
	}
	if err := requireJSONEOF(decoder); err != nil {
		return 0, err
	}
	return value, nil
}

func validateSafetensorsIndexString(value string, limits SafetensorsIndexLimits, field string) error {
	if !utf8.ValidString(value) {
		return fmt.Errorf("%w: safetensors index %s is not valid UTF-8", errs.ErrInvalidSerialization, field)
	}
	if len(value) > limits.MaxStringBytes {
		return &ResourceLimitError{
			Limit: "safetensors_index_string_bytes", Actual: int64(len(value)), Allowed: int64(limits.MaxStringBytes),
		}
	}
	for _, r := range value {
		if unicode.IsControl(r) {
			return fmt.Errorf("%w: safetensors index %s contains a control character", errs.ErrInvalidSerialization, field)
		}
	}
	return nil
}

func validateSafetensorsIndexWeightName(name string, limits SafetensorsIndexLimits) error {
	if err := validateSafetensorsIndexString(name, limits, "weight name"); err != nil {
		return err
	}
	if err := validateSafetensorsName(name); err != nil {
		return err
	}
	trimmed := strings.TrimSpace(name)
	if trimmed != name || strings.HasPrefix(name, ".") || strings.HasSuffix(name, ".") || strings.Contains(name, "..") {
		return fmt.Errorf("%w: invalid safetensors index weight name %q", errs.ErrInvalidArgument, name)
	}
	return nil
}

func validateSafetensorsIndexShard(name string, limits SafetensorsIndexLimits) error {
	if err := validateSafetensorsIndexString(name, limits, "shard name"); err != nil {
		return err
	}
	if !strings.HasSuffix(name, safetensorsShardSuffix) || len(name) == len(safetensorsShardSuffix) || strings.Contains(name, "..") {
		return fmt.Errorf("%w: invalid safetensors index shard %q", errs.ErrInvalidArgument, name)
	}
	for _, r := range name {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '-' || r == '_' || r == '.' {
			continue
		}
		return fmt.Errorf("%w: invalid safetensors index shard %q", errs.ErrInvalidArgument, name)
	}
	return nil
}
