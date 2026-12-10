package interop

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"sort"
	"unicode/utf8"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/shape"
	"github.com/adhitiad/gotorch/src/tensor"
)

type safetensorsHeaderEntry struct {
	DType       string  `json:"dtype"`
	Shape       []int64 `json:"shape"`
	DataOffsets []int64 `json:"data_offsets"`
}

type safetensorsOffset struct {
	name     string
	entry    SafetensorsTensor
	begin    int64
	end      int64
	elements int64
}

// ReadSafetensorsFile membaca file dengan batas ukuran yang diberikan.
func ReadSafetensorsFile(path string, limits SafetensorsLimits) (*SafetensorsFile, error) {
	if err := limits.Validate(); err != nil {
		return nil, err
	}
	file, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open safetensors file: %w", err)
	}
	defer file.Close()

	readLimit := limits.MaxFileBytes
	if readLimit < maxSafetensorsInt64 {
		readLimit++
	}
	data, err := io.ReadAll(io.LimitReader(file, readLimit))
	if err != nil {
		return nil, fmt.Errorf("read safetensors file: %w", err)
	}
	if int64(len(data)) > limits.MaxFileBytes {
		return nil, &ResourceLimitError{
			Limit: "safetensors_file_bytes", Actual: int64(len(data)), Allowed: limits.MaxFileBytes,
		}
	}
	return ParseSafetensors(data, limits)
}

// ReadSafetensorsNames membaca dan memvalidasi header Safetensors lalu
// mengembalikan nama tensor terurut tanpa memuat payload. Dipakai untuk
// membangun indeks nama-ke-shard sebelum loader ketat membaca payload;
// validasi kelengkapan payload tetap dilakukan saat payload dibaca.
func ReadSafetensorsNames(path string, limits SafetensorsLimits) ([]string, error) {
	if err := limits.Validate(); err != nil {
		return nil, err
	}
	file, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open safetensors file: %w", err)
	}
	defer file.Close()

	var prefix [safetensorsHeaderPrefixBytes]byte
	if _, err := io.ReadFull(file, prefix[:]); err != nil {
		return nil, fmt.Errorf("%w: safetensors header prefix is truncated", errs.ErrInvalidSerialization)
	}
	headerLength := binary.LittleEndian.Uint64(prefix[:])
	if headerLength > uint64(limits.MaxHeaderBytes) {
		return nil, &ResourceLimitError{
			Limit: "safetensors_header_bytes", Actual: saturatingInt64(headerLength), Allowed: limits.MaxHeaderBytes,
		}
	}
	header := make([]byte, int(headerLength))
	if _, err := io.ReadFull(file, header); err != nil {
		return nil, fmt.Errorf("%w: safetensors header is truncated", errs.ErrInvalidSerialization)
	}
	entries, _, err := decodeSafetensorsHeader(header, limits)
	if err != nil {
		return nil, err
	}
	names := make([]string, len(entries))
	for i, entry := range entries {
		names[i] = entry.name
	}
	sort.Strings(names)
	return names, nil
}

// safetensorsHeaderFile adalah hasil baca header-only satu berkas
// SafeTensors: entri hasil dekode header yang tervalidasi, panjang
// header, dan ukuran berkas. Payload tidak dibaca.
type safetensorsHeaderFile struct {
	entries   []safetensorsOffset
	headerLen int64
	fileSize  int64
}

// readSafetensorsHeaderFile membaca dan memvalidasi header satu berkas
// SafeTensors tanpa memuat payload: batas berkas/header diterapkan,
// entri header didekode dengan batas yang sama seperti parser penuh,
// dan rentang offset harus menutupi payload secara persis tanpa gap
// atau overlap. Kepala yang terpotong dan payload yang tidak cocok
// dilaporkan sebagai ErrInvalidSerialization.
func readSafetensorsHeaderFile(path string, limits SafetensorsLimits) (safetensorsHeaderFile, error) {
	if err := limits.Validate(); err != nil {
		return safetensorsHeaderFile{}, err
	}
	info, err := os.Stat(path)
	if err != nil {
		return safetensorsHeaderFile{}, fmt.Errorf("%w: stat safetensors file failed", errs.ErrInvalidState)
	}
	if info.IsDir() {
		return safetensorsHeaderFile{}, fmt.Errorf("%w: safetensors path is a directory", errs.ErrInvalidArgument)
	}
	if info.Size() > limits.MaxFileBytes {
		return safetensorsHeaderFile{}, &ResourceLimitError{Limit: "safetensors_file_bytes", Actual: info.Size(), Allowed: limits.MaxFileBytes}
	}
	file, err := os.Open(path)
	if err != nil {
		return safetensorsHeaderFile{}, fmt.Errorf("%w: open safetensors file failed", errs.ErrInvalidState)
	}
	defer file.Close()
	var prefix [safetensorsHeaderPrefixBytes]byte
	if _, err := io.ReadFull(file, prefix[:]); err != nil {
		return safetensorsHeaderFile{}, fmt.Errorf("%w: safetensors header prefix is truncated", errs.ErrInvalidSerialization)
	}
	headerLength := binary.LittleEndian.Uint64(prefix[:])
	if headerLength > uint64(limits.MaxHeaderBytes) {
		return safetensorsHeaderFile{}, &ResourceLimitError{Limit: "safetensors_header_bytes", Actual: saturatingInt64(headerLength), Allowed: limits.MaxHeaderBytes}
	}
	if int64(headerLength) > info.Size()-safetensorsHeaderPrefixBytes {
		return safetensorsHeaderFile{}, fmt.Errorf("%w: safetensors header is truncated", errs.ErrInvalidSerialization)
	}
	header := make([]byte, int(headerLength))
	if _, err := io.ReadFull(file, header); err != nil {
		return safetensorsHeaderFile{}, fmt.Errorf("%w: safetensors header is truncated", errs.ErrInvalidSerialization)
	}
	entries, _, err := decodeSafetensorsHeader(header, limits)
	if err != nil {
		return safetensorsHeaderFile{}, err
	}
	payloadSize := info.Size() - safetensorsHeaderPrefixBytes - int64(headerLength)
	ordered := append([]safetensorsOffset(nil), entries...)
	sort.Slice(ordered, func(i, j int) bool { return ordered[i].begin < ordered[j].begin })
	var cursor int64
	for _, entry := range ordered {
		if entry.begin != cursor {
			return safetensorsHeaderFile{}, fmt.Errorf("%w: safetensors data gap or overlap at %q", errs.ErrInvalidSerialization, entry.name)
		}
		cursor = entry.end
	}
	if cursor != payloadSize {
		return safetensorsHeaderFile{}, fmt.Errorf("%w: safetensors data length does not match header offsets", errs.ErrInvalidSerialization)
	}
	return safetensorsHeaderFile{entries: entries, headerLen: int64(headerLength), fileSize: info.Size()}, nil
}

// ParseSafetensors memvalidasi header dan data Safetensors sebelum menerbitkan
// SafetensorsFile. Buffer input tidak pernah dipertahankan.
func ParseSafetensors(data []byte, limits SafetensorsLimits) (*SafetensorsFile, error) {
	if err := limits.Validate(); err != nil {
		return nil, err
	}
	if int64(len(data)) > limits.MaxFileBytes {
		return nil, &ResourceLimitError{
			Limit: "safetensors_file_bytes", Actual: int64(len(data)), Allowed: limits.MaxFileBytes,
		}
	}
	if len(data) < safetensorsHeaderPrefixBytes {
		return nil, fmt.Errorf("%w: safetensors header prefix is truncated", errs.ErrInvalidSerialization)
	}

	headerLength := binary.LittleEndian.Uint64(data[:safetensorsHeaderPrefixBytes])
	if headerLength > uint64(limits.MaxHeaderBytes) {
		return nil, &ResourceLimitError{
			Limit: "safetensors_header_bytes", Actual: saturatingInt64(headerLength), Allowed: limits.MaxHeaderBytes,
		}
	}
	if headerLength > uint64(len(data)-safetensorsHeaderPrefixBytes) {
		return nil, fmt.Errorf("%w: safetensors header is truncated", errs.ErrInvalidSerialization)
	}
	headerEnd := safetensorsHeaderPrefixBytes + int(headerLength)
	header := data[safetensorsHeaderPrefixBytes:headerEnd]
	payload := data[headerEnd:]

	entries, metadata, err := decodeSafetensorsHeader(header, limits)
	if err != nil {
		return nil, err
	}
	ordered, err := validateSafetensorsOffsets(entries, payload, limits)
	if err != nil {
		return nil, err
	}

	tensors := make(map[string]SafetensorsTensor, len(ordered))
	offsets := make(map[string][2]int64, len(ordered))
	for _, item := range ordered {
		tensors[item.name] = item.entry
		offsets[item.name] = [2]int64{item.begin, item.end}
	}
	return &SafetensorsFile{
		limits:   limits,
		tensors:  tensors,
		offsets:  offsets,
		data:     append([]byte(nil), payload...),
		metadata: metadata,
	}, nil
}

func decodeSafetensorsHeader(header []byte, limits SafetensorsLimits) ([]safetensorsOffset, map[string]string, error) {
	if !utf8.Valid(header) {
		return nil, nil, fmt.Errorf("%w: safetensors header is not valid UTF-8", errs.ErrInvalidSerialization)
	}
	decoder := json.NewDecoder(bytes.NewReader(header))
	decoder.UseNumber()

	token, err := decoder.Token()
	if err != nil || token != json.Delim('{') {
		return nil, nil, fmt.Errorf("%w: safetensors header must be a JSON object", errs.ErrInvalidSerialization)
	}
	seen := make(map[string]struct{})
	offsets := make([]safetensorsOffset, 0)
	metadata := make(map[string]string)
	for decoder.More() {
		keyToken, err := decoder.Token()
		if err != nil {
			return nil, nil, fmt.Errorf("%w: malformed safetensors header key: %v", errs.ErrInvalidSerialization, err)
		}
		key, ok := keyToken.(string)
		if !ok {
			return nil, nil, fmt.Errorf("%w: safetensors header key is not a string", errs.ErrInvalidSerialization)
		}
		if err := validateSafetensorsString(key, limits.MaxStringBytes); err != nil {
			return nil, nil, err
		}
		if _, duplicate := seen[key]; duplicate {
			return nil, nil, fmt.Errorf("%w: duplicate safetensors header key %q", errs.ErrInvalidSerialization, key)
		}
		seen[key] = struct{}{}

		if key == safetensorsMetadataKey {
			parsed, err := decodeSafetensorsMetadata(decoder, limits)
			if err != nil {
				return nil, nil, err
			}
			metadata = parsed
			continue
		}

		var raw json.RawMessage
		if err := decoder.Decode(&raw); err != nil {
			return nil, nil, fmt.Errorf("%w: malformed safetensors entry %q", errs.ErrInvalidSerialization, key)
		}
		item, err := decodeSafetensorsEntry(key, raw, limits)
		if err != nil {
			return nil, nil, err
		}
		offsets = append(offsets, item)
		if len(offsets) > limits.MaxTensors {
			return nil, nil, &ResourceLimitError{
				Limit: "safetensors_tensor_count", Actual: int64(len(offsets)), Allowed: int64(limits.MaxTensors),
			}
		}
	}
	if token, err := decoder.Token(); err != nil || token != json.Delim('}') {
		return nil, nil, fmt.Errorf("%w: safetensors header is not closed", errs.ErrInvalidSerialization)
	}
	if err := requireJSONEOF(decoder); err != nil {
		return nil, nil, err
	}
	return offsets, metadata, nil
}

func decodeSafetensorsMetadata(decoder *json.Decoder, limits SafetensorsLimits) (map[string]string, error) {
	token, err := decoder.Token()
	if err != nil || token != json.Delim('{') {
		return nil, fmt.Errorf("%w: safetensors metadata must be an object", errs.ErrInvalidSerialization)
	}
	result := make(map[string]string)
	seen := make(map[string]struct{})
	for decoder.More() {
		keyToken, err := decoder.Token()
		if err != nil {
			return nil, fmt.Errorf("%w: malformed safetensors metadata key", errs.ErrInvalidSerialization)
		}
		key, ok := keyToken.(string)
		if !ok {
			return nil, fmt.Errorf("%w: safetensors metadata key is not a string", errs.ErrInvalidSerialization)
		}
		if err := validateSafetensorsString(key, limits.MaxStringBytes); err != nil {
			return nil, err
		}
		if _, duplicate := seen[key]; duplicate {
			return nil, fmt.Errorf("%w: duplicate safetensors metadata key %q", errs.ErrInvalidSerialization, key)
		}
		seen[key] = struct{}{}
		if len(seen) > limits.MaxTensors {
			return nil, &ResourceLimitError{
				Limit: "safetensors_metadata_count", Actual: int64(len(seen)), Allowed: int64(limits.MaxTensors),
			}
		}
		var value string
		if err := decoder.Decode(&value); err != nil {
			return nil, fmt.Errorf("%w: safetensors metadata value %q is not a string", errs.ErrInvalidSerialization, key)
		}
		if err := validateSafetensorsString(value, limits.MaxStringBytes); err != nil {
			return nil, err
		}
		result[key] = value
	}
	if token, err := decoder.Token(); err != nil || token != json.Delim('}') {
		return nil, fmt.Errorf("%w: safetensors metadata is not closed", errs.ErrInvalidSerialization)
	}
	return result, nil
}

func decodeSafetensorsEntry(name string, raw json.RawMessage, limits SafetensorsLimits) (safetensorsOffset, error) {
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.DisallowUnknownFields()
	decoder.UseNumber()
	var header safetensorsHeaderEntry
	if err := decoder.Decode(&header); err != nil {
		return safetensorsOffset{}, fmt.Errorf("%w: safetensors entry %q is malformed: %v", errs.ErrInvalidSerialization, name, err)
	}
	if err := requireJSONEOF(decoder); err != nil {
		return safetensorsOffset{}, fmt.Errorf("safetensors entry %q: %w", name, err)
	}
	if err := validateSafetensorsName(name); err != nil {
		return safetensorsOffset{}, err
	}
	if len(header.Shape) > limits.MaxShapeRank {
		return safetensorsOffset{}, &ResourceLimitError{
			Limit: "safetensors_shape_rank", Actual: int64(len(header.Shape)), Allowed: int64(limits.MaxShapeRank),
		}
	}
	dimensions, err := shape.New(header.Shape...)
	if err != nil {
		return safetensorsOffset{}, fmt.Errorf("safetensors entry %q shape: %w", name, err)
	}
	elements, err := dimensions.Numel()
	if err != nil {
		return safetensorsOffset{}, err
	}
	if elements > limits.MaxElements {
		return safetensorsOffset{}, &ResourceLimitError{
			Limit: "safetensors_elements", Actual: elements, Allowed: limits.MaxElements,
		}
	}
	value, ok := safetensorsDType(header.DType)
	if !ok {
		return safetensorsOffset{}, fmt.Errorf("%w: safetensors entry %q dtype %q", errs.ErrUnsupportedDType, name, header.DType)
	}
	wantBytes, err := checkedSafetensorsBytes(elements, value)
	if err != nil {
		return safetensorsOffset{}, err
	}
	if len(header.DataOffsets) != 2 {
		return safetensorsOffset{}, fmt.Errorf("%w: safetensors entry %q needs two data offsets", errs.ErrInvalidSerialization, name)
	}
	begin, end := header.DataOffsets[0], header.DataOffsets[1]
	if begin < 0 || end < begin {
		return safetensorsOffset{}, fmt.Errorf("%w: safetensors entry %q has invalid data offsets", errs.ErrInvalidSerialization, name)
	}
	if end-begin != wantBytes {
		return safetensorsOffset{}, fmt.Errorf("%w: safetensors entry %q declares %d bytes, want %d", errs.ErrInvalidSerialization, name, end-begin, wantBytes)
	}
	return safetensorsOffset{
		name:  name,
		entry: SafetensorsTensor{Name: name, DType: value, Shape: dimensions},
		begin: begin, end: end, elements: elements,
	}, nil
}

func validateSafetensorsOffsets(entries []safetensorsOffset, payload []byte, limits SafetensorsLimits) ([]safetensorsOffset, error) {
	if int64(len(payload)) > limits.MaxFileBytes {
		return nil, &ResourceLimitError{
			Limit: "safetensors_data_bytes", Actual: int64(len(payload)), Allowed: limits.MaxFileBytes,
		}
	}
	ordered := append([]safetensorsOffset(nil), entries...)
	sort.Slice(ordered, func(i, j int) bool { return ordered[i].begin < ordered[j].begin })
	cursor := int64(0)
	for _, item := range ordered {
		if item.begin != cursor {
			return nil, fmt.Errorf("%w: safetensors data gap or overlap at %q", errs.ErrInvalidSerialization, item.name)
		}
		cursor = item.end
	}
	if cursor != int64(len(payload)) {
		return nil, fmt.Errorf("%w: safetensors data length %d, offsets end at %d", errs.ErrInvalidSerialization, len(payload), cursor)
	}
	return ordered, nil
}

func requireJSONEOF(decoder *json.Decoder) error {
	var extra json.RawMessage
	if err := decoder.Decode(&extra); err != io.EOF {
		return fmt.Errorf("%w: trailing JSON content", errs.ErrInvalidSerialization)
	}
	return nil
}

// Names mengembalikan nama tensor secara terurut.
func (f *SafetensorsFile) Names() []string {
	if f == nil {
		return nil
	}
	names := make([]string, 0, len(f.tensors))
	for name := range f.tensors {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}

// Metadata mengembalikan deskripsi tensor dan status keberadaannya.
func (f *SafetensorsFile) Metadata(name string) (SafetensorsTensor, bool) {
	if f == nil {
		return SafetensorsTensor{}, false
	}
	entry, ok := f.tensors[name]
	return entry, ok
}

// CustomMetadata mengembalikan salinan metadata pengguna.
func (f *SafetensorsFile) CustomMetadata() map[string]string {
	if f == nil {
		return nil
	}
	result := make(map[string]string, len(f.metadata))
	for key, value := range f.metadata {
		result[key] = value
	}
	return result
}

// Bytes mengembalikan salinan payload mentah untuk satu tensor.
func (f *SafetensorsFile) Bytes(name string) ([]byte, error) {
	if f == nil {
		return nil, fmt.Errorf("%w: nil safetensors file", errs.ErrInvalidArgument)
	}
	offset, ok := f.offsets[name]
	if !ok {
		return nil, fmt.Errorf("%w: safetensors tensor %q", errs.ErrInvalidArgument, name)
	}
	return append([]byte(nil), f.data[offset[0]:offset[1]]...), nil
}

// Tensor membangun tensor GoTorch dari payload yang sudah divalidasi.
func (f *SafetensorsFile) Tensor(name string) (*tensor.Tensor, error) {
	entry, ok := f.Metadata(name)
	if !ok {
		return nil, fmt.Errorf("%w: safetensors tensor %q", errs.ErrInvalidArgument, name)
	}
	raw, err := f.Bytes(name)
	if err != nil {
		return nil, err
	}
	return decodeSafetensorsTensor(entry, raw)
}
