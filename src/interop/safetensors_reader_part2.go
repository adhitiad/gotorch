package interop

import (
	"encoding/json"
	"fmt"
	"io"
	"sort"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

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
