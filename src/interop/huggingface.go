package interop

import (
	"fmt"
	"io"
	"os"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// HuggingFaceMetadataVersion adalah versi kontrak untuk subset metadata
// Hugging Face yang diparsing oleh paket ini. Versi ini berubah bila daftar
// field, aturan konversi atau pemetaan arsitektur berubah.
const HuggingFaceMetadataVersion uint32 = 1

// Nama berkas metadata Hugging Face yang dikenal.
const (
	HuggingFaceConfigFileName     = "config.json"
	HuggingFaceGenerationFileName = "generation_config.json"
	maxHuggingFaceInt             = int64(^uint64(0) >> 1)
	maxHuggingFacePlatformInt     = int64(^uint(0) >> 1)
	huggingFaceDefaultRoPETheta   = 10000
)

// HuggingFaceLimits membatasi alokasi saat mengurai metadata Hugging Face.
type HuggingFaceLimits struct {
	MaxFileBytes        int64 `json:"max_file_bytes"`
	MaxObjectFields     int   `json:"max_object_fields"`
	MaxArrayItems       int   `json:"max_array_items"`
	MaxStringBytes      int   `json:"max_string_bytes"`
	MaxDepth            int   `json:"max_depth"`
	MaxGenerationLength int64 `json:"max_generation_length"`
	MaxTokenID          int64 `json:"max_token_id"`
}

// DefaultHuggingFaceLimits mengembalikan batas konservatif untuk metadata lokal.
func DefaultHuggingFaceLimits() HuggingFaceLimits {
	return HuggingFaceLimits{
		MaxFileBytes:        1 << 20,
		MaxObjectFields:     128,
		MaxArrayItems:       256,
		MaxStringBytes:      4096,
		MaxDepth:            16,
		MaxGenerationLength: 1 << 20,
		MaxTokenID:          1<<31 - 1,
	}
}

// Validate memeriksa bahwa semua batas Hugging Face positif dan konsisten.
func (l HuggingFaceLimits) Validate() error {
	if l.MaxFileBytes <= 0 || l.MaxFileBytes >= maxHuggingFaceInt || l.MaxGenerationLength <= 0 || l.MaxTokenID <= 0 {
		return fmt.Errorf("%w: Hugging Face size limits are invalid", errs.ErrInvalidArgument)
	}
	if l.MaxObjectFields <= 0 || l.MaxArrayItems <= 0 || l.MaxStringBytes <= 0 || l.MaxDepth <= 0 {
		return fmt.Errorf("%w: Hugging Face count limits must be positive", errs.ErrInvalidArgument)
	}
	return nil
}

// HuggingFaceConfig adalah representasi tervalidasi dari config.json.
type HuggingFaceConfig struct {
	ModelType             string
	Architectures         []string
	TorchDType            string
	GoTorchDType          dtype.DType
	VocabSize             int64
	HiddenSize            int64
	IntermediateSize      int64
	NumHiddenLayers       int64
	NumAttentionHeads     int64
	NumKeyValueHeads      int64
	MaxPositionEmbeddings int64
	RoPETheta             float64
	BOS                   []int64
	EOS                   []int64
	PAD                   []int64
	// TieWordEmbeddings adalah nilai tie_word_embeddings yang dinyatakan
	// eksplisit (HasTieWordEmbeddings membedakannya dari tidak dinyatakan).
	TieWordEmbeddings    bool
	HasTieWordEmbeddings bool
	Architecture         HuggingFaceArchitecture
	// AttentionBias dan MLPBias adalah nilai efektif attention_bias /
	// mlp_bias config (default false bila tidak dinyatakan). Decoder
	// builder saat ini hanya mewujudkan varian false; nilai true
	// ditolak pada resolusi plan/builder, bukan diabaikan.
	// Field-field berikut ditambahkan di akhir struct demi kompatibilitas
	// literal posisional pemakai lama.
	AttentionBias    bool
	HasAttentionBias bool
	MLPBias          bool
	HasMLPBias       bool
	// AttentionDropout dicatat apa adanya; dropout tidak mengubah
	// graph inferensi, tetapi nilainya dipertahankan untuk jalur
	// training di masa depan.
	AttentionDropout float64
	// RopeInterleaved adalah nilai efektif rope_interleaved (default
	// false). Variasi RoPE interleaved belum diimplementasikan dan
	// ditolak untuk arsitektur RoPE.
	RopeInterleaved bool
}

// Clone mengembalikan salinan config sehingga pemanggil tidak dapat mengubah
// data internal yang dipakai pemetaan arsitektur.
func (c *HuggingFaceConfig) Clone() *HuggingFaceConfig {
	if c == nil {
		return nil
	}
	copyValue := *c
	copyValue.Architectures = append([]string(nil), c.Architectures...)
	copyValue.BOS = append([]int64(nil), c.BOS...)
	copyValue.EOS = append([]int64(nil), c.EOS...)
	copyValue.PAD = append([]int64(nil), c.PAD...)
	copyValue.Architecture = cloneHuggingFaceArchitecture(c.Architecture)
	return &copyValue
}

// HuggingFaceGenerationMetadata adalah representasi tervalidasi dari
// generation_config.json. Flag Has* membedakan field yang tidak dinyatakan
// dari nilai nol yang memang ditulis eksplisit.
type HuggingFaceGenerationMetadata struct {
	BOS                   []int64
	EOS                   []int64
	PAD                   []int64
	MaxLength             int64
	MaxNewTokens          int64
	DoSample              bool
	Temperature           float64
	TopK                  int64
	TopP                  float64
	RepetitionPenalty     float64
	NumReturnSequences    int64
	HasMaxLength          bool
	HasMaxNewTokens       bool
	HasDoSample           bool
	HasTemperature        bool
	HasTopK               bool
	HasTopP               bool
	HasRepetitionPenalty  bool
	HasNumReturnSequences bool
}

// Clone mengembalikan salinan metadata generation.
func (m *HuggingFaceGenerationMetadata) Clone() *HuggingFaceGenerationMetadata {
	if m == nil {
		return nil
	}
	copyValue := *m
	copyValue.BOS = append([]int64(nil), m.BOS...)
	copyValue.EOS = append([]int64(nil), m.EOS...)
	copyValue.PAD = append([]int64(nil), m.PAD...)
	return &copyValue
}

func readHuggingFaceFile(path string, limits HuggingFaceLimits) ([]byte, error) {
	if err := limits.Validate(); err != nil {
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
			Limit: "huggingface_file_bytes", Actual: int64(len(data)), Allowed: limits.MaxFileBytes,
		}
	}
	return data, nil
}
