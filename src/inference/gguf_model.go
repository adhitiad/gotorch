// Package inference menyediakan runtime model untuk artefak terkuantisasi
// (GGUF dan ONNX terbatas) dalam TASK_14. File ini mengimplementasikan
// T14.4 (architecture assembly dan tokenizer binding untuk GGUF): pemetaan
// metadata GGUF ke ModelDescriptor, binding tensor bernama ke parameter
// modul GoTorch, konstruksi LoadedModel dari artefak GGUF, dan Forward()
// yang dieksekusi melalui transformer.DecoderOnlyModel + nn backend.
//
// Parser GGUF (src/interop/gguf.go) mengembalikan ModelArtifact; loader di
// sini mengambil ModelArtifact, memvalidasi arsitektur dan dimensi, lalu
// menghasilkan LoadedModel yang dapat dieksekusi melalui ModelSession.
//
// Kode ini Pure Go dan tidak memanggil Python, CGo, atau runtime eksternal
// apa pun.
package inference

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/observability"
)

// ggufMetadataKey adalah kunci metadata GGUF yang dikenal untuk familie
// model decoder-only (llama/mistral/qwen2-style).
const (
	ggufKeyArchitecture    = "general.architecture"
	ggufKeyVocabSize       = "llama.vocab_size"
	ggufKeyEmbeddingLength = "llama.embedding_length"
	ggufKeyBlockCount      = "llama.block_count"
	ggufKeyHeadCount       = "llama.attention.head_count"
	ggufKeyHeadCountKV     = "llama.attention.head_count_kv"
	ggufKeyContextLength   = "llama.context_length"
	ggufKeyRopeTheta       = "llama.rope.theta"
	ggufKeyRopeDim         = "llama.rope.dimension_count"
	ggufKeyBosTokenId      = "tokenizer.ggml.bos_token_id"
	ggufKeyEosTokenId      = "tokenizer.ggml.eos_token_id"
	ggufKeyUnknownTokenId  = "tokenizer.ggml.unknown_token_id"
	ggufKeyPaddingTokenId  = "tokenizer.ggml.padding_token_id"
	ggufKeyTokenizerModel  = "tokenizer.ggml.model"
	ggufKeyTokenList       = "tokenizer.ggml.tokens"
	ggufKeyTokenScores     = "tokenizer.ggml.scores"
	ggufKeyTokenMerges     = "tokenizer.ggml.merges"
)

// ggufArchitectureSet adalah himpunan arsitektur GGUF yang didukung subset
// awal TASK_14. Setiap entri memetakan nama arsitektur GGUF ke deskriptor
// GoTorch dan algoritme tokenizer default.
var ggufArchitectureSet = map[string]ggufArchInfo{
	"llama": {
		descriptorID:      "decoder-only",
		descriptorVersion: 1,
		kind:              "decoder-only",
		format:            ModelFormatGGUF,
		norm:              "rms",
		feedForward:       "swiglu",
		position:          "rope",
		tokenizer:         "bpe",
		lmHead:            true,
		tiedWeights:       false,
	},
	"mistral": {
		descriptorID:      "decoder-only",
		descriptorVersion: 1,
		kind:              "decoder-only",
		format:            ModelFormatGGUF,
		norm:              "rms",
		feedForward:       "swiglu",
		position:          "rope",
		tokenizer:         "bpe",
		lmHead:            true,
		tiedWeights:       false,
	},
	"qwen2": {
		descriptorID:      "decoder-only",
		descriptorVersion: 1,
		kind:              "decoder-only",
		format:            ModelFormatGGUF,
		norm:              "rms",
		feedForward:       "swiglu",
		position:          "rope",
		tokenizer:         "bpe",
		lmHead:            true,
		tiedWeights:       false,
		attentionBias:     true,
	},
}

// ggufArchInfo menyimpan pemetaan arsitektur GGUF ke ModelDescriptor.
type ggufArchInfo struct {
	descriptorID      string
	descriptorVersion int
	kind              string
	format            ModelFormat
	norm              string
	feedForward       string
	position          string
	tokenizer         string
	lmHead            bool
	tiedWeights       bool
	// attentionBias menyatakan file arsitektur ini membawa bias q/k/v
	// (Qwen2); arsitektur lain bias-free.
	attentionBias bool
}

// zeroRandSource adalah sumber rand splitmix64 ber(counter) untuk
// konstruksi model GGUF: tarikan murah tanpa logika rejection ziggurat
// pada undian konstan. Nilai-nilai ini tidak pernah bertahan ke
// inference karena seluruh parameter ditimpa dari berkas dan
// kelengkapannya diverifikasi.
type zeroRandSource struct {
	state uint64
}

func (s *zeroRandSource) Int63() int64 {
	s.state += 0x9E3779B97F4A7C15
	z := s.state
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
	z = (z ^ (z >> 27)) * 0x94D049BB133111EB
	return int64((z ^ (z >> 31)) >> 1)
}

func (s *zeroRandSource) Uint64() uint64 { return uint64(s.Int63())<<1 | 1 }

func (s *zeroRandSource) Seed(seed int64) { s.state = uint64(seed) }

// GGUFModelLoader membangun LoadedModel dari ModelArtifact GGUF. Loader
// memvalidasi metadata, dimensi, dan tipe tensor sebelum alokasi model.
type GGUFModelLoader struct {
	artifact *ModelArtifact
	file     *interop.GGUFFile
	options  LoadOptions
}

// LoadGGUFModelReadOnly membuka file GGUF melalui storage read-only (mmap bila
// diminta/tersedia, fallback ReaderAt file) lalu memuat model. Kepemilikan
// storage/residency dilekatkan ke LoadedModel dan dilepas saat Close.
// Dengan tracer terpasang, span model.load fungsi ini membungkus parse
// berkas, dan GGUFModelLoader.Load mencatat sub-span model.load untuk
// pembangunan/bind model di dalamnya.
func LoadGGUFModelReadOnly(ctx context.Context, artifact *ModelArtifact, path string, limits interop.GGUFLimits, opts LoadOptions, preferMmap bool) (result LoadedModel, err error) {
	if opts.Tracer != nil {
		var span *observability.Span
		ctx, span = opts.Tracer.Start(ctx, observability.StageModelLoad)
		defer func() { span.End(err) }()
	}
	file, residency, err := interop.ParseGGUFFileReadOnly(ctx, path, limits, preferMmap)
	if err != nil {
		return nil, err
	}
	loader, err := NewGGUFModelLoader(artifact, file, opts)
	if err != nil {
		_ = file.Close()
		_ = residency.Close()
		return nil, err
	}
	loaded, err := loader.Load(ctx)
	if err != nil {
		_ = file.Close()
		_ = residency.Close()
		return nil, err
	}
	m, ok := loaded.(*ggufLoadedModel)
	if !ok {
		_ = loaded.Close(ctx)
		_ = file.Close()
		_ = residency.Close()
		return nil, fmt.Errorf("%w: unexpected GGUF loaded model type", errs.ErrInvalidState)
	}
	m.residency = residency
	return m, nil
}

// NewGGUFModelLoader membuat loader untuk artefak GGUF. Artefak harus sudah
// divalidasi dan berformat GGUF.
func NewGGUFModelLoader(artifact *ModelArtifact, file *interop.GGUFFile, opts LoadOptions) (*GGUFModelLoader, error) {
	if artifact == nil {
		return nil, fmt.Errorf("%w: nil model artifact", errs.ErrInvalidArgument)
	}
	if file == nil {
		return nil, fmt.Errorf("%w: nil GGUF file", errs.ErrInvalidArgument)
	}
	if artifact.Format != ModelFormatGGUF {
		return nil, fmt.Errorf("%w: artifact format %q is not GGUF", errs.ErrInvalidArgument, artifact.Format)
	}
	return &GGUFModelLoader{artifact: artifact, file: file, options: opts}, nil
}
