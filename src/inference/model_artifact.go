// Package inference menyediakan runtime model untuk artefak terkuantisasi
// (GGUF dan ONNX terbatas) dalam TASK_14. File ini mendefinisikan kontrak
// model terpadu yang dipakai T14.1–T14.6: artefak, deskriptor, manifest,
// model yang sudah dimuat, dan sesi inferensi.
//
// Kontrak ini sengaja terpisah dari paket interop (parser kontainer) dan
// paket transformer (konstruksi nn). Parser mengembalikan ModelArtifact;
// deskriptor memetakan metadata ke arsitektur GoTorch; loader menghasilkan
// LoadedModel yang dibungkus ModelSession untuk inferensi.
package inference

import (
	"context"
	"fmt"
	"strings"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/errs"
)

// ModelFormat mengidentifikasi format kontainer artefak model.
type ModelFormat int

const (
	// ModelFormatUnknown adalah format yang belum diketahui atau ditolak.
	ModelFormatUnknown ModelFormat = iota
	// ModelFormatGGUF adalah kontainer GGUF versi 2/3 dengan tensor GGML.
	ModelFormatGGUF
	// ModelFormatONNX adalah kontainer ONNX IR 7..10 dengan subgraf yang didukung.
	ModelFormatONNX
	// ModelFormatSafetensors adalah kontainer Safetensors tunggal/sharded.
	ModelFormatSafetensors
	// ModelFormatNative adalah kontainer native GoTorch (GOTMODEL).
	ModelFormatNative
)

// String mengembalikan nama kanonik format model.
func (f ModelFormat) String() string {
	switch f {
	case ModelFormatUnknown:
		return "unknown"
	case ModelFormatGGUF:
		return "gguf"
	case ModelFormatONNX:
		return "onnx"
	case ModelFormatSafetensors:
		return "safetensors"
	case ModelFormatNative:
		return "native"
	default:
		return fmt.Sprintf("model_format(%d)", int(f))
	}
}

// valid mengembalikan true bila format termasuk daftar yang dapat diparsing.
func (f ModelFormat) valid() bool {
	switch f {
	case ModelFormatGGUF, ModelFormatONNX, ModelFormatSafetensors, ModelFormatNative:
		return true
	}
	return false
}

// ModelArtifact adalah representasi artefak model yang telah diverifikasi
// integrity-nya tetapi belum dikonstruksi sebagai model dieksekusi. Parser
// kontainer (GGUF, ONNX, Safetensors, native) mengembalikan ModelArtifact.
// Semua bidang merupakan salinan sehingga pemanggil tidak dapat mengubah
// state internal parser.
type ModelArtifact struct {
	// Format adalah format kontainer artefak.
	Format ModelFormat `json:"format"`
	// Path adalah jalur berkas atau direktori sumber artefak.
	Path string `json:"path"`
	// Revision adalah identitas revisi model (opsional, kosong bila tidak
	// dinyatakan oleh artefak atau manifest).
	Revision string `json:"revision,omitempty"`
	// Metadata adalah pasangan kunci-nilai mentah dari artefak, sudah
	// disalin dan divalidasi oleh parser.
	Metadata map[string]string `json:"metadata,omitempty"`
	// TensorInfos mendeskripsikan wilayah tensor yang tersedia dalam artefak.
	TensorInfos []TensorInfo `json:"tensor_infos,omitempty"`
	// Limits adalah batas sumber daya yang berlaku untuk artefak ini.
	Limits ModelLimits `json:"limits"`
}

// Clone mengembalikan salinan bebas alias dari artefak.
func (a *ModelArtifact) Clone() *ModelArtifact {
	if a == nil {
		return nil
	}
	cp := *a
	cp.Metadata = make(map[string]string, len(a.Metadata))
	for k, v := range a.Metadata {
		cp.Metadata[k] = v
	}
	cp.TensorInfos = append([]TensorInfo(nil), a.TensorInfos...)
	for i := range cp.TensorInfos {
		cp.TensorInfos[i] = cp.TensorInfos[i].clone()
	}
	return &cp
}

// Validate memeriksa artefak secara struktural tanpa membuka tensor payload.
func (a *ModelArtifact) Validate() error {
	if a == nil {
		return fmt.Errorf("%w: nil model artifact", errs.ErrInvalidArgument)
	}
	if !a.Format.valid() {
		return fmt.Errorf("%w: model format %q is not a supported parseable format", errs.ErrUnsupportedOperation, a.Format)
	}
	if strings.TrimSpace(a.Path) == "" {
		return fmt.Errorf("%w: model artifact path is required", errs.ErrInvalidArgument)
	}
	if err := a.Limits.Validate(); err != nil {
		return err
	}
	seen := make(map[string]struct{}, len(a.TensorInfos))
	for _, info := range a.TensorInfos {
		if _, dup := seen[info.Name]; dup {
			return fmt.Errorf("%w: duplicate tensor %q in artifact", errs.ErrInvalidSerialization, info.Name)
		}
		seen[info.Name] = struct{}{}
		if err := info.Validate(); err != nil {
			return fmt.Errorf("tensor %q: %w", info.Name, err)
		}
	}
	return nil
}

// TensorInfo mendeskripsikan satu wilayah tensor dalam artefak model.
type TensorInfo struct {
	Name       string  `json:"name"`
	DType      string  `json:"dtype"`      // nama kanonik dtype (mis. "F32", "Q4_0", "F16")
	Dimensions []int64 `json:"dimensions"` // dimensi logis tensor
	ByteSize   int64   `json:"byte_size"`  // ukuran byte payload terkompresi/terpaket
	Offset     int64   `json:"offset"`     // offset byte dalam sumber ( bila relevan)
	Alignment  uint32  `json:"alignment"`  // alignment byte, 0 bila tidak berlaku
	QuantType  string  `json:"quant_type"` // tipe kuantisasi ("none", "ggml_q4_0", "onnx_qdq_int8", dst)
}

// clone mengembalikan salinan TensorInfo.
func (t TensorInfo) clone() TensorInfo {
	t.Dimensions = append([]int64(nil), t.Dimensions...)
	return t
}

// Validate memeriksa deskriptor tensor.
func (t TensorInfo) Validate() error {
	if strings.TrimSpace(t.Name) == "" {
		return fmt.Errorf("%w: tensor name is required", errs.ErrInvalidArgument)
	}
	if strings.TrimSpace(t.DType) == "" {
		return fmt.Errorf("%w: tensor %q dtype is required", errs.ErrInvalidArgument, t.Name)
	}
	if t.ByteSize < 0 {
		return fmt.Errorf("%w: tensor %q byte size is negative", errs.ErrInvalidArgument, t.Name)
	}
	if t.Offset < 0 {
		return fmt.Errorf("%w: tensor %q offset is negative", errs.ErrInvalidArgument, t.Name)
	}
	return nil
}

// ModelDescriptor adalah deskripsi terversi arsitektur model, tipe tensor,
// kuantisasi, tokenizer, dan konteks. Deskriptor adalah metadata deklaratif;
// konstruksi model tetap melalui validasi ModelConfig penuh sebelum alokasi.
type ModelDescriptor struct {
	// ID adalah identifikasi kanonik arsitektur (mis. "llama", "decoder-only").
	ID string `json:"id"`
	// Version adalah versi skema deskriptor.
	Version int `json:"version"`
	// Kind adalah jenis arsitektur: decoder-only, encoder, encoder-decoder.
	Kind string `json:"kind"`
	// Format adalah format kontainer yang diharapkan deskriptor ini.
	Format ModelFormat `json:"format"`
	// QuantType adalah tipe kuantisasi default tensor model ("none" bila
	// tidak ada kuantisasi).
	QuantType string `json:"quant_type"`
	// DType adalah dtype komputasi target (Float32/Float64).
	DType string `json:"dtype"`
	// VocabularySize adalah ukuran kosakata model.
	VocabularySize int64 `json:"vocabulary_size"`
	// HiddenSize adalah dimensi hidden model.
	HiddenSize int64 `json:"hidden_size"`
	// Layers adalah jumlah lapisan model.
	Layers int64 `json:"layers"`
	// QueryHeads adalah jumlah query attention heads.
	QueryHeads int64 `json:"query_heads"`
	// KeyValueHeads adalah jumlah KV heads (0 = MHA, sama dengan QueryHeads).
	KeyValueHeads int64 `json:"key_value_heads"`
	// MaxPositionEmbeddings adalah batas konteks posisi model.
	MaxPositionEmbeddings int64 `json:"max_position_embeddings"`
	// RoPETheta adalah parameter RoPE (0 = default).
	RoPETheta float64 `json:"rope_theta"`
	// TokenizerAlgorithm adalah algoritme tokenizer yang diharapkan.
	TokenizerAlgorithm string `json:"tokenizer_algorithm,omitempty"`
	// TokenizerAssets adalah nama aset tokenizer yang diharapkan.
	TokenizerAssets []string `json:"tokenizer_assets,omitempty"`
	// ContextLimit adalah batas token konteks yang berlaku.
	ContextLimit int64 `json:"context_limit"`
	// SupportedTasks adalah daftar tugas inferensi yang didukung.
	SupportedTasks []string `json:"supported_tasks,omitempty"`
}

// Validate memeriksa deskriptor model.
func (d *ModelDescriptor) Validate() error {
	if d == nil {
		return fmt.Errorf("%w: nil model descriptor", errs.ErrInvalidArgument)
	}
	if strings.TrimSpace(d.ID) == "" {
		return fmt.Errorf("%w: model descriptor id is required", errs.ErrInvalidArgument)
	}
	if d.Version < 1 {
		return fmt.Errorf("%w: model descriptor %q version %d must be >= 1", errs.ErrInvalidArgument, d.ID, d.Version)
	}
	switch d.Kind {
	case "decoder-only", "encoder", "encoder-decoder":
	default:
		return fmt.Errorf("%w: model descriptor %q has unknown kind %q", errs.ErrInvalidArgument, d.ID, d.Kind)
	}
	if !d.Format.valid() {
		return fmt.Errorf("%w: model descriptor %q has invalid format %q", errs.ErrInvalidArgument, d.ID, d.Format)
	}
	if d.VocabularySize <= 0 {
		return fmt.Errorf("%w: model descriptor %q vocabulary size must be positive", errs.ErrInvalidArgument, d.ID)
	}
	if d.HiddenSize <= 0 {
		return fmt.Errorf("%w: model descriptor %q hidden size must be positive", errs.ErrInvalidArgument, d.ID)
	}
	if d.Layers <= 0 {
		return fmt.Errorf("%w: model descriptor %q layers must be positive", errs.ErrInvalidArgument, d.ID)
	}
	if d.QueryHeads <= 0 {
		return fmt.Errorf("%w: model descriptor %q query heads must be positive", errs.ErrInvalidArgument, d.ID)
	}
	if d.KeyValueHeads < 0 {
		return fmt.Errorf("%w: model descriptor %q key-value heads must not be negative", errs.ErrInvalidArgument, d.ID)
	}
	if d.KeyValueHeads > 0 && d.QueryHeads%d.KeyValueHeads != 0 {
		return fmt.Errorf("%w: model descriptor %q key-value heads %d must divide query heads %d", errs.ErrInvalidArgument, d.ID, d.KeyValueHeads, d.QueryHeads)
	}
	if d.MaxPositionEmbeddings <= 0 {
		return fmt.Errorf("%w: model descriptor %q max position embeddings must be positive", errs.ErrInvalidArgument, d.ID)
	}
	return nil
}

// Clone mengembalikan salinan bebas alias dari deskriptor.
func (d *ModelDescriptor) Clone() *ModelDescriptor {
	if d == nil {
		return nil
	}
	cp := *d
	cp.TokenizerAssets = append([]string(nil), d.TokenizerAssets...)
	cp.SupportedTasks = append([]string(nil), d.SupportedTasks...)
	return &cp
}

// ModelManifest adalah manifest muatan model yang tervalidasi: arsitektur,
// revisi, aset tokenizer, shard bobot, dan mode inferensi yang didukung.
type ModelManifest struct {
	Architecture        string            `json:"architecture"`
	DescriptorID        string            `json:"descriptor_id"`
	DescriptorVersion   int               `json:"descriptor_version"`
	Revision            string            `json:"revision,omitempty"`
	TokenizerAssets     []string          `json:"tokenizer_assets,omitempty"`
	VocabularyDigest    string            `json:"vocabulary_digest,omitempty"`
	WeightSources       []string          `json:"weight_sources,omitempty"`
	SourceDType         string            `json:"source_dtype"`
	LoadDType           string            `json:"load_dtype"`
	TiedWeights         bool              `json:"tied_weights"`
	InferenceModes      []string          `json:"inference_modes"`
	SupportedOperations []string          `json:"supported_operations,omitempty"`
	Checksums           map[string]string `json:"checksums,omitempty"`
}

// Validate memeriksa kelengkapan dan keunikan manifest.
func (m *ModelManifest) Validate() error {
	if m == nil {
		return fmt.Errorf("%w: nil model manifest", errs.ErrInvalidArgument)
	}
	if strings.TrimSpace(m.Architecture) == "" {
		return fmt.Errorf("%w: model manifest architecture is required", errs.ErrInvalidArgument)
	}
	if strings.TrimSpace(m.DescriptorID) == "" {
		return fmt.Errorf("%w: model manifest descriptor id is required", errs.ErrInvalidArgument)
	}
	if m.DescriptorVersion < 1 {
		return fmt.Errorf("%w: model manifest descriptor version must be >= 1", errs.ErrInvalidArgument)
	}
	if len(m.InferenceModes) == 0 {
		return fmt.Errorf("%w: model manifest must declare at least one inference mode", errs.ErrInvalidArgument)
	}
	seen := make(map[string]struct{}, len(m.InferenceModes))
	for _, mode := range m.InferenceModes {
		if _, dup := seen[mode]; dup {
			return fmt.Errorf("%w: duplicate inference mode %q", errs.ErrInvalidSerialization, mode)
		}
		seen[mode] = struct{}{}
	}
	seenOps := make(map[string]struct{}, len(m.SupportedOperations))
	for _, op := range m.SupportedOperations {
		if _, dup := seenOps[op]; dup {
			return fmt.Errorf("%w: duplicate supported operation %q", errs.ErrInvalidSerialization, op)
		}
		seenOps[op] = struct{}{}
	}
	if len(m.Checksums) > 0 {
		for name, digest := range m.Checksums {
			if strings.TrimSpace(name) == "" || strings.TrimSpace(digest) == "" {
				return fmt.Errorf("%w: model manifest checksum entry must have non-empty name and digest", errs.ErrInvalidArgument)
			}
		}
	}
	return nil
}

// Clone mengembalikan salinan bebas alias dari manifest.
func (m *ModelManifest) Clone() *ModelManifest {
	if m == nil {
		return nil
	}
	cp := *m
	cp.TokenizerAssets = append([]string(nil), m.TokenizerAssets...)
	cp.WeightSources = append([]string(nil), m.WeightSources...)
	cp.InferenceModes = append([]string(nil), m.InferenceModes...)
	cp.SupportedOperations = append([]string(nil), m.SupportedOperations...)
	if m.Checksums != nil {
		cp.Checksums = make(map[string]string, len(m.Checksums))
		for k, v := range m.Checksums {
			cp.Checksums[k] = v
		}
	}
	return &cp
}

// LoadedModel adalah model yang sudah dibangun dan siap dieksekusi. Model
// menahan referensi ke bobot, tokenizer, dan sumber daya mapping. Close
// melepaskan semua sumber daya secara deterministik.
type LoadedModel interface {
	// Descriptor mengembalikan deskriptor model yang digunakan konstruksi.
	Descriptor() *ModelDescriptor
	// Manifest mengembalikan manifest muatan model.
	Manifest() *ModelManifest
	// Tokenizer mengembalikan tokenizer yang terikat pada model ini, atau nil
	// bila model tidak menyertakan tokenizer.
	Tokenizer() data.Tokenizer
	// Forward menjalankan forward model pada input token [batch, time].
	Forward(ctx context.Context, inputIDs []int64, cache any) (logits any, newCache any, err error)
	// Close melepaskan model dan semua sumber daya yang dimilikinya. Idempotent.
	Close(ctx context.Context) error
}

// SessionTrackedModel adalah LoadedModel opsional yang melacak sesi aktif.
// Implementasi dapat menolak unload saat sesi aktif dan dapat memangkas cache
// idle saat sesi dilepas.
type SessionTrackedModel interface {
	AcquireSession() error
	ReleaseSession() error
	TrimIdleCache()
}
