package nncompile

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// DecoderArchitectureSpec adalah deklarasi arsitektur decoder yang
// didukung kontrak lowering TASK_33 revisi ini: satu keluarga
// decoder-only terpilih (llama: RMSNorm, SwiGLU, RoPE rotate-half,
// GQA, causal). Nilai di luar himpunan ini ditolak oleh Validate
// sampai kontrak direvisi dengan bukti lowering-nya.
type DecoderArchitectureSpec struct {
	ModelType       string
	VocabularySize  int64
	HiddenDim       int64
	IntermediateDim int64
	Layers          int64
	QueryHeads      int64
	KVHeads         int64
	HeadDim         int64
	MaxSeqLen       int64
	RoPETheta       float64
	TieWeights      bool
	Norm            string
	FeedForward     string
	Position        string
}

// Validate memeriksa spesifikasi arsitektur terhadap kontrak revisi
// ini: dimensi positif dan konsisten, theta RoPE berhingga, dan hanya
// kombinasi llama/RMSNorm/SwiGLU/RoPE yang diterima.
func (a DecoderArchitectureSpec) Validate() error {
	if a.ModelType == "" {
		return fmt.Errorf("%w: decoder architecture model_type is required", errs.ErrInvalidArgument)
	}
	if a.ModelType != "llama" {
		return fmt.Errorf("%w: decoder lowering contract supports llama only in this revision, got %q", errs.ErrUnsupportedOperation, a.ModelType)
	}
	dims := []struct {
		name  string
		value int64
	}{
		{"vocabulary_size", a.VocabularySize},
		{"hidden_dim", a.HiddenDim},
		{"intermediate_dim", a.IntermediateDim},
		{"layers", a.Layers},
		{"query_heads", a.QueryHeads},
		{"kv_heads", a.KVHeads},
		{"head_dim", a.HeadDim},
		{"max_seq_len", a.MaxSeqLen},
	}
	for _, dim := range dims {
		if dim.value <= 0 {
			return fmt.Errorf("%w: decoder architecture %s must be positive", errs.ErrInvalidArgument, dim.name)
		}
	}
	// Batas atas rekayasa: dimensi tak terbatas membuat
	// ExpectedParameterShapes/LowerInputs membangun map/slice sebesar
	// jumlah layer sebelum pemeriksaan bentuk apa pun dapat gagal.
	// Batas ini jauh di atas model nyata mana pun saat ini.
	const (
		maxDecoderLayers     = 4096
		maxDecoderVocabulary = 1 << 24
		maxDecoderHiddenDim  = 1 << 20
		maxDecoderHeads      = 1 << 15
		maxDecoderHeadDim    = 1 << 16
		maxDecoderSeqLen     = 1 << 24
	)
	dimCaps := []struct {
		name  string
		value int64
		cap   int64
	}{
		{"layers", a.Layers, maxDecoderLayers},
		{"vocabulary_size", a.VocabularySize, maxDecoderVocabulary},
		{"hidden_dim", a.HiddenDim, maxDecoderHiddenDim},
		{"intermediate_dim", a.IntermediateDim, maxDecoderHiddenDim},
		{"query_heads", a.QueryHeads, maxDecoderHeads},
		{"kv_heads", a.KVHeads, maxDecoderHeads},
		{"head_dim", a.HeadDim, maxDecoderHeadDim},
		{"max_seq_len", a.MaxSeqLen, maxDecoderSeqLen},
	}
	for _, dim := range dimCaps {
		if dim.value > dim.cap {
			return fmt.Errorf("%w: decoder architecture %s %d exceeds limit %d", errs.ErrInvalidArgument, dim.name, dim.value, dim.cap)
		}
	}
	if a.HiddenDim/a.HeadDim != a.QueryHeads || a.HiddenDim%a.HeadDim != 0 {
		return fmt.Errorf("%w: decoder architecture hidden_dim %d must equal query_heads*head_dim (%d*%d)", errs.ErrInvalidArgument, a.HiddenDim, a.QueryHeads, a.HeadDim)
	}
	if a.KVHeads > a.QueryHeads || a.QueryHeads%a.KVHeads != 0 {
		return fmt.Errorf("%w: decoder architecture kv_heads %d must divide query_heads %d", errs.ErrInvalidArgument, a.KVHeads, a.QueryHeads)
	}
	if a.HeadDim%2 != 0 {
		return fmt.Errorf("%w: decoder architecture head_dim %d must be even for RoPE pairing", errs.ErrInvalidArgument, a.HeadDim)
	}
	if math.IsNaN(a.RoPETheta) || math.IsInf(a.RoPETheta, 0) || a.RoPETheta <= 0 {
		return fmt.Errorf("%w: decoder architecture rope_theta must be positive and finite", errs.ErrInvalidArgument)
	}
	if a.Norm != "rms" {
		return fmt.Errorf("%w: decoder lowering contract supports rms norm only in this revision, got %q", errs.ErrUnsupportedOperation, a.Norm)
	}
	if a.FeedForward != "swiglu" {
		return fmt.Errorf("%w: decoder lowering contract supports swiglu feed-forward only in this revision, got %q", errs.ErrUnsupportedOperation, a.FeedForward)
	}
	if a.Position != "rope" {
		return fmt.Errorf("%w: decoder lowering contract supports rope position only in this revision, got %q", errs.ErrUnsupportedOperation, a.Position)
	}
	return nil
}

// DecoderSpecialization adalah kunci spesialisasi bentuk statis satu
// graph decoder: batch, jumlah token baru, dan panjang kunci total
// (termasuk cache). Graph compiler terspesialisasi per nilai ini;
// bentuk berbeda membutuhkan kontrak dan lowering baru, bukan
// re-spesialisasi diam-diam pada builder yang sama.
//
// KVCapacity (ADR-0022): nol berarti jalur exact lama — input KV graph
// membawa tepat KVLength-SeqLen kunci tercache dan masker kausal di-bake
// sebagai konstanta graph, sehingga panjang KV yang berubah memerlukan
// kompilasi spesialisasi baru. Nilai positif (> nol, hanya pada decode)
// mengaktifkan bentuk statis terbucket: input KV graph membawa
// KVCapacity kunci terpadu (left-aligned: kunci valid di depan, sisa
// nol), masker atensi lengkap (kausal + padding internal) menjadi input
// pemanggilan, dan graph yang sama dipakai ulang untuk semua panjang
// sejati KVLength yang muat dalam kapasitas bucket yang sama. KVLength
// tetap panjang sejati (tanpa padding) dan tidak pernah melebihi
// MaxSeqLen; KVCapacity adalah alokasi padding dan boleh mencapai
// bucketBound(MaxSeqLen).
type DecoderSpecialization struct {
	Batch          int64
	SeqLen         int64
	KVLength       int64
	DType          dtype.DType
	HasPaddingMask bool
	// KVCapacity adalah kapasitas terpadu (padded) dari input KV graph
	// pada jalur terbucket; nol berarti jalur exact. Lihat doc tipe.
	KVCapacity int64
}

// decoderKVBucketBound mengembalikan kapasitas bucket maksimum yang
// diizinkan untuk maxSeqLen: pow2 terkecil >= maxSeqLen, minimum 16,
// dengan penjaga overflow.
func decoderKVBucketBound(maxSeqLen int64) int64 {
	bound := int64(16)
	for bound < maxSeqLen {
		if bound > (1<<63-1)/2 {
			return bound
		}
		bound *= 2
	}
	return bound
}

// decoderKVBucket mengembalikan kapasitas bucket untuk panjang sejati
// newLength: pow2 terkecil >= newLength, minimum 16. Hasil tidak pernah
// melebihi decoderKVBucketBound(maxSeqLen) bila newLength <= maxSeqLen.
func decoderKVBucket(newLength int64) int64 {
	capacity := int64(16)
	for capacity < newLength {
		if capacity > (1<<63-1)/2 {
			return capacity
		}
		capacity *= 2
	}
	return capacity
}

// CachedLength mengembalikan panjang dimensi input KV graph: kapasitas
// bucket pada jalur terbucket, atau panjang cache sejati pada jalur exact.
func (s DecoderSpecialization) CachedLength() int64 {
	if s.KVCapacity > 0 {
		return s.KVCapacity
	}
	return s.KVLength - s.SeqLen
}

// GraphKeyLength mengembalikan total kunci pada graph setelah concat
// cache dengan proyeksi baru (dimensi seq dari output KV graph).
func (s DecoderSpecialization) GraphKeyLength() int64 {
	return s.CachedLength() + s.SeqLen
}

// Validate memeriksa spesialisasi terhadap arsitektur: bentuk positif,
// panjang kunci di antara panjang token baru dan batas konteks, dan
// dtype hitung float32/float64.
func (s DecoderSpecialization) Validate(arch DecoderArchitectureSpec) error {
	if err := arch.Validate(); err != nil {
		return err
	}
	if s.Batch <= 0 {
		return fmt.Errorf("%w: decoder specialization batch must be positive", errs.ErrInvalidArgument)
	}
	if s.SeqLen <= 0 {
		return fmt.Errorf("%w: decoder specialization seq_len must be positive", errs.ErrInvalidArgument)
	}
	if s.KVLength < s.SeqLen {
		return fmt.Errorf("%w: decoder specialization kv_length %d is smaller than seq_len %d", errs.ErrInvalidArgument, s.KVLength, s.SeqLen)
	}
	if s.SeqLen > arch.MaxSeqLen || s.KVLength > arch.MaxSeqLen {
		return fmt.Errorf("%w: decoder specialization seq_len/kv_length outside max_seq_len %d", errs.ErrInvalidArgument, arch.MaxSeqLen)
	}
	if s.KVCapacity < 0 {
		return fmt.Errorf("%w: decoder specialization kv_capacity %d must not be negative", errs.ErrInvalidArgument, s.KVCapacity)
	}
	if s.KVCapacity > 0 {
		if !s.IsDecode() {
			return fmt.Errorf("%w: decoder specialization kv_capacity requires a decode step (kv_length > seq_len)", errs.ErrInvalidArgument)
		}
		if s.HasPaddingMask {
			return fmt.Errorf("%w: decoder specialization kv_capacity (bucketed) does not combine with a padding mask input; the bucketed attention mask is already complete", errs.ErrInvalidArgument)
		}
		if s.KVCapacity < s.KVLength-s.SeqLen {
			return fmt.Errorf("%w: decoder specialization kv_capacity %d is smaller than cached length %d", errs.ErrInvalidArgument, s.KVCapacity, s.KVLength-s.SeqLen)
		}
		if bound := decoderKVBucketBound(arch.MaxSeqLen); s.KVCapacity > bound {
			return fmt.Errorf("%w: decoder specialization kv_capacity %d exceeds bucket bound %d for max_seq_len %d", errs.ErrInvalidArgument, s.KVCapacity, bound, arch.MaxSeqLen)
		}
	}
	if s.DType != dtype.Float32 && s.DType != dtype.Float64 {
		return fmt.Errorf("%w: decoder specialization dtype %s, supported float32/float64 only", errs.ErrUnsupportedDType, s.DType)
	}
	return nil
}

// IsDecode melaporkan spesialisasi langkah decode inkremental (ada
// kunci tercache sebelum token baru) sebagai lawan prefill penuh.
func (s DecoderSpecialization) IsDecode() bool { return s.KVLength > s.SeqLen }

// Key mengembalikan identitas spesialisasi yang deterministik untuk
// cache kompilasi pemanggil dan pesan diagnostik. Pada jalur exact
// komponen kv adalah KVLength sejati. Pada jalur terbucket komponen kv
// adalah GraphKeyLength (capacity+seq): identitas tersebut adalah
// identitas GRAPH yang terkompilasi, sehingga semua panjang sejati yang
// muat dalam bucket yang sama berbagi satu entri cache (ADR-0022).
func (s DecoderSpecialization) Key() string {
	kvComponent := s.KVLength
	if s.KVCapacity > 0 {
		kvComponent = s.GraphKeyLength()
	}
	key := fmt.Sprintf("batch=%d seq=%d kv=%d dtype=%s mask=%t", s.Batch, s.SeqLen, kvComponent, s.DType, s.HasPaddingMask)
	if s.KVCapacity > 0 {
		key += fmt.Sprintf(" cap=%d", s.KVCapacity)
	}
	return key
}

// DecoderTensorRole mengklasifikasikan peran satu nilai graph decoder
// menurut waktu penyediaannya: input pemanggilan (invocation), konstanta
// waktu kompilasi, atau output. Kontrak revisi ini menetapkan:
//   - invocation: tokens (int64), padding_mask opsional (aditif),
//     rope_cosine/rope_sine (irisan tabel untuk token baru), parameter
//     seeded, kv_key/kv_value hanya pada decode, serta attention_mask
//     lengkap pada jalur terbucket (KVCapacity > 0, ADR-0022) yang
//     menggantikan masker kausal bake-in;
//   - compile-time: masker kausal (diturunkan dari bentuk spesialisasi,
//     hanya jalur exact) dan bobot bebas lain yang dihasilkan lowering
//     T33.2;
//   - output: logits.
type DecoderTensorRole string

const (
	DecoderRoleTokens        DecoderTensorRole = "tokens"
	DecoderRolePaddingMask   DecoderTensorRole = "padding_mask"
	DecoderRoleAttentionMask DecoderTensorRole = "attention_mask"
	DecoderRoleRopeCosine    DecoderTensorRole = "rope_cosine"
	DecoderRoleRopeSine      DecoderTensorRole = "rope_sine"
	DecoderRoleParameter     DecoderTensorRole = "parameter"
	DecoderRoleKVKey         DecoderTensorRole = "kv_key"
	DecoderRoleKVValue       DecoderTensorRole = "kv_value"
	DecoderRoleLogits        DecoderTensorRole = "logits"
)

// DecoderTensorRoles mengembalikan daftar peran tensor kontrak dalam
// urutan deklarasi untuk dokumentasi dan pemeriksaan pemanggil.
func DecoderTensorRoles() []DecoderTensorRole {
	return []DecoderTensorRole{
		DecoderRoleTokens,
		DecoderRolePaddingMask,
		DecoderRoleAttentionMask,
		DecoderRoleRopeCosine,
		DecoderRoleRopeSine,
		DecoderRoleParameter,
		DecoderRoleKVKey,
		DecoderRoleKVValue,
		DecoderRoleLogits,
	}
}

// DecoderLoweringContract adalah kontrak lowering satu graph decoder:
// arsitektur terpilih plus spesialisasi bentuk statisnya.
type DecoderLoweringContract struct {
	Architecture   DecoderArchitectureSpec
	Specialization DecoderSpecialization
}

// Validate memeriksa kontrak secara utuh sebelum nilai graph apa pun dibuat.
func (c DecoderLoweringContract) Validate() error {
	if err := c.Architecture.Validate(); err != nil {
		return err
	}
	return c.Specialization.Validate(c.Architecture)
}

func checkedDecoderMul(a int64, b int64) (int64, error) {
	if a < 0 || b < 0 {
		return 0, fmt.Errorf("%w: negative decoder dimension term", errs.ErrInvalidArgument)
	}
	if a > 0 && b > (1<<63-1)/a {
		return 0, fmt.Errorf("%w: decoder dimension term overflows", errs.ErrShapeOverflow)
	}
	return a * b, nil
}

// ExpectedParameterShapes mengembalikan bentuk yang diharapkan untuk
// setiap parameter logis model menurut kontrak arsitektur. Nama logis
// mengikuti `transformer.DecoderOnlyModel.ParameterNameMap`; pada mode
// tied tidak ada entri lm_head.weight tersendiri karena head memakai
// parameter embedding yang sama.
func (c DecoderLoweringContract) ExpectedParameterShapes() (map[string][]int64, error) {
	if err := c.Validate(); err != nil {
		return nil, err
	}
	arch := c.Architecture
	queryDim, err := checkedDecoderMul(arch.QueryHeads, arch.HeadDim)
	if err != nil {
		return nil, err
	}
	kvDim, err := checkedDecoderMul(arch.KVHeads, arch.HeadDim)
	if err != nil {
		return nil, err
	}
	shapes := map[string][]int64{
		"embedding.weight":  {arch.VocabularySize, arch.HiddenDim},
		"final_norm.weight": {arch.HiddenDim},
	}
	for layer := int64(0); layer < arch.Layers; layer++ {
		prefix := fmt.Sprintf("layers.%d.", layer)
		shapes[prefix+"attention.query.weight"] = []int64{queryDim, arch.HiddenDim}
		shapes[prefix+"attention.key.weight"] = []int64{kvDim, arch.HiddenDim}
		shapes[prefix+"attention.value.weight"] = []int64{kvDim, arch.HiddenDim}
		shapes[prefix+"attention.output.weight"] = []int64{arch.HiddenDim, queryDim}
		shapes[prefix+"norm1.weight"] = []int64{arch.HiddenDim}
		shapes[prefix+"norm2.weight"] = []int64{arch.HiddenDim}
		shapes[prefix+"feed_forward.gate.weight"] = []int64{arch.IntermediateDim, arch.HiddenDim}
		shapes[prefix+"feed_forward.up.weight"] = []int64{arch.IntermediateDim, arch.HiddenDim}
		shapes[prefix+"feed_forward.down.weight"] = []int64{arch.HiddenDim, arch.IntermediateDim}
	}
	if !arch.TieWeights {
		shapes["lm_head.weight"] = []int64{arch.VocabularySize, arch.HiddenDim}
	}
	return shapes, nil
}

// DecoderGraphInputs adalah nilai-nilai graph yang dibuat LowerInputs
// untuk satu kontrak. Urutan pembuatan deterministik: tokens, rope
// cosine/sine, padding mask (bila diminta), KV per layer (decode
// saja), lalu parameter dalam urutan nama logis terurut.
type DecoderGraphInputs struct {
	Tokens      *compiler.Value
	PaddingMask *compiler.Value
	// AttentionMask adalah masker atensi lengkap (aditif) pada jalur
	// terbucket: permukaannya [batch, 1, seq, GraphKeyLength] dan nilainya
	// per langkah disediakan pemanggil sesi (kausal + kunci padding
	// internal). Nil pada jalur exact.
	AttentionMask *compiler.Value
	RopeCosine    *compiler.Value
	RopeSine      *compiler.Value
	Parameters    map[string]*compiler.Value
	KVKeys        []*compiler.Value
	KVValues      []*compiler.Value
}
