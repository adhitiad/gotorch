package nncompile

import (
	"fmt"
	"math"
	"sort"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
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
type DecoderSpecialization struct {
	Batch          int64
	SeqLen         int64
	KVLength       int64
	DType          dtype.DType
	HasPaddingMask bool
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
	if s.DType != dtype.Float32 && s.DType != dtype.Float64 {
		return fmt.Errorf("%w: decoder specialization dtype %s, supported float32/float64 only", errs.ErrUnsupportedDType, s.DType)
	}
	return nil
}

// IsDecode melaporkan spesialisasi langkah decode inkremental (ada
// kunci tercache sebelum token baru) sebagai lawan prefill penuh.
func (s DecoderSpecialization) IsDecode() bool { return s.KVLength > s.SeqLen }

// Key mengembalikan identitas spesialisasi yang deterministik untuk
// cache kompilasi pemanggil dan pesan diagnostik.
func (s DecoderSpecialization) Key() string {
	return fmt.Sprintf("batch=%d seq=%d kv=%d dtype=%s mask=%t", s.Batch, s.SeqLen, s.KVLength, s.DType, s.HasPaddingMask)
}

// DecoderTensorRole mengklasifikasikan peran satu nilai graph decoder
// menurut waktu penyediaannya: input pemanggilan (invocation), konstanta
// waktu kompilasi, atau output. Kontrak revisi ini menetapkan:
//   - invocation: tokens (int64), padding_mask opsional (aditif),
//     rope_cosine/rope_sine (irisan tabel untuk token baru), parameter
//     seeded, serta kv_key/kv_value hanya pada decode;
//   - compile-time: masker kausal (diturunkan dari bentuk spesialisasi)
//     dan bobot bebas lain yang dihasilkan lowering T33.2;
//   - output: logits.
type DecoderTensorRole string

const (
	DecoderRoleTokens      DecoderTensorRole = "tokens"
	DecoderRolePaddingMask DecoderTensorRole = "padding_mask"
	DecoderRoleRopeCosine  DecoderTensorRole = "rope_cosine"
	DecoderRoleRopeSine    DecoderTensorRole = "rope_sine"
	DecoderRoleParameter   DecoderTensorRole = "parameter"
	DecoderRoleKVKey       DecoderTensorRole = "kv_key"
	DecoderRoleKVValue     DecoderTensorRole = "kv_value"
	DecoderRoleLogits      DecoderTensorRole = "logits"
)

// DecoderTensorRoles mengembalikan daftar peran tensor kontrak dalam
// urutan deklarasi untuk dokumentasi dan pemeriksaan pemanggil.
func DecoderTensorRoles() []DecoderTensorRole {
	return []DecoderTensorRole{
		DecoderRoleTokens,
		DecoderRolePaddingMask,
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
	RopeCosine  *compiler.Value
	RopeSine    *compiler.Value
	Parameters  map[string]*compiler.Value
	KVKeys      []*compiler.Value
	KVValues    []*compiler.Value
}

// LowerInputs memvalidasi kontrak dan seluruh himpunan parameter
// terlebih dahulu, dan hanya kemudian membuat nilai graph pada builder.
// Kegagalan validasi tidak menambahkan nilai apa pun ke builder dan
// mengembalikan IO nil, sehingga tidak ada executable parsial yang
// pernah diterbitkan dari panggilan yang gagal ini. Parameter wajib
// ber-mode seeded (ParameterInput): kontrak ini menolak mode konstanta
// untuk model penuh karena snapshot konstanta mengembungkan graph
// (lihat audit T33.0). Token ID masuk sebagai IndexInput int64.
func (c DecoderLoweringContract) LowerInputs(b *Builder, params map[string]*nn.Parameter) (*DecoderGraphInputs, error) {
	if b == nil {
		return nil, fmt.Errorf("%w: nil nncompile builder", errs.ErrInvalidArgument)
	}
	if b.err != nil {
		return nil, b.err
	}
	if err := c.Validate(); err != nil {
		return nil, err
	}
	if params == nil {
		return nil, fmt.Errorf("%w: decoder parameters are required", errs.ErrInvalidArgument)
	}
	expectedShapes, err := c.ExpectedParameterShapes()
	if err != nil {
		return nil, err
	}
	expectedNames := make([]string, 0, len(expectedShapes))
	for name := range expectedShapes {
		expectedNames = append(expectedNames, name)
	}
	sort.Strings(expectedNames)
	for _, name := range expectedNames {
		param, ok := params[name]
		if !ok {
			return nil, fmt.Errorf("%w: missing decoder parameter %q", errs.ErrInvalidArgument, name)
		}
		if param == nil {
			return nil, fmt.Errorf("%w: decoder parameter %q is nil", errs.ErrInvalidArgument, name)
		}
		value := param.Value()
		if value == nil {
			return nil, fmt.Errorf("%w: decoder parameter %q is closed", errs.ErrInvalidState, name)
		}
		meta, err := value.Metadata()
		if err != nil {
			return nil, err
		}
		if meta.DType() != c.Specialization.DType {
			return nil, fmt.Errorf("%w: decoder parameter %q dtype %s, want %s", errs.ErrUnsupportedDType, name, meta.DType(), c.Specialization.DType)
		}
		if !equalInt64Slices(meta.Shape().Dims(), expectedShapes[name]) {
			return nil, fmt.Errorf("%w: decoder parameter %q shape %v, want %v", errs.ErrInvalidShape, name, meta.Shape().Dims(), expectedShapes[name])
		}
	}
	providedNames := make([]string, 0, len(params))
	for name := range params {
		providedNames = append(providedNames, name)
	}
	sort.Strings(providedNames)
	for _, name := range providedNames {
		if _, ok := expectedShapes[name]; !ok {
			return nil, fmt.Errorf("%w: unexpected decoder parameter %q", errs.ErrInvalidArgument, name)
		}
	}

	arch := c.Architecture
	spec := c.Specialization
	inputs := &DecoderGraphInputs{Parameters: make(map[string]*compiler.Value, len(expectedNames))}
	inputs.Tokens = b.IndexInput([]int64{spec.Batch, spec.SeqLen})
	if inputs.Tokens == nil {
		return nil, b.err
	}
	pairs := arch.HeadDim / 2
	inputs.RopeCosine = b.Input(spec.DType, []int64{spec.SeqLen, pairs})
	if inputs.RopeCosine == nil {
		return nil, b.err
	}
	inputs.RopeSine = b.Input(spec.DType, []int64{spec.SeqLen, pairs})
	if inputs.RopeSine == nil {
		return nil, b.err
	}
	if spec.HasPaddingMask {
		inputs.PaddingMask = b.Input(spec.DType, []int64{spec.Batch, 1, spec.SeqLen, spec.KVLength})
		if inputs.PaddingMask == nil {
			return nil, b.err
		}
	}
	if spec.IsDecode() {
		inputs.KVKeys = make([]*compiler.Value, 0, arch.Layers)
		inputs.KVValues = make([]*compiler.Value, 0, arch.Layers)
		// Input KV membawa hanya kunci/nilai yang sudah tercache
		// (panjang KVLength-SeqLen); proyeksi token baru digabung di
		// belakangnya di dalam graph pada lowering T33.3 sehingga
		// panjang totalnya mencapai KVLength.
		cachedLength := spec.KVLength - spec.SeqLen
		for layer := int64(0); layer < arch.Layers; layer++ {
			kvShape := []int64{spec.Batch, arch.KVHeads, cachedLength, arch.HeadDim}
			key := b.Input(spec.DType, kvShape)
			if key == nil {
				return nil, b.err
			}
			value := b.Input(spec.DType, kvShape)
			if value == nil {
				return nil, b.err
			}
			inputs.KVKeys = append(inputs.KVKeys, key)
			inputs.KVValues = append(inputs.KVValues, value)
		}
	}
	for _, name := range expectedNames {
		value := b.ParameterInput(spec.DType, expectedShapes[name])
		if value == nil {
			return nil, b.err
		}
		inputs.Parameters[name] = value
		// Daftarkan sebagai seeded agar lowering komponen (Linear/
		// Norm lewat ConstantParameter) memakai value ini, bukan
		// snapshot konstanta — kontrak T33.1 melarang konstanta untuk
		// model penuh dan graph sesi dipakai ulang antar langkah.
		b.registerSeededParameter(params[name], value)
	}
	if b.err != nil {
		return nil, b.err
	}
	return inputs, nil
}

func equalInt64Slices(a []int64, b []int64) bool {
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
