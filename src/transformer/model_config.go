package transformer

import (
	"fmt"
	"math"
	"math/rand"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// ModelConfig adalah skema konfigurasi model yang tervalidasi sebelum
// alokasi. Bidang komponen (Norm/FeedForward/Position) kosong berarti ikut
// deskriptor; bila diisi harus sama persis dengan deskriptor.
type ModelConfig struct {
	VocabularySize  int64
	HiddenDim       int64
	Layers          int64
	QueryHeads      int64
	KeyValueHeads   int64 // 0 = QueryHeads (MHA)
	HeadDim         int64 // 0 = HiddenDim/QueryHeads
	IntermediateDim int64 // 0 = 4*HiddenDim
	MaxSeqLen       int64
	Norm            string
	FeedForward     string
	Position        string
	RoPETheta       float64 // 0 = default RotaryEmbedding (10000)
	// TieWeights dan LMHead adalah override opsional; nil berarti ikut
	// default deskriptor.
	TieWeights *bool
	LMHead     *bool
	// AttentionBias adalah override opsional bias proyeksi q/k/v;
	// nil berarti ikut default deskriptor.
	AttentionBias *bool
	// RMSNormEpsilon menimpa epsilon normalisasi; nol berarti ikut
	// deskriptor (yang nol berarti default nn 1e-5).
	RMSNormEpsilon float64
	// SkeletonWeights membuat bobot linear/embedding/head sebagai
	// storage malas tanpa alokasi dan tanpa RNG-fill. Hanya aman untuk
	// jalur yang menimpa semua parameter dari berkas sebelum inferensi
	// (loader GGUF eager/packed/direct); model yang langsung dipakai
	// akan membaca nilai nol dari materialisasi malas.
	SkeletonWeights bool
	// DType harus Float32 atau Float64; Invalid berarti Float64.
	DType dtype.DType
	RNG   *rand.Rand
}

func checkedMul(a, b int64) (int64, bool) {
	if a <= 0 || b <= 0 {
		return 0, false
	}
	if a > math.MaxInt64/b {
		return 0, false
	}
	return a * b, true
}

func checkedAdd(a, b int64) (int64, bool) {
	if b > 0 && a > math.MaxInt64-b {
		return 0, false
	}
	if b < 0 && a < math.MinInt64-b {
		return 0, false
	}
	return a + b, true
}

// Validate memeriksa konfigurasi tanpa memutasi apa pun. Ia menolak dimensi
// tak positif, rasio kepala yang tidak membagi, mismatch headDim, dtype tak
// didukung jalur nn (selain Invalid yang berarti Float64), komponen tak
// dikenal, MaxSeqLen yang hilang untuk skema posisi yang membutuhkannya,
// dan overflow perkalian dimensi dasar.
func (c ModelConfig) Validate() error {
	if c.VocabularySize <= 0 || c.HiddenDim <= 0 || c.Layers <= 0 || c.QueryHeads <= 0 {
		return fmt.Errorf("%w: vocabulary, hidden dim, layers and query heads must be positive", errs.ErrInvalidShape)
	}
	kvHeads := c.KeyValueHeads
	if kvHeads == 0 {
		kvHeads = c.QueryHeads
	}
	if kvHeads <= 0 || kvHeads > c.QueryHeads || c.QueryHeads%kvHeads != 0 {
		return fmt.Errorf("%w: key-value heads %d must divide query heads %d", errs.ErrInvalidShape, kvHeads, c.QueryHeads)
	}
	headDim := c.HeadDim
	if headDim == 0 {
		if c.HiddenDim%c.QueryHeads != 0 {
			return fmt.Errorf("%w: hidden dim %d not divisible by query heads %d", errs.ErrInvalidShape, c.HiddenDim, c.QueryHeads)
		}
		headDim = c.HiddenDim / c.QueryHeads
	}
	if headDim <= 0 {
		return fmt.Errorf("%w: head dim must be positive", errs.ErrInvalidShape)
	}
	if prod, ok := checkedMul(c.QueryHeads, headDim); !ok || prod != c.HiddenDim {
		return fmt.Errorf("%w: query heads * head dim must equal hidden dim %d", errs.ErrInvalidShape, c.HiddenDim)
	}
	if c.Position == ComponentPositionRoPE && headDim%2 != 0 {
		return fmt.Errorf("%w: RoPE needs even head dim, got %d", errs.ErrInvalidShape, headDim)
	}
	if c.IntermediateDim < 0 {
		return fmt.Errorf("%w: intermediate dim must not be negative", errs.ErrInvalidShape)
	}
	switch c.Norm {
	case "", ComponentNormLayer, ComponentNormRMS:
	default:
		return fmt.Errorf("%w: unknown norm %q", errs.ErrInvalidArgument, c.Norm)
	}
	switch c.FeedForward {
	case "", ComponentFFNGELU, ComponentFFNGELUTanh, ComponentFFNSwiGLU:
	default:
		return fmt.Errorf("%w: unknown feed-forward %q", errs.ErrInvalidArgument, c.FeedForward)
	}
	switch c.Position {
	case "", ComponentPositionRoPE, ComponentPositionLearned, ComponentPositionNone:
		if (c.Position == ComponentPositionRoPE || c.Position == ComponentPositionLearned) && c.MaxSeqLen <= 0 {
			return fmt.Errorf("%w: position %q needs positive MaxSeqLen (context limit)", errs.ErrInvalidShape, c.Position)
		}
	default:
		return fmt.Errorf("%w: unknown position %q", errs.ErrInvalidArgument, c.Position)
	}
	if c.MaxSeqLen < 0 {
		return fmt.Errorf("%w: MaxSeqLen must not be negative", errs.ErrInvalidShape)
	}
	switch c.DType {
	case dtype.Invalid, dtype.Float32, dtype.Float64:
	default:
		return fmt.Errorf("%w: model dtype %v not supported (float32/float64 only)", errs.ErrUnsupportedDType, c.DType)
	}
	// Overflow penjaga pada produk dimensi dasar sebelum alokasi apa pun.
	for _, pair := range [][2]int64{
		{c.VocabularySize, c.HiddenDim},
		{c.HiddenDim, c.HiddenDim},
		{c.HiddenDim, maxInt64(c.IntermediateDim, 4*c.HiddenDim)},
	} {
		if _, ok := checkedMul(pair[0], pair[1]); !ok {
			return fmt.Errorf("%w: model dimensions overflow int64", errs.ErrShapeOverflow)
		}
	}
	if c.RoPETheta < 0 {
		return fmt.Errorf("%w: RoPE theta must not be negative", errs.ErrInvalidArgument)
	}
	return nil
}

func maxInt64(a, b int64) int64 {
	if a > b {
		return a
	}
	return b
}

// resolvedModelConfig adalah ModelConfig yang semua default deskriptor dan
// turunan dimensi sudah terisi serta tervalidasi.
type resolvedModelConfig struct {
	ModelConfig
	kind            string
	KVHeads         int64
	ResolvedHeadDim int64
	Intermediate    int64
	Tie             bool
	HasLMHead       bool
	AttnBias        bool
	NormEpsilon     float64
	SkeletonWeights bool
	ElementType     dtype.DType
}

// resolveModelConfig menerapkan default deskriptor, menolak komponen config
// yang bertentangan dengan deskriptor, mengisi turunan dimensi, lalu
// memvalidasi hasil akhirnya.
func resolveModelConfig(desc ArchitectureDescriptor, cfg ModelConfig) (resolvedModelConfig, error) {
	if err := desc.Validate(); err != nil {
		return resolvedModelConfig{}, err
	}
	out := cfg
	if out.Norm == "" {
		out.Norm = desc.Norm
	} else if out.Norm != desc.Norm {
		return resolvedModelConfig{}, fmt.Errorf("%w: norm %q conflicts with architecture %q norm %q", errs.ErrInvalidArgument, out.Norm, desc.ID, desc.Norm)
	}
	if out.FeedForward == "" {
		out.FeedForward = desc.FeedForward
	} else if out.FeedForward != desc.FeedForward {
		return resolvedModelConfig{}, fmt.Errorf("%w: feed-forward %q conflicts with architecture %q feed-forward %q", errs.ErrInvalidArgument, out.FeedForward, desc.ID, desc.FeedForward)
	}
	if out.Position == "" {
		out.Position = desc.Position
	} else if out.Position != desc.Position {
		return resolvedModelConfig{}, fmt.Errorf("%w: position %q conflicts with architecture %q position %q", errs.ErrInvalidArgument, out.Position, desc.ID, desc.Position)
	}
	if err := out.Validate(); err != nil {
		return resolvedModelConfig{}, err
	}
	kvHeads := out.KeyValueHeads
	if kvHeads == 0 {
		kvHeads = out.QueryHeads
	}
	headDim := out.HeadDim
	if headDim == 0 {
		headDim = out.HiddenDim / out.QueryHeads
	}
	intermediate := out.IntermediateDim
	if intermediate == 0 {
		product, ok := checkedMul(4, out.HiddenDim)
		if !ok {
			return resolvedModelConfig{}, fmt.Errorf("%w: intermediate dim overflow", errs.ErrShapeOverflow)
		}
		intermediate = product
	}
	elementType := out.DType
	if elementType == dtype.Invalid {
		elementType = dtype.Float64
	}
	tie := desc.TiedWeights
	if out.TieWeights != nil {
		tie = *out.TieWeights
	}
	hasLMHead := desc.LMHead
	if out.LMHead != nil {
		hasLMHead = *out.LMHead
	}
	attnBias := desc.AttentionBias
	if out.AttentionBias != nil {
		attnBias = *out.AttentionBias
	}
	normEpsilon := desc.NormEpsilon
	if out.RMSNormEpsilon != 0 {
		normEpsilon = out.RMSNormEpsilon
	}
	if normEpsilon < 0 {
		return resolvedModelConfig{}, fmt.Errorf("%w: norm epsilon %g must not be negative", errs.ErrInvalidArgument, normEpsilon)
	}
	if desc.Kind == ArchitectureKindEncoder && hasLMHead {
		return resolvedModelConfig{}, fmt.Errorf("%w: encoder architecture %q cannot have an LM head", errs.ErrInvalidArgument, desc.ID)
	}
	if tie && !hasLMHead {
		return resolvedModelConfig{}, fmt.Errorf("%w: tied weights need an LM head", errs.ErrInvalidArgument)
	}
	if tie && out.VocabularySize <= 0 {
		return resolvedModelConfig{}, fmt.Errorf("%w: tied weights need positive vocabulary", errs.ErrInvalidShape)
	}
	return resolvedModelConfig{
		ModelConfig:     out,
		kind:            desc.Kind,
		KVHeads:         kvHeads,
		ResolvedHeadDim: headDim,
		Intermediate:    intermediate,
		Tie:             tie,
		HasLMHead:       hasLMHead,
		AttnBias:        attnBias,
		NormEpsilon:     normEpsilon,
		SkeletonWeights: out.SkeletonWeights,
		ElementType:     elementType,
	}, nil
}

// ParameterCount memperkirakan total parameter dari konfigurasi ter-resolve
// dengan aritmetika overflow-checked. Norm memakai dua vektor per norm
// (weight+bias) untuk layer norm dan satu untuk RMS norm sebagai estimasi
// atas; bias proyeksi attention dihitung hanya bila AttnBias aktif.
func (r resolvedModelConfig) ParameterCount() (int64, error) {
	total := int64(0)
	add := func(v int64) error {
		next, ok := checkedAdd(total, v)
		if !ok {
			return fmt.Errorf("%w: parameter count overflows int64", errs.ErrShapeOverflow)
		}
		total = next
		return nil
	}
	mul := func(a, b int64) (int64, error) {
		v, ok := checkedMul(a, b)
		if !ok {
			return 0, fmt.Errorf("%w: parameter count overflows int64", errs.ErrShapeOverflow)
		}
		return v, nil
	}
	emb, err := mul(r.VocabularySize, r.HiddenDim)
	if err != nil {
		return 0, err
	}
	if err := add(emb); err != nil {
		return 0, err
	}
	if r.Position == ComponentPositionLearned {
		pos, err := mul(r.MaxSeqLen, r.HiddenDim)
		if err != nil {
			return 0, err
		}
		if err := add(pos); err != nil {
			return 0, err
		}
	}
	q, err := mul(r.HiddenDim, r.HiddenDim) // query/out: hidden x (heads*headDim)=hidden
	if err != nil {
		return 0, err
	}
	kvWidth, err := mul(r.KVHeads, r.ResolvedHeadDim)
	if err != nil {
		return 0, err
	}
	k, err := mul(r.HiddenDim, kvWidth)
	if err != nil {
		return 0, err
	}
	normParams := r.HiddenDim
	if r.Norm == ComponentNormLayer {
		normParams = 2 * r.HiddenDim
	}
	var ffnPerLayer int64
	if r.FeedForward == ComponentFFNSwiGLU {
		gate, err := mul(r.HiddenDim, r.Intermediate)
		if err != nil {
			return 0, err
		}
		ffnPerLayer, err = mul(3, gate)
		if err != nil {
			return 0, err
		}
	} else {
		first, err := mul(r.HiddenDim, r.Intermediate)
		if err != nil {
			return 0, err
		}
		second, err := mul(r.Intermediate, r.HiddenDim)
		if err != nil {
			return 0, err
		}
		sum, ok := checkedAdd(first, second)
		if !ok {
			return 0, fmt.Errorf("%w: parameter count overflows int64", errs.ErrShapeOverflow)
		}
		ffnPerLayer = sum
	}
	perLayerTerms := []int64{q, k, k, q, ffnPerLayer, normParams, normParams}
	if r.AttnBias {
		// Bias q/k/v: vektor query selebar hidden (heads*headDim),
		// vektor key/value selebar kvWidth.
		perLayerTerms = append(perLayerTerms, r.HiddenDim, kvWidth, kvWidth)
	}
	perLayer := int64(0)
	for _, v := range perLayerTerms {
		next, ok := checkedAdd(perLayer, v)
		if !ok {
			return 0, fmt.Errorf("%w: parameter count overflows int64", errs.ErrShapeOverflow)
		}
		perLayer = next
	}
	if r.kind == ArchitectureKindEncoderDecoder {
		// Blok dekoder punya satu norm dan satu set proyeksi ekstra
		// (cross-attention q/k/v/o) dibanding blok encoder.
		crossTerms := []int64{q, k, k, q, normParams}
		if r.AttnBias {
			crossTerms = append(crossTerms, r.HiddenDim, kvWidth, kvWidth)
		}
		for _, v := range crossTerms {
			next, ok := checkedAdd(perLayer, v)
			if !ok {
				return 0, fmt.Errorf("%w: parameter count overflows int64", errs.ErrShapeOverflow)
			}
			perLayer = next
		}
	}
	layersTotal, err := mul(r.Layers, perLayer)
	if err != nil {
		return 0, err
	}
	if err := add(layersTotal); err != nil {
		return 0, err
	}
	if err := add(normParams); err != nil { // final norm
		return 0, err
	}
	if r.HasLMHead && !r.Tie {
		if err := add(emb); err != nil {
			return 0, err
		}
	}
	return total, nil
}

// Kind mengembalikan jenis arsitektur dari deskriptor asal resolusi.
func (r resolvedModelConfig) Kind() string { return r.kind }
