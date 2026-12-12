package interop

import (
	"context"
	"fmt"
	"sort"
	"strings"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// dequantizeCheckpointTensors men-dekode setiap Linear terkuantisasi yang
// ditemukan di peta sumber dan mengembalikan peta dense berkunci nama
// sumber HF. Tensor yang sudah dense diteruskan sebagai borrow dari peta
// sumber (pemanggil menutup sumber); tensor hasil dekuantisasi owned baru.
// Tensor terkuantisasi yang terpakai tidak ikut ke peta hasil.
func dequantizeCheckpointTensors(ctx context.Context, plan *HuggingFacePlan, quant *HuggingFaceQuantizationConfig, tensors map[string]*tensor.Tensor, materializedLimit int64, opts ModelBuildOptions) (map[string]*tensor.Tensor, map[string]bool, error) {
	targetDType := opts.DType
	if targetDType == dtype.Invalid {
		targetDType = dtype.Float32
	}
	targetSize, err := targetDType.Size()
	if err != nil {
		return nil, nil, err
	}
	dense := make(map[string]*tensor.Tensor, len(tensors))
	owned := make(map[string]bool)
	cleanup := func() {
		for name, value := range dense {
			if owned[name] {
				_ = value.Close()
			}
		}
	}
	var materialized int64
	charge := func(value *tensor.Tensor) error {
		metadata, err := value.Metadata()
		if err != nil {
			return err
		}
		numel, err := metadata.Numel()
		if err != nil {
			return err
		}
		bytes, err := checkedCheckpointMul(numel, targetSize)
		if err != nil {
			return err
		}
		materialized, err = checkedArtifactAdd(materialized, bytes)
		if err != nil {
			return err
		}
		if materializedLimit > 0 && materialized > materializedLimit {
			return &ResourceLimitError{Limit: "quantized_materialized_bytes", Actual: materialized, Allowed: materializedLimit}
		}
		return nil
	}

	consumed := make(map[string]bool)
	quantizedPrefixes, err := quantizedLinearPrefixes(quant, tensors)
	if err != nil {
		return nil, nil, err
	}
	// Hint tied untuk melewatkan dekode lm_head EXL2 harus mengikuti
	// resolusi tied yang sebenarnya: override pemanggil menang atas
	// deklarasi config.
	tiedHint := plan.HasTieWordEmbeddings && plan.TieWordEmbeddings
	if opts.TieWeights != nil {
		tiedHint = *opts.TieWeights
	}
	for _, prefix := range quantizedPrefixes {
		if err := ctx.Err(); err != nil {
			cleanup()
			return nil, nil, err
		}
		var (
			decoded *tensor.Tensor
			err     error
		)
		switch {
		case quant.GPTQ != nil:
			decoded, err = decodeGPTQPrefix(tensors, prefix, *quant.GPTQ)
			markQuantizedConsumed(consumed, prefix, ".qweight", ".qzeros", ".scales", ".g_idx")
		case quant.AWQ != nil:
			decoded, err = DecodeAWQLinearWeightWithMetadata(tensors, prefix, *quant.AWQ)
			markQuantizedConsumed(consumed, prefix, ".qweight", ".qzeros", ".scales")
		default:
			outFeatures, ok := quantizedOutFeatures(plan, prefix)
			if !ok {
				cleanup()
				return nil, nil, fmt.Errorf("%w: no architecture output size for EXL2 prefix %q", errs.ErrInvalidArgument, prefix)
			}
			var meta EXL2LinearMetadata
			meta, err = DeriveEXL2LinearMetadata(tensors, prefix, outFeatures)
			markQuantizedConsumed(consumed, prefix, ".q_weight", ".q_scale", ".q_scale_max", ".q_groups", ".q_invperm")
			if err == nil && !(tiedHint && prefix == "lm_head") {
				decoded, err = DecodeEXL2LinearWeightWithMetadata(tensors, prefix, meta)
			}
		}
		if err != nil {
			cleanup()
			return nil, nil, fmt.Errorf("quantized linear %q: %w", prefix, err)
		}
		if decoded == nil {
			// lm_head EXL2 tied: struktur tervalidasi lewat Derive,
			// dekode dilewati karena head memakai embedding tied.
			continue
		}
		if err := charge(decoded); err != nil {
			_ = decoded.Close()
			cleanup()
			return nil, nil, err
		}
		dense[prefix+".weight"] = decoded
		owned[prefix+".weight"] = true
	}
	for name, value := range tensors {
		if consumed[name] {
			continue
		}
		if err := charge(value); err != nil {
			cleanup()
			return nil, nil, err
		}
		dense[name] = value
	}
	return dense, owned, nil
}

func markQuantizedConsumed(consumed map[string]bool, prefix string, suffixes ...string) {
	for _, suffix := range suffixes {
		consumed[prefix+suffix] = true
	}
}

func quantizedLinearPrefixes(quant *HuggingFaceQuantizationConfig, tensors map[string]*tensor.Tensor) ([]string, error) {
	var packedSuffix string
	switch {
	case quant.GPTQ != nil, quant.AWQ != nil:
		packedSuffix = ".qweight"
	default:
		packedSuffix = ".q_weight"
	}
	prefixes := make([]string, 0)
	for name := range tensors {
		if strings.HasSuffix(name, packedSuffix) {
			prefixes = append(prefixes, strings.TrimSuffix(name, packedSuffix))
		}
	}
	sort.Strings(prefixes)
	if len(prefixes) == 0 {
		return nil, fmt.Errorf("%w: no quantized linear tensors found for declared quantization", errs.ErrInvalidArgument)
	}
	return prefixes, nil
}

func decodeGPTQPrefix(tensors map[string]*tensor.Tensor, prefix string, meta GPTQLinearMetadata) (*tensor.Tensor, error) {
	if err := meta.Validate(); err != nil {
		return nil, err
	}
	layout, err := gptqQzerosLayoutFromShapes(tensors, prefix, meta)
	if err != nil {
		return nil, err
	}
	meta.QzerosPackedAlongOutput = layout
	return DecodeGPTQLinearWeightWithMetadata(tensors, prefix, meta)
}

// gptqQzerosLayoutFromShapes menentukan layout qzeros producer dari
// bentuk tensor yang sebenarnya: kedua layout yang didukung tidak pernah
// berbagi bentuk yang sama pada packFactor>1, jadi pilihan ini struktural
// dan eksplisit, bukan tebakan.
func gptqQzerosLayoutFromShapes(tensors map[string]*tensor.Tensor, prefix string, meta GPTQLinearMetadata) (bool, error) {
	qzeros, present := tensors[prefix+".qzeros"]
	if !present || qzeros == nil {
		return false, nil
	}
	qweight := tensors[prefix+".qweight"]
	if qweight == nil {
		return false, fmt.Errorf("%w: GPTQ tensor %q is missing", errs.ErrInvalidArgument, prefix+".qweight")
	}
	qDims, err := quantizedTensorDims(prefix+".qweight", qweight)
	if err != nil {
		return false, err
	}
	if len(qDims) != 2 {
		return false, fmt.Errorf("%w: GPTQ qweight rank %d, want 2", errs.ErrInvalidArgument, len(qDims))
	}
	packFactor := int64(32 / meta.Bits)
	inFeatures, err := checkedQuantizedMul(qDims[0], packFactor, "GPTQ input features")
	if err != nil {
		return false, err
	}
	outFeatures := qDims[1]
	groupSize := meta.GroupSize
	if groupSize == -1 {
		groupSize = inFeatures
	}
	if groupSize <= 0 || inFeatures%groupSize != 0 {
		return false, fmt.Errorf("%w: GPTQ group size %d does not divide input features %d", errs.ErrInvalidArgument, groupSize, inFeatures)
	}
	groups := inFeatures / groupSize
	zDims, err := quantizedTensorDims(prefix+".qzeros", qzeros)
	if err != nil {
		return false, err
	}
	groupPacked := len(zDims) == 2 && zDims[0] == (groups+packFactor-1)/packFactor && zDims[1] == outFeatures
	outputPacked := len(zDims) == 2 && outFeatures%packFactor == 0 && zDims[0] == groups && zDims[1] == outFeatures/packFactor
	switch {
	case groupPacked && !outputPacked:
		return false, nil
	case outputPacked && !groupPacked:
		return true, nil
	default:
		return false, fmt.Errorf("%w: GPTQ qzeros shape %v matches neither supported producer layout for qweight %v", errs.ErrInvalidArgument, zDims, qDims)
	}
}

func quantizedOutFeatures(plan *HuggingFacePlan, prefix string) (int64, bool) {
	if prefix == "lm_head" {
		return int64(plan.VocabularySize), true
	}
	kvDim := int64(plan.KeyValueHeads) * int64(plan.HeadDim)
	switch {
	case strings.HasSuffix(prefix, ".q_proj"), strings.HasSuffix(prefix, ".o_proj"), strings.HasSuffix(prefix, ".down_proj"):
		return int64(plan.ModelDim), true
	case strings.HasSuffix(prefix, ".k_proj"), strings.HasSuffix(prefix, ".v_proj"):
		return kvDim, true
	case strings.HasSuffix(prefix, ".gate_proj"), strings.HasSuffix(prefix, ".up_proj"):
		return int64(plan.HiddenDim), true
	default:
		return 0, false
	}
}
