package interop

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/quantization"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

// bindPackedLMHead menggantikan proyektor LM head dense dengan modul packed
// inference-only dari bobot GPTQ/AWQ/EXL2. Head harus untied (head tied
// memakai embedding dan tidak punya proyektor terpisah). Varian di luar subset
// tetap ditolak oleh packer/dequantizer yang sama, bukan ditebak.
func bindPackedLMHead(model *transformer.DecoderOnlyModel, quant *HuggingFaceQuantizationConfig, tensors map[string]*tensor.Tensor, tied bool) error {
	if model == nil || model.Head == nil {
		return fmt.Errorf("%w: packed LM head requires a model head", errs.ErrInvalidState)
	}
	if tied || model.Head.Tied() {
		return fmt.Errorf("%w: packed LM head requires an untied head (tie_word_embeddings ignores lm_head)", errs.ErrUnsupportedOperation)
	}
	if quant == nil {
		return fmt.Errorf("%w: packed LM head requires a quantization config", errs.ErrInvalidArgument)
	}
	const prefix = "lm_head"
	var weight nn.PackedMatVecWeight
	switch {
	case quant.GPTQ != nil:
		meta := *quant.GPTQ
		if err := meta.Validate(); err != nil {
			return err
		}
		layout, err := gptqQzerosLayoutFromShapes(tensors, prefix, meta)
		if err != nil {
			return err
		}
		meta.QzerosPackedAlongOutput = layout
		cfg, err := gptqEffectiveConfig(tensors, prefix, meta)
		if err != nil {
			return err
		}
		qweight, err := quantizedTensor(tensors, prefix, ".qweight", true)
		if err != nil {
			return err
		}
		qzeros, err := quantizedTensor(tensors, prefix, ".qzeros", false)
		if err != nil {
			return err
		}
		scales, err := quantizedTensor(tensors, prefix, ".scales", true)
		if err != nil {
			return err
		}
		gidx, err := quantizedTensor(tensors, prefix, ".g_idx", false)
		if err != nil {
			return err
		}
		packed, err := quantization.PackGPTQWeight(qweight, qzeros, scales, gidx, cfg)
		if err != nil {
			return err
		}
		weight = packed
	case quant.AWQ != nil:
		meta := *quant.AWQ
		if err := meta.Validate(); err != nil {
			return err
		}
		qweight, err := quantizedTensor(tensors, prefix, ".qweight", true)
		if err != nil {
			return err
		}
		qzeros, err := quantizedTensor(tensors, prefix, ".qzeros", true)
		if err != nil {
			return err
		}
		scales, err := quantizedTensor(tensors, prefix, ".scales", true)
		if err != nil {
			return err
		}
		packed, err := quantization.PackAWQWeight(qweight, qzeros, scales, quantization.AWQConfig{
			Bits: meta.Bits, GroupSize: int(meta.GroupSize), Packing: meta.Packing,
		})
		if err != nil {
			return err
		}
		weight = packed
	case quant.EXL2 != nil:
		meta, err := DeriveEXL2LinearMetadata(tensors, prefix, model.Head.OutputDim())
		if err != nil {
			return err
		}
		qWeight, err := quantizedTensor(tensors, prefix, ".q_weight", true)
		if err != nil {
			return err
		}
		qScale, err := quantizedTensor(tensors, prefix, ".q_scale", true)
		if err != nil {
			return err
		}
		qScaleMax, err := quantizedTensor(tensors, prefix, ".q_scale_max", true)
		if err != nil {
			return err
		}
		qGroups, err := quantizedTensor(tensors, prefix, ".q_groups", true)
		if err != nil {
			return err
		}
		qInvperm, err := quantizedTensor(tensors, prefix, ".q_invperm", true)
		if err != nil {
			return err
		}
		packed, err := quantization.PackEXL2Weight(qWeight, qScale, qScaleMax, qGroups, qInvperm, quantization.EXL2Config{
			GroupSizes: meta.GroupSizes, OutFeatures: meta.OutFeatures,
		})
		if err != nil {
			return err
		}
		weight = packed
	default:
		return fmt.Errorf("%w: unsupported quantization config for packed LM head", errs.ErrUnsupportedOperation)
	}
	linear, err := nn.NewPackedLinearFromWeight("linear", weight, false, dtype.Float32)
	if err != nil {
		return err
	}
	if err := model.Head.ReplaceLinear(linear); err != nil {
		_ = linear.Close()
		return err
	}
	return nil
}
