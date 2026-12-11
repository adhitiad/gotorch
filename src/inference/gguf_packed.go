package inference

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

// packedGGMLTypeOf memetakan tipe GGML terkuantisasi yang dapat dieksekusi
// jalur packed (compute.PackedMatVec) ke tipe packed-nya. F32/F16 sengaja
// tidak termasuk: mengikatnya sebagai packed tidak menghemat apa pun
// dibanding jalur dense, dan membiarkannya dense menjaga satu jalur
// numerik untuk tensor float.
func packedGGMLTypeOf(t interop.GGMLType) (compute.PackedGGMLType, bool) {
	switch t {
	case interop.GGMLTypeQ4_0:
		return compute.PackedGGMLQ4_0, true
	case interop.GGMLTypeQ4_1:
		return compute.PackedGGMLQ4_1, true
	case interop.GGMLTypeQ5_0:
		return compute.PackedGGMLQ5_0, true
	case interop.GGMLTypeQ5_1:
		return compute.PackedGGMLQ5_1, true
	case interop.GGMLTypeQ8_0:
		return compute.PackedGGMLQ8_0, true
	case interop.GGMLTypeQ8_1:
		return compute.PackedGGMLQ8_1, true
	case interop.GGMLTypeQ6_K:
		return compute.PackedGGMLQ6_K, true
	default:
		return 0, false
	}
}

// packedRowEligible melaporkan apakah panjang satu baris (elemen per baris
// logis) habis dibagi ukuran blok tipe packed sehingga tensor boleh
// diikat sebagai packed. Tensor yang tidak eligible (mis. baris Q6_K yang
// bukan kelipatan 256 walau total elemennya kelipatan) sengaja jatuh ke
// jalur dense eksplisit, bukan menggagalkan load.
func packedRowEligible(ptype compute.PackedGGMLType, rowElems int64) bool {
	_, err := compute.PackedRowBytes(ptype, rowElems)
	return err == nil
}

type packedSlot struct {
	parent   *nn.ModuleBase
	old      transformer.Projector
	repl     transformer.Projector
	set      func(transformer.Projector)
	tensorNm string
	isHead   bool
}

// bindPackedWeights mengganti proyeksi rank-2 terkuantisasi model dengan
// PackedLinear yang membaca packed bytes GGML langsung (T30.4 akselerasi
// lanjutan, opt-in via LoadOptions.PackedWeights), dan memasang
// PackedEmbedding untuk token_embd.weight terkuantisasi pada model
// untied. Tensor yang tidak eligible (tidak ada di file, bukan rank-2,
// tipe float/K-quant, atau dimensi logis tidak cocok dengan parameter)
// tetap di-bind dense seperti biasa. Mengembalikan (1) himpunan nama
// tensor GGUF yang sudah terpasang packed (untuk dilewati loadWeights)
// dan (2) himpunan nama parameter aktual yang sudah terikat tanpa
// entri StateDict (embedding packed) untuk cek kelengkapan Load.
// Pemanggil wajib menutup model bila bindPackedWeights mengembalikan error.
func (l *GGUFModelLoader) bindPackedWeights(model *transformer.DecoderOnlyModel, targetDType dtype.DType, registry *compute.Registry) (map[string]bool, map[string]bool, error) {
	prepare := func(tensorName string, inDim, outDim int64, biasName string, moduleName string) (transformer.Projector, bool, error) {
		info, ok := l.file.Tensor(tensorName)
		if !ok || len(info.Dimensions) != 2 {
			return nil, false, nil
		}
		fileDims := make([]int64, len(info.Dimensions))
		for i, d := range info.Dimensions {
			fileDims[i] = int64(d)
		}
		if logical := bindDimsForParam(fileDims, []int64{outDim, inDim}); !dimsMatch(logical, []int64{outDim, inDim}) {
			return nil, false, nil
		}
		hasBias := false
		if biasName != "" {
			_, hasBias = l.file.Tensor(biasName)
		}
		if ptype, isQuantized := packedGGMLTypeOf(info.Type); isQuantized && l.options.PackedWeights && packedRowEligible(ptype, inDim) {
			packedBytes, err := l.file.TensorBytes(tensorName)
			if err != nil {
				return nil, false, fmt.Errorf("tensor %q: %w", tensorName, err)
			}
			repl, err := nn.NewPackedLinear(moduleName, nn.PackedLinearConfig{
				In: inDim, Out: outDim, Type: ptype, Packed: packedBytes, Bias: hasBias, DType: targetDType,
			})
			if err != nil {
				return nil, false, fmt.Errorf("tensor %q: %w", tensorName, err)
			}
			return repl, true, nil
		}
		if (info.Type == interop.GGMLTypeF32 || info.Type == interop.GGMLTypeF16) && l.options.DirectWeights {
			weight, err := l.directWeightTensor(tensorName, inDim, outDim, targetDType)
			if err != nil {
				return nil, false, fmt.Errorf("tensor %q: %w", tensorName, err)
			}
			repl, err := nn.NewDirectLinear(moduleName, nn.DirectLinearConfig{
				In: inDim, Out: outDim, Weight: weight, Bias: hasBias, DType: targetDType, Registry: registry,
			})
			if err != nil {
				_ = weight.Close()
				return nil, false, fmt.Errorf("tensor %q: %w", tensorName, err)
			}
			return repl, true, nil
		}
		return nil, false, nil
	}

	preBound := map[string]bool{}
	skip := map[string]bool{}
	// Embedding packed: hanya untuk head untied (tied memakai parameter
	// embedding dense sebagai bobot LM head).
	if model.Head == nil || !model.Head.Tied() {
		if embInfo, ok := l.file.Tensor("token_embd.weight"); ok {
			if ptype, eligible := packedGGMLTypeOf(embInfo.Type); eligible && len(embInfo.Dimensions) == 2 {
				nameMap := model.ParameterNameMap()
				if actualEmb, ok := nameMap["embedding.weight"]; ok {
					fileDims := make([]int64, len(embInfo.Dimensions))
					for i, d := range embInfo.Dimensions {
						fileDims[i] = int64(d)
					}
					paramShapes := paramShapesByName(model)
					if logical := bindDimsForParam(fileDims, paramShapes[actualEmb]); dimsMatch(logical, paramShapes[actualEmb]) && packedRowEligible(ptype, logical[1]) {
						packedBytes, err := l.file.TensorBytes("token_embd.weight")
						if err != nil {
							return nil, nil, fmt.Errorf("tensor %q: %w", "token_embd.weight", err)
						}
						emb, err := nn.NewPackedEmbedding("embedding", nn.PackedEmbeddingConfig{
							Vocab: logical[0], Dim: logical[1], Type: ptype, Packed: packedBytes, DType: targetDType,
						})
						if err != nil {
							return nil, nil, fmt.Errorf("tensor %q: %w", "token_embd.weight", err)
						}
						if err := model.SetPackedEmbedding(emb); err != nil {
							_ = emb.Close()
							return nil, nil, err
						}
						preBound[actualEmb] = true
						skip["token_embd.weight"] = true
					}
				}
			}
		}
	}

	var slots []*packedSlot
	addSlot := func(parent *nn.ModuleBase, old transformer.Projector, tensorName, biasName string, set func(transformer.Projector)) error {
		repl, ok, err := prepare(tensorName, old.InputDim(), old.OutputDim(), biasName, old.Name())
		if err != nil {
			return err
		}
		if !ok {
			return nil
		}
		slots = append(slots, &packedSlot{parent: parent, old: old, repl: repl, set: set, tensorNm: tensorName})
		return nil
	}

	for i, block := range model.Blocks {
		prefix := fmt.Sprintf("blk.%d.", i)
		attn := block.Attention
		if attn == nil {
			return nil, nil, fmt.Errorf("%w: model block %d has no attention module", errs.ErrInvalidState, i)
		}
		steps := []struct {
			old     transformer.Projector
			tensor  string
			bias    string
			setFunc func(transformer.Projector)
		}{
			{attn.Query, prefix + "attn_q.weight", prefix + "attn_q.bias", func(p transformer.Projector) { attn.Query = p }},
			{attn.Key, prefix + "attn_k.weight", prefix + "attn_k.bias", func(p transformer.Projector) { attn.Key = p }},
			{attn.Value, prefix + "attn_v.weight", prefix + "attn_v.bias", func(p transformer.Projector) { attn.Value = p }},
			{attn.Output, prefix + "attn_output.weight", prefix + "attn_output.bias", func(p transformer.Projector) { attn.Output = p }},
		}
		for _, step := range steps {
			if err := addSlot(attn.ModuleBase, step.old, step.tensor, step.bias, step.setFunc); err != nil {
				for _, s := range slots {
					_ = s.repl.Close()
				}
				return nil, nil, err
			}
		}
		switch ff := block.FeedForwardModule.(type) {
		case *transformer.SwiGLU:
			if err := addSlot(ff.ModuleBase, ff.Gate, prefix+"ffn_gate.weight", prefix+"ffn_gate.bias", func(p transformer.Projector) { ff.Gate = p }); err != nil {
				for _, s := range slots {
					_ = s.repl.Close()
				}
				return nil, nil, err
			}
			if err := addSlot(ff.ModuleBase, ff.Up, prefix+"ffn_up.weight", prefix+"ffn_up.bias", func(p transformer.Projector) { ff.Up = p }); err != nil {
				for _, s := range slots {
					_ = s.repl.Close()
				}
				return nil, nil, err
			}
			if err := addSlot(ff.ModuleBase, ff.Down, prefix+"ffn_down.weight", prefix+"ffn_down.bias", func(p transformer.Projector) { ff.Down = p }); err != nil {
				for _, s := range slots {
					_ = s.repl.Close()
				}
				return nil, nil, err
			}
		default:
			// FeedForward GELU tidak muncul pada arsitektur GGUF yang
			// didukung; biarkan dense (fallback eksplisit per tensor).
		}
	}

	// LM head untied sebagai packed bila output.weight eligible.
	if model.Head != nil && !model.Head.Tied() {
		hidden := model.ResolvedConfig().HiddenDim
		repl, ok, err := prepare("output.weight", hidden, model.Head.OutputDim(), "", "linear")
		if err != nil {
			for _, s := range slots {
				_ = s.repl.Close()
			}
			return nil, nil, err
		}
		if ok {
			slots = append(slots, &packedSlot{repl: repl, tensorNm: "output.weight", isHead: true})
		}
	}

	// skip diisi di bawah dari slot yang berhasil terpasang.
	swapped := 0
	for _, slot := range slots {
		var err error
		if slot.isHead {
			err = model.Head.ReplaceLinear(slot.repl)
		} else {
			err = slot.parent.ReplaceModule(slot.old.(nn.Module), slot.repl)
			if err == nil {
				slot.set(slot.repl)
				if lin, isLinear := slot.old.(*nn.Linear); isLinear {
					_ = lin.Close()
				}
			}
		}
		if err != nil {
			for _, pending := range slots[swapped:] {
				_ = pending.repl.Close()
			}
			return nil, nil, fmt.Errorf("bind packed tensor %q: %w", slot.tensorNm, err)
		}
		swapped++
		skip[slot.tensorNm] = true
	}
	return skip, preBound, nil
}

// directWeightTensor memuat tensor file sebagai bobot DirectLinear
// berbentuk [in, out] kontigu (transpos sekali saat bind dari tata letak
// logis [out, in]); kepemilikan berpindah ke pemanggil.
func (l *GGUFModelLoader) directWeightTensor(tensorName string, inDim, outDim int64, targetDType dtype.DType) (*tensor.Tensor, error) {
	raw, err := l.file.TensorFloat32(tensorName)
	if err != nil {
		return nil, err
	}
	if int64(len(raw)) != inDim*outDim {
		return nil, fmt.Errorf("%w: tensor %q has %d elements, want %d", errs.ErrInvalidShape, tensorName, len(raw), inDim*outDim)
	}
	if targetDType == dtype.Float64 {
		transposed := make([]float64, len(raw))
		for out := int64(0); out < outDim; out++ {
			for in := int64(0); in < inDim; in++ {
				transposed[in*outDim+out] = float64(raw[out*inDim+in])
			}
		}
		return tensor.From(transposed, inDim, outDim)
	}
	transposed := make([]float32, len(raw))
	for out := int64(0); out < outDim; out++ {
		for in := int64(0); in < inDim; in++ {
			transposed[in*outDim+out] = raw[out*inDim+in]
		}
	}
	return tensor.From(transposed, inDim, outDim)
}
