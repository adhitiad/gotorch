package interop

import (
	"fmt"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/quantization"
	"github.com/adhitiad/gotorch/src/tensor"
)

// DequantizeGPTQLinearWeight mendekode satu bobot Linear GPTQ dari tensor
// bernama dalam peta state, menggunakan kunci `<prefix>.qweight`,
// `<prefix>.scales`, `<prefix>.qzeros` (opsional, simetris bila absen), dan
// `<prefix>.g_idx` (opsional kecuali DescAct aktif). Hasilnya adalah tensor
// float32 berukuran [out, in] yang siap dipakai sebagai parameter nn.Linear;
// pemanggil bertanggung jawab menutup tensor hasil. Fungsi ini tidak membuka
// file checkpoint apa pun — tensor input harus sudah dimuat dengan aman,
// misalnya melalui reader Safetensors terikat.
func DequantizeGPTQLinearWeight(tensors map[string]*tensor.Tensor, prefix string, cfg quantization.GPTQConfig) (*tensor.Tensor, error) {
	if len(tensors) == 0 {
		return nil, fmt.Errorf("%w: GPTQ tensor set is empty", errs.ErrInvalidArgument)
	}
	prefix = strings.TrimSpace(prefix)
	if prefix == "" || strings.HasSuffix(prefix, ".") {
		return nil, fmt.Errorf("%w: GPTQ tensor prefix %q is invalid", errs.ErrInvalidArgument, prefix)
	}
	qweight, ok := tensors[prefix+".qweight"]
	if !ok || qweight == nil {
		return nil, fmt.Errorf("%w: GPTQ tensor %q is missing", errs.ErrInvalidArgument, prefix+".qweight")
	}
	scales, ok := tensors[prefix+".scales"]
	if !ok || scales == nil {
		return nil, fmt.Errorf("%w: GPTQ tensor %q is missing", errs.ErrInvalidArgument, prefix+".scales")
	}
	qzeros := tensors[prefix+".qzeros"]
	gidx := tensors[prefix+".g_idx"]
	return quantization.DequantizeGPTQWeight(qweight, qzeros, scales, gidx, cfg)
}
