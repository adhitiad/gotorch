package interop

import (
	"fmt"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/quantization"
	"github.com/adhitiad/gotorch/src/tensor"
)

func quantizedTensor(tensors map[string]*tensor.Tensor, prefix, suffix string, required bool) (*tensor.Tensor, error) {
	value, ok := tensors[prefix+suffix]
	if !ok || value == nil {
		if required {
			return nil, fmt.Errorf("%w: quantized tensor %q is missing", errs.ErrInvalidArgument, prefix+suffix)
		}
		return nil, nil
	}
	return value, nil
}

func validateQuantizedPrefix(prefix string) (string, error) {
	prefix = strings.TrimSpace(prefix)
	if prefix == "" || strings.HasSuffix(prefix, ".") {
		return "", fmt.Errorf("%w: quantized tensor prefix %q is invalid", errs.ErrInvalidArgument, prefix)
	}
	return prefix, nil
}

// DequantizeAWQLinearWeight mendekode satu bobot Linear AWQ GEMM dari tensor
// bernama `<prefix>.qweight`, `<prefix>.qzeros`, dan `<prefix>.scales`
// menggunakan decoder Pure Go di paket quantization. Hasilnya adalah tensor
// float32 [out, in] yang siap dipakai sebagai parameter nn.Linear; pemanggil
// bertanggung jawab menutup tensor hasil dan tensor input tidak ditutup.
func DequantizeAWQLinearWeight(tensors map[string]*tensor.Tensor, prefix string, cfg quantization.AWQConfig) (*tensor.Tensor, error) {
	if len(tensors) == 0 {
		return nil, fmt.Errorf("%w: AWQ tensor set is empty", errs.ErrInvalidArgument)
	}
	prefix, err := validateQuantizedPrefix(prefix)
	if err != nil {
		return nil, err
	}
	qweight, err := quantizedTensor(tensors, prefix, ".qweight", true)
	if err != nil {
		return nil, err
	}
	qzeros, err := quantizedTensor(tensors, prefix, ".qzeros", true)
	if err != nil {
		return nil, err
	}
	scales, err := quantizedTensor(tensors, prefix, ".scales", true)
	if err != nil {
		return nil, err
	}
	return quantization.DequantizeAWQWeight(qweight, qzeros, scales, cfg)
}

// DequantizeEXL2LinearWeight mendekode satu bobot Linear EXL2 dari tensor
// bernama `<prefix>.q_weight`, `<prefix>.q_scale`, `<prefix>.q_scale_max`,
// `<prefix>.q_groups`, dan `<prefix>.q_invperm` menggunakan decoder Pure Go
// di paket quantization. Hasilnya adalah tensor float32 [out, in] yang siap
// dipakai sebagai parameter nn.Linear; pemanggil bertanggung jawab menutup
// tensor hasil dan tensor input tidak ditutup.
func DequantizeEXL2LinearWeight(tensors map[string]*tensor.Tensor, prefix string, cfg quantization.EXL2Config) (*tensor.Tensor, error) {
	if len(tensors) == 0 {
		return nil, fmt.Errorf("%w: EXL2 tensor set is empty", errs.ErrInvalidArgument)
	}
	prefix, err := validateQuantizedPrefix(prefix)
	if err != nil {
		return nil, err
	}
	qweight, err := quantizedTensor(tensors, prefix, ".q_weight", true)
	if err != nil {
		return nil, err
	}
	qscale, err := quantizedTensor(tensors, prefix, ".q_scale", true)
	if err != nil {
		return nil, err
	}
	qscaleMax, err := quantizedTensor(tensors, prefix, ".q_scale_max", true)
	if err != nil {
		return nil, err
	}
	qgroups, err := quantizedTensor(tensors, prefix, ".q_groups", true)
	if err != nil {
		return nil, err
	}
	qinvperm, err := quantizedTensor(tensors, prefix, ".q_invperm", true)
	if err != nil {
		return nil, err
	}
	return quantization.DequantizeEXL2Weight(qweight, qscale, qscaleMax, qgroups, qinvperm, cfg)
}
