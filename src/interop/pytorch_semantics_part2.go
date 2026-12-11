package interop

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// PTDTypes mengembalikan salinan pemetaan tipe data PyTorch.
func PTDTypes() []struct {
	Torch      PTDType
	GoTorch    dtype.DType
	Status     SupportStatus
	Conversion string
} {
	result := make([]struct {
		Torch      PTDType
		GoTorch    dtype.DType
		Status     SupportStatus
		Conversion string
	}, len(pytorchDTypeMatrix))
	copy(result, pytorchDTypeMatrix)
	return result
}

// LookupPTOperator mencari pemetaan operator PyTorch berdasarkan nama.
func LookupPTOperator(name string) (PTOperatorMapping, bool) {
	for _, entry := range pytorchOperatorMatrix {
		if entry.TorchOp == name {
			return entry, true
		}
	}
	return PTOperatorMapping{}, false
}

// LookupPTDType mencari pemetaan tipe data PyTorch.
func LookupPTDType(name PTDType) (struct {
	Torch      PTDType
	GoTorch    dtype.DType
	Status     SupportStatus
	Conversion string
}, bool) {
	for _, m := range pytorchDTypeMatrix {
		if m.Torch == name {
			return m, true
		}
	}
	return struct {
		Torch      PTDType
		GoTorch    dtype.DType
		Status     SupportStatus
		Conversion string
	}{}, false
}

// ValidatePTOperator memeriksa apakah operator PyTorch dikenal dan tidak ditolak.
func ValidatePTOperator(name string) error {
	entry, ok := LookupPTOperator(name)
	if !ok {
		return fmt.Errorf("%w: PyTorch operator %q", errs.ErrUnsupportedOperation, name)
	}
	if entry.Status == StatusUnsupported {
		return fmt.Errorf("%w: PyTorch operator %q is explicitly unsupported", errs.ErrUnsupportedOperation, name)
	}
	return nil
}

// PTRejectedOps adalah daftar operator PyTorch yang secara sengaja ditolak
// karena melibatkan aliran kontrol, domain kustom, atau konstruk dinamis
// yang tidak dapat diwakili dengan aman dalam graf GoTorch.
var PTRejectedOps = []string{
	"torch.nn.functional.linear (dynamic shapes)",
	"torch.nn.MultiheadAttention (custom op)",
	"torch.cond (control flow)",
	"torch.while_loop (control flow)",
	"torch.scan (control flow)",
	"torch.jit.trace (dynamic graph)",
	"torch.autograd.Function (custom backward)",
	"torch.compile (graph capture)",
	"torch.distributed (collective communication)",
}

// PTRejectOperator menolak operator PyTorch yang tidak didukung dengan
// diagnistik yang dapat ditindaklanjuti.
func PTRejectOperator(name string) error {
	for _, rejected := range PTRejectedOps {
		if name == rejected {
			return fmt.Errorf("%w: PyTorch operator %q is unsupported; export as Safetensors weights or supported ONNX subset instead", errs.ErrUnsupportedOperation, name)
		}
	}
	return ValidatePTOperator(name)
}
