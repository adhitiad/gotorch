// Package interop menyediakan pemetaan semantik tensor PyTorch ke GoTorch
// untuk migrasi aman dan terukur. Semua pemetaan ini bersifat deklaratif:
// status tidak pernah menyiratkan ketersediaan runtime, dan setiap perbedaan
// perilaku dicatat eksplisit agar pengurai tidak menghasilkan asumsi tersembunyi.
package interop

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
)

// PyTorchSemanticsVersion adalah versi kontrakt pemetaan semantik PyTorch.
// Setiap perubahan pada daftar operator, toleransi, atau aturan konversi
// harus meningkatkan versi ini dan direview sebagai perubahan kompatibilitas.
const PyTorchSemanticsVersion uint32 = 1

// PTDType mengidentifikasi tipe data tensor PyTorch.
type PTDType string

const (
	PTFloat32    PTDType = "torch.float32"
	PTFloat64    PTDType = "torch.float64"
	PTFloat16    PTDType = "torch.float16"
	PTBFloat16   PTDType = "torch.bfloat16"
	PTInt8       PTDType = "torch.int8"
	PTInt16      PTDType = "torch.int16"
	PTInt32      PTDType = "torch.int32"
	PTInt64      PTDType = "torch.int64"
	PTUInt8      PTDType = "torch.uint8"
	PTBool       PTDType = "torch.bool"
	PTComplex64  PTDType = "torch.complex64"
	PTComplex128 PTDType = "torch.complex128"
)

// PTLayout mengidentifikasi tata letak memori tensor PyTorch.
type PTLayout string

const (
	PTStrided      PTLayout = "torch.strided"
	PTChannelsLast PTLayout = "torch.channels_last"
)

// PTOperatorMapping memetakan satu operator PyTorch ke operasi GoTorch dengan
// catatan perbedaan perilaku eksplisit. Status menggambarkan ketersediaan
// pemetaan, bukan ketersediaan operasi GoTorch itu sendiri.
type PTOperatorMapping struct {
	TorchOp   string        `json:"torch_op"`
	GoTorchOp string        `json:"gotorch_op"`
	Status    SupportStatus `json:"status"`
	DTypes    []dtype.DType `json:"dtypes"`
	// Differences mencantumkan perbedaan perilaku yang harus diperhatikan
	// saat mentransfer bobot atau meniru hasil PyTorch.
	Differences []string `json:"differences,omitempty"`
	// Tolerance adalah anggaran numerik untuk perbandingan hasil forward.
	Tolerance ToleranceRef `json:"tolerance,omitempty"`
}

// ToleranceRef merujuk entri toleransi yang diterbitkan compute.DefaultTolerance.
type ToleranceRef struct {
	Operation string `json:"operation"`
	DType     string `json:"dtype"`
}

// Validate memeriksa satu entri pemetaan operator PyTorch.
func (m PTOperatorMapping) Validate() error {
	if m.TorchOp == "" {
		return fmt.Errorf("%w: PyTorch operator name is required", errs.ErrInvalidArgument)
	}
	if m.GoTorchOp == "" {
		return fmt.Errorf("%w: GoTorch operation for %s is required", errs.ErrInvalidArgument, m.TorchOp)
	}
	if err := m.Status.Validate(); err != nil {
		return fmt.Errorf("%s status: %w", m.TorchOp, err)
	}
	if len(m.DTypes) == 0 {
		return fmt.Errorf("%w: %s has no declared dtypes", errs.ErrInvalidArgument, m.TorchOp)
	}
	seen := make(map[dtype.DType]struct{}, len(m.DTypes))
	for _, value := range m.DTypes {
		if !value.Valid() {
			return fmt.Errorf("%w: %s declares invalid dtype", errs.ErrUnsupportedDType, m.TorchOp)
		}
		if _, ok := seen[value]; ok {
			return fmt.Errorf("%w: %s repeats dtype %s", errs.ErrInvalidArgument, m.TorchOp, value)
		}
		seen[value] = struct{}{}
	}
	return nil
}

// PTLayoutSemantics membandingkan tata letak PyTorch dengan GoTorch.
type PTLayoutSemantics struct {
	TorchLayout   PTLayout `json:"torch_layout"`
	GoTorchLayout string   `json:"gotorch_layout"`
	Supported     bool     `json:"supported"`
	Notes         string   `json:"notes,omitempty"`
}

// PTDeviceSemantics membandingkan semantik perangkat PyTorch dengan GoTorch.
type PTDeviceSemantics struct {
	TorchDevice   string `json:"torch_device"`
	GoTorchDevice string `json:"gotorch_device"`
	Supported     bool   `json:"supported"`
	Notes         string `json:"notes,omitempty"`
}

// PTViewSemantics mendefinisikan aturan view dan aliasing PyTorch vs GoTorch.
type PTViewSemantics struct {
	Operation       string `json:"operation"`
	TorchBehavior   string `json:"torch_behavior"`
	GoTorchBehavior string `json:"gotorch_behavior"`
	Compatible      bool   `json:"compatible"`
	Notes           string `json:"notes,omitempty"`
}

// PTBroadcastSemantics mendefinisikan aturan broadcasting PyTorch vs GoTorch.
type PTBroadcastSemantics struct {
	Operation       string `json:"operation"`
	TorchBehavior   string `json:"torch_behavior"`
	GoTorchBehavior string `json:"gotorch_behavior"`
	Compatible      bool   `json:"compatible"`
	Notes           string `json:"notes,omitempty"`
}

// pytorchDTypeMatrix memetakan tipe data PyTorch ke GoTorch.
var pytorchDTypeMatrix = []struct {
	Torch      PTDType
	GoTorch    dtype.DType
	Status     SupportStatus
	Conversion string
}{
	{PTFloat32, dtype.Float32, StatusExperimental, "direct"},
	{PTFloat64, dtype.Float64, StatusExperimental, "direct"},
	{PTFloat16, dtype.Float16, StatusExperimental, "expand to float32 for compute"},
	{PTBFloat16, dtype.BFloat16, StatusExperimental, "expand to float32 for compute"},
	{PTInt8, dtype.Int8, StatusExperimental, "direct"},
	{PTInt16, dtype.Int16, StatusExperimental, "direct"},
	{PTInt32, dtype.Int32, StatusExperimental, "direct"},
	{PTInt64, dtype.Int64, StatusExperimental, "direct"},
	{PTUInt8, dtype.Uint8, StatusExperimental, "direct"},
	{PTBool, dtype.Bool, StatusExperimental, "direct"},
	{PTComplex64, dtype.Complex64, StatusUnsupported, "no compute path"},
	{PTComplex128, dtype.Complex128, StatusUnsupported, "no compute path"},
}

// pytorchOperatorMatrix memetakan operator PyTorch ke operasi GoTorch.
// Hanya subset yang dipetakan secara eksplisit; operator yang tidak terdaftar
// ditolak dengan kesalahan yang dapat ditindaklanjuti.
var pytorchOperatorMatrix = []PTOperatorMapping{
	{
		TorchOp: "torch.add", GoTorchOp: compute.OpAdd, Status: StatusExperimental,
		DTypes:      []dtype.DType{dtype.Float32, dtype.Float64},
		Differences: []string{"PyTorch mengizinkan campuran tipe dengan promosi tipe otomatis; GoTorch tidak ada promosi implisit dan gagal dengan ErrUnsupportedDType pada ketidakcocokan."},
		Tolerance:   ToleranceRef{Operation: compute.OpAdd, DType: "float32"},
	},
	{
		TorchOp: "torch.sub", GoTorchOp: compute.OpSub, Status: StatusExperimental,
		DTypes:      []dtype.DType{dtype.Float32, dtype.Float64},
		Differences: []string{"PyTorch mengizinkan campuran tipe dengan promosi tipe otomatis; GoTorch tidak ada promosi implisit dan gagal dengan ErrUnsupportedDType pada ketidakcocokan."},
		Tolerance:   ToleranceRef{Operation: compute.OpSub, DType: "float32"},
	},
	{
		TorchOp: "torch.mul", GoTorchOp: compute.OpMul, Status: StatusExperimental,
		DTypes:      []dtype.DType{dtype.Float32, dtype.Float64},
		Differences: []string{"PyTorch mengizinkan campuran tipe dengan promosi tipe otomatis; GoTorch tidak ada promosi implisit dan gagal dengan ErrUnsupportedDType pada ketidakcocokan."},
		Tolerance:   ToleranceRef{Operation: compute.OpMul, DType: "float32"},
	},
	{
		TorchOp: "torch.div", GoTorchOp: compute.OpDiv, Status: StatusExperimental,
		DTypes:      []dtype.DType{dtype.Float32, dtype.Float64},
		Differences: []string{"PyTorch mengizinkan campuran tipe dengan promosi tipe otomatis; GoTorch tidak ada promosi implisit dan gagal dengan ErrUnsupportedDType pada ketidakcocokan."},
		Tolerance:   ToleranceRef{Operation: compute.OpDiv, DType: "float32"},
	},
	{
		TorchOp: "torch.neg", GoTorchOp: compute.OpNeg, Status: StatusExperimental,
		DTypes:    []dtype.DType{dtype.Float32, dtype.Float64},
		Tolerance: ToleranceRef{Operation: compute.OpNeg, DType: "float32"},
	},
	{
		TorchOp: "torch.exp", GoTorchOp: compute.OpExp, Status: StatusExperimental,
		DTypes:    []dtype.DType{dtype.Float32, dtype.Float64},
		Tolerance: ToleranceRef{Operation: compute.OpExp, DType: "float32"},
	},
	{
		TorchOp: "torch.log", GoTorchOp: compute.OpLog, Status: StatusExperimental,
		DTypes:    []dtype.DType{dtype.Float32, dtype.Float64},
		Tolerance: ToleranceRef{Operation: compute.OpLog, DType: "float32"},
	},
	{
		TorchOp: "torch.relu", GoTorchOp: nn.OpReLU, Status: StatusExperimental,
		DTypes:    []dtype.DType{dtype.Float32, dtype.Float64},
		Tolerance: ToleranceRef{Operation: nn.OpReLU, DType: "float32"},
	},
	{
		TorchOp: "torch.sigmoid", GoTorchOp: nn.OpSigmoid, Status: StatusExperimental,
		DTypes:    []dtype.DType{dtype.Float32, dtype.Float64},
		Tolerance: ToleranceRef{Operation: nn.OpSigmoid, DType: "float32"},
	},
	{
		TorchOp: "torch.tanh", GoTorchOp: nn.OpTanh, Status: StatusExperimental,
		DTypes:    []dtype.DType{dtype.Float32, dtype.Float64},
		Tolerance: ToleranceRef{Operation: nn.OpTanh, DType: "float32"},
	},
	{
		TorchOp: "torch.sum", GoTorchOp: compute.OpSum, Status: StatusExperimental,
		DTypes:      []dtype.DType{dtype.Float32, dtype.Float64},
		Differences: []string{"PyTorch sum tanpa argumen mengurangi semua dimensi ke skalar; GoTorch OpSum juga mengurangi semua elemen. Urutan reduksi dapat berbeda antar backend, gunakan toleransi bukan perbandingan bitwise."},
		Tolerance:   ToleranceRef{Operation: compute.OpSum, DType: "float32"},
	},
	{
		TorchOp: "torch.mean", GoTorchOp: compute.OpMean, Status: StatusExperimental,
		DTypes:      []dtype.DType{dtype.Float32, dtype.Float64},
		Differences: []string{"PyTorch mean tanpa argumen mengurangi semua dimensi ke skalar; GoTorch OpMean juga mengurangi semua elemen. Urutan reduksi dapat berbeda antar backend, gunakan toleransi bukan perbandingan bitwise."},
		Tolerance:   ToleranceRef{Operation: compute.OpMean, DType: "float32"},
	},
	{
		TorchOp: "torch.matmul", GoTorchOp: compute.OpMatMul, Status: StatusExperimental,
		DTypes:      []dtype.DType{dtype.Float32, dtype.Float64},
		Differences: []string{"PyTorch matmul mendukung batas dan broadcasting matriks; GoTorch OpMatMul hanya menerima input rank-2."},
		Tolerance:   ToleranceRef{Operation: compute.OpMatMul, DType: "float32"},
	},
	{
		TorchOp: "torch.nn.functional.linear", GoTorchOp: nn.OpLinear, Status: StatusExperimental,
		DTypes:      []dtype.DType{dtype.Float32, dtype.Float64},
		Differences: []string{"PyTorch linear mendukung transpose berat dan bias opsional; GoTorch OpLinear membutuhkan validasi eksplisit untuk transpose dan bias."},
		Tolerance:   ToleranceRef{Operation: nn.OpLinear, DType: "float32"},
	},
	{
		TorchOp: "torch.nn.functional.conv2d", GoTorchOp: nn.OpConv2D, Status: StatusExperimental,
		DTypes:      []dtype.DType{dtype.Float32, dtype.Float64},
		Differences: []string{"PyTorch conv2d mendukung berbagai mode padding dan tata letak; GoTorch hanya 2D spasial dengan padding yang terdefinisi secara eksplisit."},
		Tolerance:   ToleranceRef{Operation: nn.OpConv2D, DType: "float32"},
	},
	{
		TorchOp: "torch.nn.functional.max_pool2d", GoTorchOp: nn.OpMaxPool2D, Status: StatusExperimental,
		DTypes:      []dtype.DType{dtype.Float32, dtype.Float64},
		Differences: []string{"PyTorch max_pool2d mendukung padding dan mode hitung yang bervariasi; GoTorch hanya 2D spasial."},
		Tolerance:   ToleranceRef{Operation: nn.OpMaxPool2D, DType: "float32"},
	},
	{
		TorchOp: "torch.nn.functional.avg_pool2d", GoTorchOp: nn.OpAvgPool2D, Status: StatusExperimental,
		DTypes:      []dtype.DType{dtype.Float32, dtype.Float64},
		Differences: []string{"PyTorch avg_pool2d mendukung count_include_pad; GoTorch tidak mendukung count_include_pad=true."},
		Tolerance:   ToleranceRef{Operation: nn.OpAvgPool2D, DType: "float32"},
	},
	{
		TorchOp: "torch.nn.functional.layer_norm", GoTorchOp: nn.OpLayerNorm, Status: StatusExperimental,
		DTypes:    []dtype.DType{dtype.Float32, dtype.Float64},
		Tolerance: ToleranceRef{Operation: nn.OpLayerNorm, DType: "float32"},
	},
	{
		TorchOp: "torch.nn.functional.softmax", GoTorchOp: nn.OpSoftmax, Status: StatusExperimental,
		DTypes:    []dtype.DType{dtype.Float32, dtype.Float64},
		Tolerance: ToleranceRef{Operation: nn.OpSoftmax, DType: "float32"},
	},
	{
		TorchOp: "torch.reshape", GoTorchOp: nn.OpReshape, Status: StatusExperimental,
		DTypes:      []dtype.DType{dtype.Float32, dtype.Float64},
		Differences: []string{"PyTorch reshape mengizinkan -1 untuk dimensi yang disimpulkan; GoTorch Reshape adalah view yang memerlukan input kontigu dan tidak mendukung allowzero."},
		Tolerance:   ToleranceRef{Operation: nn.OpReshape, DType: "float32"},
	},
	{
		TorchOp: "torch.transpose", GoTorchOp: nn.OpTranspose, Status: StatusExperimental,
		DTypes:      []dtype.DType{dtype.Float32, dtype.Float64},
		Differences: []string{"PyTorch transpose menukar dua dimensi apa pun; GoTorch transpose adalah operasi metadata view."},
		Tolerance:   ToleranceRef{Operation: nn.OpTranspose, DType: "float32"},
	},
	{
		TorchOp: "torch.cat", GoTorchOp: nn.OpConcatTime, Status: StatusExperimental,
		DTypes:      []dtype.DType{dtype.Float32, dtype.Float64},
		Differences: []string{"PyTorch cat mendukung sumbu apa pun; GoTorch OpConcatTime hanya sumbu waktu."},
		Tolerance:   ToleranceRef{Operation: nn.OpConcatTime, DType: "float32"},
	},
}

// pytorchLayoutSemantics membandingkan tata letak memori.
var pytorchLayoutSemantics = []PTLayoutSemantics{
	{TorchLayout: PTStrided, GoTorchLayout: "row-major contiguous or strided", Supported: true, Notes: "GoTorch mendukung input berselasar dan output kontigu melalui backend referensi Pure Go."},
	{TorchLayout: PTChannelsLast, GoTorchLayout: "tidak didapat", Supported: false, Notes: "Tata letak channels-last PyTorch tidak memiliki representasi native di GoTorch; konversi harus dilakukan sebelum impor."},
}

// pytorchDeviceSemantics membandingkan semantik perangkat.
var pytorchDeviceSemantics = []PTDeviceSemantics{
	{TorchDevice: "cpu", GoTorchDevice: "cpu", Supported: true, Notes: "GoTorch adalah CPU-first; tidak ada pilihan perangkat implisit."},
	{TorchDevice: "cuda", GoTorchDevice: "tidak didapat", Supported: false, Notes: "Backend GPU GoTorch adalah opsi dengan build tag dan tidak menjalankan kernel pada perangkat fisik."},
	{TorchDevice: "mps", GoTorchDevice: "tidak didapat", Supported: false, Notes: "Tidak ada backend Metal/MPS di GoTorch."},
}

// pytorchViewSemantics membandingkan aturan view dan aliasing.
var pytorchViewSemantics = []PTViewSemantics{
	{Operation: "view", TorchBehavior: "view berbagi penyimpanan dengan base tensor", GoTorchBehavior: "view menyimpan penyimpanan dan aturan aliasing tertulis-timpa", Compatible: true, Notes: "GoTorch view menyimpan penyimpanan; timpa write yang tumpang tindik mengembalikan ErrOverlappingWrite."},
	{Operation: "reshape", TorchBehavior: "view jika memungkinkan, salinan jika perlu", GoTorchBehavior: "view yang memerlukan input kontigu; Reshape tidak mencoba salinan", Compatible: false, Notes: "Reshape PyTorch dapat menghasilkan salinan; GoTorch Reshape gagal pada input non-kontigu."},
	{Operation: "squeeze/unsqueeze", TorchBehavior: "menambah/hapus dimensi 1", GoTorchBehavior: "operasi metadata view", Compatible: true, Notes: "Semantik view setara."},
	{Operation: "in-place (add_)", TorchBehavior: "mengubah tensor tempat", GoTorchBehavior: "tidak ada in-place mutation di API publik Tensor; gunakan output tensor baru", Compatible: false, Notes: "Kode PyTorch yang bergantung pada in-place harus ditulis ulang ke gaya fungsional GoTorch."},
}

// pytorchBroadcastSemantics membandingkan aturan broadcasting.
var pytorchBroadcastSemantics = []PTBroadcastSemantics{
	{Operation: "add/sub/mul/div", TorchBehavior: "broadcasting multidirectional dari dimensi terakhir", GoTorchBehavior: "baseline broadcasting multidirectional untuk Add/Sub/Mul/Div", Compatible: true, Notes: "Baseline broadcasting dianggap setara untuk operator elemenwise yang didukung."},
	{Operation: "matmul", TorchBehavior: "broadcasting batas matriks", GoTorchBehavior: "hanya input rank-2, tidak ada broadcasting batas", Compatible: false, Notes: "Konverter PyTorch harus memastikan input matmul adalah rank-2 sebelum impor."},
}

// validatePytorchOperatorMatrix memeriksa konsistensi matriks operator PyTorch.
func validatePytorchOperatorMatrix() error {
	if len(pytorchOperatorMatrix) == 0 {
		return fmt.Errorf("%w: PyTorch operator matrix is empty", errs.ErrInvalidState)
	}
	seen := make(map[string]struct{}, len(pytorchOperatorMatrix))
	for i, entry := range pytorchOperatorMatrix {
		if err := entry.Validate(); err != nil {
			return fmt.Errorf("entry %d: %w", i, err)
		}
		if _, ok := seen[entry.TorchOp]; ok {
			return fmt.Errorf("%w: duplicate PyTorch operator %q", errs.ErrInvalidArgument, entry.TorchOp)
		}
		seen[entry.TorchOp] = struct{}{}
	}
	return nil
}

// PTOperators mengembalikan salinan pemetaan operator PyTorch.
func PTOperators() []PTOperatorMapping {
	result := make([]PTOperatorMapping, len(pytorchOperatorMatrix))
	for i, entry := range pytorchOperatorMatrix {
		result[i] = entry
		result[i].DTypes = append([]dtype.DType(nil), entry.DTypes...)
		result[i].Differences = append([]string(nil), entry.Differences...)
	}
	return result
}

// PTLayouts mengembalikan salinan semantik tata letak.
func PTLayouts() []PTLayoutSemantics {
	result := make([]PTLayoutSemantics, len(pytorchLayoutSemantics))
	copy(result, pytorchLayoutSemantics)
	return result
}

// PTDevices mengembalikan salinan semantik perangkat.
func PTDevices() []PTDeviceSemantics {
	result := make([]PTDeviceSemantics, len(pytorchDeviceSemantics))
	copy(result, pytorchDeviceSemantics)
	return result
}

// PTViews mengembalikan salinan semantik view.
func PTViews() []PTViewSemantics {
	result := make([]PTViewSemantics, len(pytorchViewSemantics))
	copy(result, pytorchViewSemantics)
	return result
}

// PTBroadcasts mengembalikan salinan semantik broadcasting.
func PTBroadcasts() []PTBroadcastSemantics {
	result := make([]PTBroadcastSemantics, len(pytorchBroadcastSemantics))
	copy(result, pytorchBroadcastSemantics)
	return result
}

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
