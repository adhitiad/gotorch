// Package cabi mengimplementasikan inti flat C ABI GoTorch untuk ekspor FFI
// opt-in (ADR-0024, diperluas ADR-0025: ABI v2). Inti ini murni Go tanpa cgo:
// seluruh logika validasi, tabel handle, model error, dan dispatch operasi
// berjalan di sini; lapisan cgo yang tipis (cmd/gotorch-cabi, build tag
// gotorch_cabi) hanya menerjemahkan pointer/argumen C ke pemanggilan fungsi
// package ini.
//
// Kontrak v2 (lihat ADR-0025 dan src/cabi/gotorch.h):
//   - dtype float32 dan float64; fungsi bertipe ber-sufiks _f32/_f64.
//   - Operasi biner elementwise mengikuti kontrak broadcast compute
//     (shape kanan-rata; setiap dimensi sama atau salah satu 1).
//   - Graph: konstruksi (add_value/add_node dengan kode op tertutup) +
//     eksekusi dengan bind input tensor dan ekstraksi output sebagai handle
//     baru; cache kompilasi per handle graph (ADR-0025 keputusan 5).
//   - Handle opaque uint64; 0 = handle null/gagal. Setiap handle bukan-nol
//     WAJIB dibebaskan tepat sekali via TensorFree/GraphFree; GoTorch tidak
//     pernah membebaskannya sendiri.
//   - Semua buffer disalin melintasi batas ABI (tidak ada aliasing/pin);
//     tensor input graph dipinjam selama panggilan execute sinkron.
//   - Panggilan aman untuk konkuren dari banyak thread OS (tabel handle
//     ber-mutex; eksekusi satu graph diserialisasi internal). v1/v2 tanpa
//     cancellation (panggilan sinkron sampai selesai).
package cabi

import (
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Kode error ABI (dicerminkan di src/cabi/gotorch.h). GT_OK = 0; sisanya
// negatif. Fungsi yang mengembalikan handle memakai 0 sebagai tanda gagal.
const (
	CodeOK            int32 = 0
	CodeInvalidArg    int32 = -1
	CodeInvalidHandle int32 = -2
	CodeSizeLimit     int32 = -3
	CodeShapeMismatch int32 = -4
	CodeUnsupported   int32 = -5
	CodeBackend       int32 = -6
	CodePanic         int32 = -7
	CodeInternal      int32 = -8
	CodeDTypeMismatch int32 = -9
)

// AbiVersion adalah versi ABI terpack: major*10000 + minor*100 + patch.
// v2.0.0 = 20000 (ADR-0025). Dalam major 2 perubahan hanya aditif.
const AbiVersion int32 = 20000

const (
	// MaxTensorElements batas elemen tensor dari input C tidak tepercaya
	// (2^28 elemen = 1 GiB float32) sebelum alokasi apa pun.
	MaxTensorElements int64 = 1 << 28
	// MaxShapeRank mencerminkan batas rank serialisasi IR compiler.
	MaxShapeRank = 32
	// MaxShapeBufferCap batas kewajaran cap buffer shape dari C (hindari
	// header slice absurd sebelum validasi rank).
	MaxShapeBufferCap = 1 << 20
)

// Kode dtype sisi C (enum GT_DTYPE_* di gotorch.h).
const (
	DtypeFloat32 = 0
	DtypeFloat64 = 1
)

// DtypeFromCode memetakan kode dtype C ke dtype.DType.
func DtypeFromCode(code int32) (dtype.DType, int32) {
	switch code {
	case DtypeFloat32:
		return dtype.Float32, CodeOK
	case DtypeFloat64:
		return dtype.Float64, CodeOK
	default:
		SetLastError("unknown dtype code %d", code)
		return dtype.Invalid, CodeInvalidArg
	}
}

// validateShape memvalidasi array dimensi dari input C yang tidak tepercaya:
// batas rank, dimensi positif, dan hasil kali elemen aman-overflow yang
// dibatasi MaxTensorElements. Mengembalikan jumlah elemen saat sukses.
func validateShape(dims []int32) (int64, int32) {
	if len(dims) == 0 || len(dims) > MaxShapeRank {
		return 0, CodeInvalidArg
	}
	product := int64(1)
	for _, d := range dims {
		if d < 1 {
			return 0, CodeInvalidArg
		}
		// product <= MaxTensorElements dan d <= MaxInt32 menjamin
		// product*d tidak overflow int64 sebelum pemeriksaan batas.
		product *= int64(d)
		if product > MaxTensorElements {
			return 0, CodeSizeLimit
		}
	}
	if product < 1 {
		return 0, CodeInvalidArg
	}
	return product, CodeOK
}

// cabiFloat adalah constraint elemen float yang didukung ABI v2; keduanya
// anggota eksak tensor.Element sehingga tensor.From/Read[T] dapat dipakai.
type cabiFloat interface {
	float32 | float64
}

// fromTyped membuat tensor dari salinan buffer pemanggil dan mendaftarkan
// handle-nya. values panjangnya harus sama dengan hasil kali dims.
func fromTyped[T cabiFloat](values []T, dims []int32, dt dtype.DType) (uint64, int32) {
	clearLastError()
	count, code := validateShape(dims)
	if code != CodeOK {
		SetLastError("invalid shape: rank %d outside 1..%d or non-positive dimension", len(dims), MaxShapeRank)
		return 0, code
	}
	if int64(len(values)) != count {
		SetLastError("value count %d does not match shape element count %d", len(values), count)
		return 0, CodeInvalidArg
	}
	shape := make([]int64, len(dims))
	for i, d := range dims {
		shape[i] = int64(d)
	}
	t, err := tensor.From(values, shape...)
	if err != nil {
		SetLastError("allocate tensor: %v", err)
		return 0, CodeInternal
	}
	return handles.add(t), CodeOK
}

// TensorFromF32 menyalin values ke tensor float32 baru dengan shape dims.
// Mengembalikan (handle, code); handle 0 pada gagal.
func TensorFromF32(values []float32, dims []int32) (uint64, int32) {
	return fromTyped(values, dims, dtype.Float32)
}

// TensorFromF64 menyalin values ke tensor float64 baru dengan shape dims.
func TensorFromF64(values []float64, dims []int32) (uint64, int32) {
	return fromTyped(values, dims, dtype.Float64)
}

// requireAny mengambil tensor di balik handle tanpa pemeriksaan dtype.
func requireAny(handle uint64) (*tensor.Tensor, int32) {
	if handle == 0 {
		SetLastError("null tensor handle")
		return nil, CodeInvalidHandle
	}
	t, ok := getTensor(handle)
	if !ok {
		SetLastError("unknown or freed tensor handle %d", handle)
		return nil, CodeInvalidHandle
	}
	return t, CodeOK
}

// requireTensor mengambil tensor handle dan memverifikasi dtype yang diminta;
// mismatch mengembalikan CodeDTypeMismatch (bukan error handle).
func requireTensor(handle uint64, dt dtype.DType) (*tensor.Tensor, int32) {
	t, code := requireAny(handle)
	if code != CodeOK {
		return nil, code
	}
	meta, err := t.Metadata()
	if err != nil {
		SetLastError("tensor metadata: %v", err)
		return nil, CodeInternal
	}
	if meta.DType() != dt {
		SetLastError("tensor handle %d is not %s", handle, dt)
		return nil, CodeDTypeMismatch
	}
	return t, CodeOK
}

// tensorNumel mengembalikan jumlah elemen tensor dengan matematika aman-overflow
// dari shape.Shape (bukan produk manual).
func tensorNumel(meta tensor.Metadata) (int64, int32) {
	n, err := meta.Shape().Numel()
	if err != nil {
		SetLastError("tensor shape numel: %v", err)
		return 0, CodeInternal
	}
	return n, CodeOK
}

// TensorFree membebaskan tensor atau graph di balik handle. Handle graph
// value dibebaskan otomatis bersama graph-nya (GraphFree); membebaskannya
// langsung mengembalikan CodeInvalidArg. Double-free dan handle tidak dikenal
// mengembalikan CodeInvalidHandle tanpa crash.
func TensorFree(handle uint64) int32 {
	clearLastError()
	if handle == 0 {
		SetLastError("null handle")
		return CodeInvalidHandle
	}
	obj, ok := handles.get(handle)
	if !ok {
		SetLastError("unknown or freed handle %d", handle)
		return CodeInvalidHandle
	}
	switch o := obj.(type) {
	case *tensor.Tensor:
		_, _ = handles.remove(handle)
		if err := o.Close(); err != nil {
			SetLastError("close tensor: %v", err)
			return CodeInternal
		}
		return CodeOK
	case *graphState:
		_, _ = handles.remove(handle)
		freeGraphState(o)
		return CodeOK
	default:
		SetLastError("handle %d is a graph value; graph values are freed with their graph", handle)
		return CodeInvalidArg
	}
}

// TensorSize mengembalikan jumlah elemen tensor (>= 1) atau kode error.
func TensorSize(handle uint64) (int64, int32) {
	clearLastError()
	t, code := requireAny(handle)
	if code != CodeOK {
		return 0, code
	}
	meta, err := t.Metadata()
	if err != nil {
		SetLastError("tensor metadata: %v", err)
		return 0, CodeInternal
	}
	n, code := tensorNumel(meta)
	if code != CodeOK {
		return 0, code
	}
	return n, CodeOK
}

// TensorNDim mengembalikan rank tensor (>= 1) atau kode error negatif.
func TensorNDim(handle uint64) (int32, int32) {
	clearLastError()
	t, code := requireAny(handle)
	if code != CodeOK {
		return 0, code
	}
	meta, err := t.Metadata()
	if err != nil {
		SetLastError("tensor metadata: %v", err)
		return 0, CodeInternal
	}
	return int32(meta.Shape().Rank()), CodeOK
}

// TensorShape menyalin shape tensor ke out (panjang out harus >= rank).
// Mengembalikan rank tertulis atau kode error.
func TensorShape(handle uint64, out []int32) (int32, int32) {
	clearLastError()
	t, code := requireAny(handle)
	if code != CodeOK {
		return 0, code
	}
	meta, err := t.Metadata()
	if err != nil {
		SetLastError("tensor metadata: %v", err)
		return 0, CodeInternal
	}
	dims := meta.Shape().Dims()
	rank := len(dims)
	if len(out) < rank {
		SetLastError("shape buffer length %d < tensor rank %d", len(out), rank)
		return 0, CodeInvalidArg
	}
	for i, d := range dims {
		out[i] = int32(d)
	}
	return int32(rank), CodeOK
}

// toTyped menyalin isi tensor ke buffer out milik pemanggil (panjang out
// harus >= jumlah elemen; dtype tensor harus dt).
func toTyped[T cabiFloat](handle uint64, out []T, dt dtype.DType) int32 {
	clearLastError()
	t, code := requireTensor(handle, dt)
	if code != CodeOK {
		return code
	}
	meta, err := t.Metadata()
	if err != nil {
		SetLastError("tensor metadata: %v", err)
		return CodeInternal
	}
	n, code := tensorNumel(meta)
	if code != CodeOK {
		return code
	}
	if int64(len(out)) < n {
		SetLastError("output buffer length %d < tensor element count %d", len(out), n)
		return CodeInvalidArg
	}
	vals, rerr := tensor.Read[T](t)
	if rerr != nil {
		SetLastError("read tensor: %v", rerr)
		return CodeInternal
	}
	copy(out, vals)
	return CodeOK
}

// TensorToF32 menyalin isi tensor float32 ke buffer out milik pemanggil.
func TensorToF32(handle uint64, out []float32) int32 {
	return toTyped(handle, out, dtype.Float32)
}

// TensorToF64 menyalin isi tensor float64 ke buffer out milik pemanggil.
func TensorToF64(handle uint64, out []float64) int32 {
	return toTyped(handle, out, dtype.Float64)
}
