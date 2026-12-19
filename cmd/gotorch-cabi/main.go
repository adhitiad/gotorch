//go:build gotorch_cabi

// Command gotorch-cabi adalah lapisan cgo tipis untuk shared library flat C
// ABI GoTorch yang opt-in (ADR-0024, surface v2 menurut ADR-0025). Seluruh
// logika ada di src/cabi (murni Go, tanpa tag); file ini hanya menerjemahkan
// argumen/pointer C menjadi panggilan package itu, memvalidasi pointer/batas
// dari C sebelum slicing, dan menjamin panic tidak pernah melintasi batas ABI.
//
// Build:
//
//	go build -tags gotorch_cabi -buildmode=c-shared -o gotorch_cabi ./cmd/gotorch-cabi
//
// Konsumen C memakai src/cabi/gotorch.h sebagai kontrak stabil. Ekspor graph
// ada di graph.go (file ini + graph.go = surface v2).
package main

/*
#include <stdint.h>
*/
import "C"

import (
	"unsafe"

	"github.com/adhitiad/gotorch/src/cabi"
)

// recoverPanic adalah pola defer standar shim: panic yang terjadi di dalam
// GoTorch dicatat sebagai GT_ERR_PANIC dan nilai keluaran dipulihkan ke
// tanda gagal (handle 0 / kode error), tidak pernah diteruskan ke C.
func recoverPanic(fail func()) {
	if r := recover(); r != nil {
		cabi.RecordPanic(r)
		fail()
	}
}

//export gotorch_abi_version
func gotorch_abi_version() C.int32_t {
	return C.int32_t(cabi.AbiVersion)
}

//export gotorch_last_error
func gotorch_last_error(buf *C.char, cap C.int32_t) (written C.int32_t) {
	written = C.int32_t(cabi.CodePanic)
	defer recoverPanic(func() { written = C.int32_t(cabi.CodePanic) })
	if buf == nil || cap < 0 || cap > cabi.MaxShapeBufferCap {
		cabi.SetLastError("invalid last_error buffer (buf nil, cap %d, max %d)", cap, cabi.MaxShapeBufferCap)
		return C.int32_t(cabi.CodeInvalidArg)
	}
	if cap == 0 {
		return 0
	}
	dst := unsafe.Slice((*byte)(unsafe.Pointer(buf)), int(cap))
	msg := cabi.LastErrorSnapshot()
	// Tulis paling banyak len(dst)-1 byte + NUL terminator (kontrak header).
	n := len(msg)
	if n > len(dst)-1 {
		n = len(dst) - 1
	}
	copy(dst, msg[:n])
	dst[n] = 0
	return C.int32_t(n)
}

//export gotorch_tensor_from_f32
func gotorch_tensor_from_f32(data *C.float, n C.int64_t, dims *C.int32_t, ndim C.int32_t) (handle C.uint64_t) {
	handle = 0
	defer recoverPanic(func() { handle = 0 })
	if ndim < 1 || ndim > cabi.MaxShapeRank {
		cabi.SetLastError("ndim %d outside 1..%d", ndim, cabi.MaxShapeRank)
		return 0
	}
	nEl := int64(n)
	if nEl < 1 || nEl > cabi.MaxTensorElements {
		cabi.SetLastError("element count %d outside 1..%d", nEl, cabi.MaxTensorElements)
		return 0
	}
	if data == nil || dims == nil {
		cabi.SetLastError("null data or dims pointer")
		return 0
	}
	// C.float/C.int32_t memiliki representasi identik dengan float32/int32;
	// reinterpretasi pointer menghindari salinan tambahan (zero-copy).
	values := unsafe.Slice((*float32)(unsafe.Pointer(data)), nEl)
	shape := unsafe.Slice((*int32)(unsafe.Pointer(dims)), int(ndim))
	h, code := cabi.TensorFromF32(values, shape)
	if code != cabi.CodeOK {
		return 0
	}
	return C.uint64_t(h)
}

//export gotorch_tensor_from_f64
func gotorch_tensor_from_f64(data *C.double, n C.int64_t, dims *C.int32_t, ndim C.int32_t) (handle C.uint64_t) {
	handle = 0
	defer recoverPanic(func() { handle = 0 })
	if ndim < 1 || ndim > cabi.MaxShapeRank {
		cabi.SetLastError("ndim %d outside 1..%d", ndim, cabi.MaxShapeRank)
		return 0
	}
	nEl := int64(n)
	if nEl < 1 || nEl > cabi.MaxTensorElements {
		cabi.SetLastError("element count %d outside 1..%d", nEl, cabi.MaxTensorElements)
		return 0
	}
	if data == nil || dims == nil {
		cabi.SetLastError("null data or dims pointer")
		return 0
	}
	values := unsafe.Slice((*float64)(unsafe.Pointer(data)), nEl)
	shape := unsafe.Slice((*int32)(unsafe.Pointer(dims)), int(ndim))
	h, code := cabi.TensorFromF64(values, shape)
	if code != cabi.CodeOK {
		return 0
	}
	return C.uint64_t(h)
}

//export gotorch_tensor_free
func gotorch_tensor_free(handle C.uint64_t) (code C.int32_t) {
	code = C.int32_t(cabi.CodePanic)
	defer recoverPanic(func() { code = C.int32_t(cabi.CodePanic) })
	return C.int32_t(cabi.TensorFree(uint64(handle)))
}

//export gotorch_tensor_to_f32
func gotorch_tensor_to_f32(handle C.uint64_t, out *C.float, cap C.int64_t) (code C.int32_t) {
	code = C.int32_t(cabi.CodePanic)
	defer recoverPanic(func() { code = C.int32_t(cabi.CodePanic) })
	capEl := int64(cap)
	if out == nil || capEl < 0 || capEl > cabi.MaxTensorElements {
		cabi.SetLastError("invalid output buffer (nil=%v, cap %d)", out == nil, capEl)
		return C.int32_t(cabi.CodeInvalidArg)
	}
	buf := unsafe.Slice((*float32)(unsafe.Pointer(out)), capEl)
	return C.int32_t(cabi.TensorToF32(uint64(handle), buf))
}

//export gotorch_tensor_to_f64
func gotorch_tensor_to_f64(handle C.uint64_t, out *C.double, cap C.int64_t) (code C.int32_t) {
	code = C.int32_t(cabi.CodePanic)
	defer recoverPanic(func() { code = C.int32_t(cabi.CodePanic) })
	capEl := int64(cap)
	if out == nil || capEl < 0 || capEl > cabi.MaxTensorElements {
		cabi.SetLastError("invalid output buffer (nil=%v, cap %d)", out == nil, capEl)
		return C.int32_t(cabi.CodeInvalidArg)
	}
	buf := unsafe.Slice((*float64)(unsafe.Pointer(out)), capEl)
	return C.int32_t(cabi.TensorToF64(uint64(handle), buf))
}

//export gotorch_tensor_ndim
func gotorch_tensor_ndim(handle C.uint64_t) (ndim C.int32_t) {
	ndim = C.int32_t(cabi.CodePanic)
	defer recoverPanic(func() { ndim = C.int32_t(cabi.CodePanic) })
	v, code := cabi.TensorNDim(uint64(handle))
	if code != cabi.CodeOK {
		return C.int32_t(code)
	}
	return C.int32_t(v)
}

//export gotorch_tensor_shape
func gotorch_tensor_shape(handle C.uint64_t, dims *C.int32_t, cap C.int32_t) (written C.int32_t) {
	written = C.int32_t(cabi.CodePanic)
	defer recoverPanic(func() { written = C.int32_t(cabi.CodePanic) })
	capEl := int64(cap)
	if dims == nil || capEl < 0 || capEl > cabi.MaxShapeBufferCap {
		cabi.SetLastError("invalid shape buffer (nil=%v, cap %d)", dims == nil, capEl)
		return C.int32_t(cabi.CodeInvalidArg)
	}
	buf := unsafe.Slice((*int32)(unsafe.Pointer(dims)), capEl)
	v, code := cabi.TensorShape(uint64(handle), buf)
	if code != cabi.CodeOK {
		return C.int32_t(code)
	}
	return C.int32_t(v)
}

//export gotorch_tensor_size
func gotorch_tensor_size(handle C.uint64_t) (size C.int64_t) {
	size = C.int64_t(cabi.CodePanic)
	defer recoverPanic(func() { size = C.int64_t(cabi.CodePanic) })
	v, code := cabi.TensorSize(uint64(handle))
	if code != cabi.CodeOK {
		return C.int64_t(code)
	}
	return C.int64_t(v)
}

// binOpExport adalah pola bersama untuk ekspor operasi biner (panic → 0).
func binOpExport(a, b C.uint64_t, run func(uint64, uint64) (uint64, int32)) (handle C.uint64_t) {
	handle = 0
	defer recoverPanic(func() { handle = 0 })
	h, code := run(uint64(a), uint64(b))
	if code != cabi.CodeOK {
		return 0
	}
	return C.uint64_t(h)
}

// unOpExport adalah pola bersama untuk ekspor operasi unary (panic → 0).
func unOpExport(a C.uint64_t, run func(uint64) (uint64, int32)) (handle C.uint64_t) {
	handle = 0
	defer recoverPanic(func() { handle = 0 })
	h, code := run(uint64(a))
	if code != cabi.CodeOK {
		return 0
	}
	return C.uint64_t(h)
}

// Operasi float32 (broadcast shape sesuai kontrak compute v2).
//
//export gotorch_add_f32
func gotorch_add_f32(a, b C.uint64_t) C.uint64_t { return binOpExport(a, b, cabi.AddF32) }

//export gotorch_sub_f32
func gotorch_sub_f32(a, b C.uint64_t) C.uint64_t { return binOpExport(a, b, cabi.SubF32) }

//export gotorch_mul_f32
func gotorch_mul_f32(a, b C.uint64_t) C.uint64_t { return binOpExport(a, b, cabi.MulF32) }

//export gotorch_div_f32
func gotorch_div_f32(a, b C.uint64_t) C.uint64_t { return binOpExport(a, b, cabi.DivF32) }

//export gotorch_relu_f32
func gotorch_relu_f32(a C.uint64_t) C.uint64_t { return unOpExport(a, cabi.ReluF32) }

//export gotorch_sigmoid_f32
func gotorch_sigmoid_f32(a C.uint64_t) C.uint64_t { return unOpExport(a, cabi.SigmoidF32) }

//export gotorch_tanh_f32
func gotorch_tanh_f32(a C.uint64_t) C.uint64_t { return unOpExport(a, cabi.TanhF32) }

//export gotorch_matmul_f32
func gotorch_matmul_f32(a, b C.uint64_t) C.uint64_t { return binOpExport(a, b, cabi.MatMulF32) }

// Operasi float64.

//export gotorch_add_f64
func gotorch_add_f64(a, b C.uint64_t) C.uint64_t { return binOpExport(a, b, cabi.AddF64) }

//export gotorch_sub_f64
func gotorch_sub_f64(a, b C.uint64_t) C.uint64_t { return binOpExport(a, b, cabi.SubF64) }

//export gotorch_mul_f64
func gotorch_mul_f64(a, b C.uint64_t) C.uint64_t { return binOpExport(a, b, cabi.MulF64) }

//export gotorch_div_f64
func gotorch_div_f64(a, b C.uint64_t) C.uint64_t { return binOpExport(a, b, cabi.DivF64) }

//export gotorch_relu_f64
func gotorch_relu_f64(a C.uint64_t) C.uint64_t { return unOpExport(a, cabi.ReluF64) }

//export gotorch_sigmoid_f64
func gotorch_sigmoid_f64(a C.uint64_t) C.uint64_t { return unOpExport(a, cabi.SigmoidF64) }

//export gotorch_tanh_f64
func gotorch_tanh_f64(a C.uint64_t) C.uint64_t { return unOpExport(a, cabi.TanhF64) }

//export gotorch_matmul_f64
func gotorch_matmul_f64(a, b C.uint64_t) C.uint64_t { return binOpExport(a, b, cabi.MatMulF64) }

func main() {}
