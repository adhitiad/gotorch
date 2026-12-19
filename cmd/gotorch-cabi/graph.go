//go:build gotorch_cabi

// Ekspor graph untuk shared library C ABI v2 (ADR-0025 keputusan 4-5).
// Sama seperti main.go: lapisan tipis di atas src/cabi; validasi pointer dan
// batas dilakukan sebelum slicing, panic dicatat sebagai GT_ERR_PANIC.
package main

/*
#include <stdint.h>
*/
import "C"

import (
	"unsafe"

	"github.com/adhitiad/gotorch/src/cabi"
)

// cStringBounded menyalin C string dengan batas aman: pemindaian byte demi
// byte berhenti pada NUL atau setelah max+1 byte (input tak tepercaya tidak
// pernah dikonversi tanpa batas). Mengembalikan code error bila terlalu
// panjang.
func cStringBounded(p *C.char, max int) (string, int32) {
	if p == nil {
		cabi.SetLastError("null string pointer")
		return "", cabi.CodeInvalidArg
	}
	buf := make([]byte, 0, max+1)
	src := unsafe.Pointer(p)
	for i := 0; i <= max; i++ {
		b := *(*byte)(unsafe.Add(src, i))
		if b == 0 {
			return string(buf), cabi.CodeOK
		}
		buf = append(buf, b)
	}
	cabi.SetLastError("string longer than %d bytes", max)
	return "", cabi.CodeInvalidArg
}

//export gotorch_graph_new
func gotorch_graph_new(name *C.char) (handle C.uint64_t) {
	handle = 0
	defer recoverPanic(func() { handle = 0 })
	nameStr, code := cStringBounded(name, cabi.MaxGraphNameBytes)
	if code != cabi.CodeOK {
		return 0
	}
	h, code := cabi.GraphNew(nameStr)
	if code != cabi.CodeOK {
		return 0
	}
	return C.uint64_t(h)
}

//export gotorch_graph_add_value
func gotorch_graph_add_value(graph C.uint64_t, dtypeCode C.int32_t, dims *C.int32_t, ndim C.int32_t) (handle C.uint64_t) {
	handle = 0
	defer recoverPanic(func() { handle = 0 })
	if ndim < 1 || ndim > cabi.MaxShapeRank {
		cabi.SetLastError("ndim %d outside 1..%d", ndim, cabi.MaxShapeRank)
		return 0
	}
	if dims == nil {
		cabi.SetLastError("null dims pointer")
		return 0
	}
	shape := unsafe.Slice((*int32)(unsafe.Pointer(dims)), int(ndim))
	h, code := cabi.GraphAddValue(uint64(graph), int32(dtypeCode), shape)
	if code != cabi.CodeOK {
		return 0
	}
	return C.uint64_t(h)
}

//export gotorch_graph_add_node
func gotorch_graph_add_node(graph C.uint64_t, opCode C.int32_t, inValues *C.uint64_t, n C.int32_t) (handle C.uint64_t) {
	handle = 0
	defer recoverPanic(func() { handle = 0 })
	if n < 0 {
		cabi.SetLastError("negative input count %d", n)
		return 0
	}
	if n > cabi.MaxGraphValues {
		cabi.SetLastError("input count %d exceeds %d", n, cabi.MaxGraphValues)
		return 0
	}
	if n > 0 && inValues == nil {
		cabi.SetLastError("null in_values pointer with n=%d", n)
		return 0
	}
	var inputs []uint64
	if n > 0 {
		inputs = unsafe.Slice((*uint64)(unsafe.Pointer(inValues)), int(n))
	}
	h, code := cabi.GraphAddNode(uint64(graph), int32(opCode), inputs)
	if code != cabi.CodeOK {
		return 0
	}
	return C.uint64_t(h)
}

//export gotorch_graph_execute
func gotorch_graph_execute(graph C.uint64_t, inValues *C.uint64_t, inTensors *C.uint64_t, nIn C.int32_t, outValues *C.uint64_t, outHandles *C.uint64_t, nOut C.int32_t) (code C.int32_t) {
	code = C.int32_t(cabi.CodePanic)
	defer recoverPanic(func() { code = C.int32_t(cabi.CodePanic) })
	if nIn < 0 || nOut < 0 {
		cabi.SetLastError("negative count (nIn %d, nOut %d)", nIn, nOut)
		return C.int32_t(cabi.CodeInvalidArg)
	}
	if nIn > cabi.MaxGraphValues || nOut > cabi.MaxGraphValues {
		cabi.SetLastError("count in=%d out=%d exceeds %d", nIn, nOut, cabi.MaxGraphValues)
		return C.int32_t(cabi.CodeInvalidArg)
	}
	if (nIn > 0 && (inValues == nil || inTensors == nil)) || (nOut > 0 && (outValues == nil || outHandles == nil)) {
		cabi.SetLastError("null array pointer with non-zero count")
		return C.int32_t(cabi.CodeInvalidArg)
	}
	var iv, it, ov []uint64
	if nIn > 0 {
		iv = unsafe.Slice((*uint64)(unsafe.Pointer(inValues)), int(nIn))
		it = unsafe.Slice((*uint64)(unsafe.Pointer(inTensors)), int(nIn))
	}
	if nOut > 0 {
		ov = unsafe.Slice((*uint64)(unsafe.Pointer(outValues)), int(nOut))
	}
	outH, execCode := cabi.GraphExecute(uint64(graph), iv, it, ov)
	if execCode != cabi.CodeOK {
		return C.int32_t(execCode)
	}
	dst := unsafe.Slice((*uint64)(unsafe.Pointer(outHandles)), int(nOut))
	if len(outH) != len(dst) {
		cabi.SetLastError("internal handle count mismatch")
		return C.int32_t(cabi.CodeInternal)
	}
	copy(dst, outH)
	return C.int32_t(cabi.CodeOK)
}

//export gotorch_graph_free
func gotorch_graph_free(graph C.uint64_t) (code C.int32_t) {
	code = C.int32_t(cabi.CodePanic)
	defer recoverPanic(func() { code = C.int32_t(cabi.CodePanic) })
	// TensorFree menangani type-switch: handle graph melepas executor/registry
	// dan membatalkan seluruh handle value graph itu.
	return C.int32_t(cabi.TensorFree(uint64(graph)))
}
