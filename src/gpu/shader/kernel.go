// Package shader menyediakan IR kernel GPU portabel untuk subset deklaratif
// operasi compiler.Graph, lowering graph-IR menjadi kernel, serta emitter WGSL
// dan SPIR-V murni Go tanpa CGo. Paket ini tidak mengeksekusi shader; eksekusi
// fisik dilakukan runtime opsional seperti src/gpu/vulkan.
package shader

import (
	"fmt"
	"math"
	"strings"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// Op adalah operasi kernel yang didukung emitter WGSL/SPIR-V.
type Op string

const (
	OpAdd     Op = "add"
	OpSub     Op = "sub"
	OpMul     Op = "mul"
	OpDiv     Op = "div"
	OpRelu    Op = "relu"
	OpSigmoid Op = "sigmoid"
	OpTanh    Op = "tanh"
	OpExp     Op = "exp"
	OpLog     Op = "log"
	OpSqrt    Op = "sqrt"
	OpSum     Op = "sum"
	OpMean    Op = "mean"
	OpMatMul  Op = "matmul"
)

// MaxRank dan MaxKernelElements membatasi kompleksitas indexing shader dan
// ukuran penyimpanan 32-bit yang dapat dialamatkan storage buffer.
const (
	MaxRank           = 8
	MaxKernelElements = int64(1 << 28)
)

// Access menyatakan akses binding shader terhadap storage buffer.
type Access uint8

const (
	AccessInvalid Access = iota
	AccessRead
	AccessWrite
)

func (a Access) String() string {
	switch a {
	case AccessRead:
		return "read"
	case AccessWrite:
		return "read_write"
	default:
		return "invalid"
	}
}

// Binding mendeskripsikan satu storage buffer pada urutan @binding(i) untuk
// WGSL dan set=0 binding=i untuk SPIR-V. Shape harus non-nil; shape kosong
// menandai skalar rank-0.
type Binding struct {
	Name   string
	Access Access
	DType  dtype.DType
	Shape  []int64
}

// Kernel adalah satu compute shader portabel. Output menunjuk indeks binding
// write-only; seluruh binding lain read-only. Ukuran workgroup dan jumlah
// dispatch diturunkan dari Op dan shape, bukan dari input pemanggil.
type Kernel struct {
	Name     string
	Op       Op
	Bindings []Binding
	Output   int
}

func (op Op) valid() bool {
	switch op {
	case OpAdd, OpSub, OpMul, OpDiv, OpRelu, OpSigmoid, OpTanh, OpExp, OpLog, OpSqrt,
		OpSum, OpMean, OpMatMul:
		return true
	default:
		return false
	}
}

// IsElementwiseBinary melaporkan apakah op memiliki dua input seukuran hasil
// broadcast.
func (op Op) IsElementwiseBinary() bool {
	switch op {
	case OpAdd, OpSub, OpMul, OpDiv:
		return true
	default:
		return false
	}
}

// IsElementwiseUnary melaporkan apakah op memiliki satu input berbentuk sama
// dengan output.
func (op Op) IsElementwiseUnary() bool {
	switch op {
	case OpRelu, OpSigmoid, OpTanh, OpExp, OpLog, OpSqrt:
		return true
	default:
		return false
	}
}

// IsReduction melaporkan apakah op mereduksi seluruh elemen menjadi skalar.
func (op Op) IsReduction() bool { return op == OpSum || op == OpMean }

// IsElementwise melaporkan binary atau unary elementwise.
func (op Op) IsElementwise() bool { return op.IsElementwiseBinary() || op.IsElementwiseUnary() }

// ParseOp memetakan nama op runtime ke Op.
func ParseOp(name string) (Op, bool) {
	op := Op(name)
	return op, op.valid()
}

// NewElementwiseKernel membuat kernel biner dengan broadcast right-aligned.
func NewElementwiseKernel(name string, op Op, aShape, bShape, outShape []int64) (Kernel, error) {
	if !op.IsElementwiseBinary() {
		return Kernel{}, fmt.Errorf("%w: op %q is not binary elementwise", errs.ErrInvalidArgument, op)
	}
	k := Kernel{
		Name: name,
		Op:   op,
		Bindings: []Binding{
			{Name: "a", Access: AccessRead, DType: dtype.Float32, Shape: cloneShape(aShape)},
			{Name: "b", Access: AccessRead, DType: dtype.Float32, Shape: cloneShape(bShape)},
			{Name: "out", Access: AccessWrite, DType: dtype.Float32, Shape: cloneShape(outShape)},
		},
		Output: 2,
	}
	if err := k.Validate(); err != nil {
		return Kernel{}, err
	}
	return k, nil
}

// NewUnaryKernel membuat kernel elementwise unary.
func NewUnaryKernel(name string, op Op, inShape, outShape []int64) (Kernel, error) {
	if !op.IsElementwiseUnary() {
		return Kernel{}, fmt.Errorf("%w: op %q is not unary elementwise", errs.ErrInvalidArgument, op)
	}
	k := Kernel{
		Name: name,
		Op:   op,
		Bindings: []Binding{
			{Name: "in", Access: AccessRead, DType: dtype.Float32, Shape: cloneShape(inShape)},
			{Name: "out", Access: AccessWrite, DType: dtype.Float32, Shape: cloneShape(outShape)},
		},
		Output: 1,
	}
	if err := k.Validate(); err != nil {
		return Kernel{}, err
	}
	return k, nil
}

// NewReduceKernel membuat kernel reduksi seluruh elemen menjadi skalar rank-0.
func NewReduceKernel(name string, op Op, inShape, outShape []int64) (Kernel, error) {
	if !op.IsReduction() {
		return Kernel{}, fmt.Errorf("%w: op %q is not a full reduction", errs.ErrInvalidArgument, op)
	}
	k := Kernel{
		Name: name,
		Op:   op,
		Bindings: []Binding{
			{Name: "in", Access: AccessRead, DType: dtype.Float32, Shape: cloneShape(inShape)},
			{Name: "out", Access: AccessWrite, DType: dtype.Float32, Shape: cloneShape(outShape)},
		},
		Output: 1,
	}
	if err := k.Validate(); err != nil {
		return Kernel{}, err
	}
	return k, nil
}

// NewMatMulKernel membuat kernel matmul rank-2 (M,K) x (K,N) -> (M,N).
func NewMatMulKernel(name string, aShape, bShape, outShape []int64) (Kernel, error) {
	k := Kernel{
		Name: name,
		Op:   OpMatMul,
		Bindings: []Binding{
			{Name: "a", Access: AccessRead, DType: dtype.Float32, Shape: cloneShape(aShape)},
			{Name: "b", Access: AccessRead, DType: dtype.Float32, Shape: cloneShape(bShape)},
			{Name: "out", Access: AccessWrite, DType: dtype.Float32, Shape: cloneShape(outShape)},
		},
		Output: 2,
	}
	if err := k.Validate(); err != nil {
		return Kernel{}, err
	}
	return k, nil
}

// Validate memeriksa op, binding, dtype, shape, broadcast, dan batas alamat.
func (k Kernel) Validate() error {
	if strings.TrimSpace(k.Name) == "" || len(k.Name) > 128 || strings.ContainsRune(k.Name, 0) {
		return fmt.Errorf("%w: kernel name must be 1..128 characters", errs.ErrInvalidArgument)
	}
	// Nama kernel dicetak apa adanya ke komentar source WGSL (bug-hunt
	// 2026-12-20, BUG-2): karakter kontrol (newline/CR/tab/dll.) boleh
	// merusak atau menyuntikkan deklarasi WGSL — tolak di validasi.
	if strings.ContainsFunc(k.Name, func(r rune) bool { return r < 0x20 || r == 0x7f }) {
		return fmt.Errorf("%w: kernel name must not contain control characters", errs.ErrInvalidArgument)
	}
	if !k.Op.valid() {
		return fmt.Errorf("%w: unsupported shader op %q", errs.ErrUnsupportedOperation, k.Op)
	}
	if len(k.Bindings) == 0 {
		return fmt.Errorf("%w: kernel %q has no bindings", errs.ErrInvalidArgument, k.Name)
	}
	if len(k.Bindings) > 16 {
		return fmt.Errorf("%w: kernel %q has too many bindings", errs.ErrInvalidArgument, k.Name)
	}
	if k.Output < 0 || k.Output >= len(k.Bindings) {
		return fmt.Errorf("%w: kernel %q output binding %d out of range", errs.ErrInvalidArgument, k.Name, k.Output)
	}
	for i, b := range k.Bindings {
		if b.DType != dtype.Float32 {
			return fmt.Errorf("%w: kernel %q binding %d dtype %v; shader subset requires float32", errs.ErrUnsupportedDType, k.Name, i, b.DType)
		}
		if b.Access != AccessRead && b.Access != AccessWrite {
			return fmt.Errorf("%w: kernel %q binding %d invalid access %d", errs.ErrInvalidArgument, k.Name, i, b.Access)
		}
		if i == k.Output && b.Access != AccessWrite {
			return fmt.Errorf("%w: kernel %q output binding %d must be write access", errs.ErrInvalidArgument, k.Name, i)
		}
		if i != k.Output && b.Access != AccessRead {
			return fmt.Errorf("%w: kernel %q binding %d must be read access", errs.ErrInvalidArgument, k.Name, i)
		}
		if b.Shape == nil {
			return fmt.Errorf("%w: kernel %q binding %d has unknown shape", errs.ErrInvalidShape, k.Name, i)
		}
		if err := validateShape(b.Shape); err != nil {
			return fmt.Errorf("kernel %q binding %d: %w", k.Name, i, err)
		}
	}
	out := k.Bindings[k.Output].Shape
	switch {
	case k.Op.IsElementwiseBinary():
		if len(k.Bindings) != 3 {
			return fmt.Errorf("%w: kernel %q binary op requires 3 bindings", errs.ErrInvalidArgument, k.Name)
		}
		reads := readBindings(k)
		if len(reads) != 2 {
			return fmt.Errorf("%w: kernel %q binary op requires 2 read bindings", errs.ErrInvalidArgument, k.Name)
		}
		want, err := broadcastShape(k.Bindings[reads[0]].Shape, k.Bindings[reads[1]].Shape)
		if err != nil {
			return fmt.Errorf("kernel %q: %w", k.Name, err)
		}
		if !shapesEqual(want, out) {
			return fmt.Errorf("%w: kernel %q output shape %v does not match broadcast %v", errs.ErrInvalidShape, k.Name, out, want)
		}
	case k.Op.IsElementwiseUnary():
		if len(k.Bindings) != 2 {
			return fmt.Errorf("%w: kernel %q unary op requires 2 bindings", errs.ErrInvalidArgument, k.Name)
		}
		reads := readBindings(k)
		if len(reads) != 1 || !shapesEqual(k.Bindings[reads[0]].Shape, out) {
			return fmt.Errorf("%w: kernel %q unary input shape must equal output shape", errs.ErrInvalidShape, k.Name)
		}
	case k.Op.IsReduction():
		if len(k.Bindings) != 2 {
			return fmt.Errorf("%w: kernel %q reduction requires 2 bindings", errs.ErrInvalidArgument, k.Name)
		}
		if len(out) != 0 {
			return fmt.Errorf("%w: kernel %q reduction output must be rank-0", errs.ErrInvalidShape, k.Name)
		}
		reads := readBindings(k)
		if len(reads) != 1 {
			return fmt.Errorf("%w: kernel %q reduction requires 1 read binding", errs.ErrInvalidArgument, k.Name)
		}
	case k.Op == OpMatMul:
		if len(k.Bindings) != 3 {
			return fmt.Errorf("%w: kernel %q matmul requires 3 bindings", errs.ErrInvalidArgument, k.Name)
		}
		reads := readBindings(k)
		if len(reads) != 2 {
			return fmt.Errorf("%w: kernel %q matmul requires 2 read bindings", errs.ErrInvalidArgument, k.Name)
		}
		a := k.Bindings[reads[0]].Shape
		b := k.Bindings[reads[1]].Shape
		if len(a) != 2 || len(b) != 2 || len(out) != 2 {
			return fmt.Errorf("%w: kernel %q matmul subset requires rank-2 inputs/output", errs.ErrUnsupportedOperation, k.Name)
		}
		if a[1] != b[0] {
			return fmt.Errorf("%w: kernel %q matmul inner dimensions %d and %d differ", errs.ErrInvalidShape, k.Name, a[1], b[0])
		}
		if out[0] != a[0] || out[1] != b[1] {
			return fmt.Errorf("%w: kernel %q matmul output shape %v, want [%d %d]", errs.ErrInvalidShape, k.Name, out, a[0], b[1])
		}
	}
	// Pastikan setiap binding dapat dialamatkan dengan aritmetika u32.
	for i, b := range k.Bindings {
		if _, err := numel(b.Shape); err != nil {
			return fmt.Errorf("kernel %q binding %d: %w", k.Name, i, err)
		}
	}
	return nil
}

// WorkgroupSize mengembalikan ukuran workgroup lokal tetap per op.
func (k Kernel) WorkgroupSize() [3]uint32 {
	switch {
	case k.Op.IsReduction():
		return [3]uint32{128, 1, 1}
	case k.Op == OpMatMul:
		return [3]uint32{8, 8, 1}
	default:
		return [3]uint32{64, 1, 1}
	}
}

// Dispatch mengembalikan jumlah workgroup untuk satu dispatch kernel.
func (k Kernel) Dispatch() ([3]uint32, error) {
	if err := k.Validate(); err != nil {
		return [3]uint32{}, err
	}
	local := k.WorkgroupSize()
	switch {
	case k.Op.IsReduction():
		return [3]uint32{1, 1, 1}, nil
	case k.Op == OpMatMul:
		out := k.Bindings[k.Output].Shape
		m, n := uint64(out[0]), uint64(out[1])
		gx := (n + uint64(local[0]) - 1) / uint64(local[0])
		gy := (m + uint64(local[1]) - 1) / uint64(local[1])
		if gx == 0 || gy == 0 || gx > math.MaxUint32 || gy > math.MaxUint32 {
			return [3]uint32{}, errs.ErrShapeOverflow
		}
		return [3]uint32{uint32(gx), uint32(gy), 1}, nil
	default:
		n := k.Bindings[k.Output].Shape
		count, err := numel(n)
		if err != nil {
			return [3]uint32{}, err
		}
		gx := (uint64(count) + uint64(local[0]) - 1) / uint64(local[0])
		if gx == 0 || gx > math.MaxUint32 {
			return [3]uint32{}, errs.ErrShapeOverflow
		}
		return [3]uint32{uint32(gx), 1, 1}, nil
	}
}

// OutputShape mengembalikan salinan shape output kernel.
func (k Kernel) OutputShape() []int64 {
	if k.Output < 0 || k.Output >= len(k.Bindings) {
		return nil
	}
	return cloneShape(k.Bindings[k.Output].Shape)
}

// OutputElements mengembalikan jumlah elemen output.
func (k Kernel) OutputElements() (int64, error) {
	if k.Output < 0 || k.Output >= len(k.Bindings) {
		return 0, fmt.Errorf("%w: output binding out of range", errs.ErrInvalidArgument)
	}
	return numel(k.Bindings[k.Output].Shape)
}

// BindingBytes mengembalikan ukuran byte storage buffer binding.
func (k Kernel) BindingBytes(index int) (int64, error) {
	if index < 0 || index >= len(k.Bindings) {
		return 0, fmt.Errorf("%w: binding %d out of range", errs.ErrInvalidArgument, index)
	}
	n, err := numel(k.Bindings[index].Shape)
	if err != nil {
		return 0, err
	}
	if n > math.MaxInt64/4 {
		return 0, errs.ErrShapeOverflow
	}
	return n * 4, nil
}
