package shader

import (
	"fmt"
)

// SPIRVModule adalah bytecode SPIR-V little-endian untuk satu kernel.
type SPIRVModule struct {
	Kernel string
	Bytes  []byte
}

// CompileSPIRV menghasilkan modul SPIR-V 1.0 compute shader untuk satu kernel.
// Modul memakai entry point "main", storage buffer set=0 binding=0..N-1, dan
// eksekusi GLCompute dengan LocalSize sesuai WorkgroupSize kernel.
func CompileSPIRV(k Kernel) ([]byte, error) {
	if err := k.Validate(); err != nil {
		return nil, err
	}
	b := newSPVBuilder()
	switch {
	case k.Op.IsElementwise():
		emitSPIRVElementwise(b, k)
	case k.Op.IsReduction():
		emitSPIRVReduce(b, k)
	case k.Op == OpMatMul:
		emitSPIRVMatMul(b, k)
	default:
		return nil, fmt.Errorf("unsupported shader op %q", k.Op)
	}
	data := b.build()
	if err := ValidateSPIRV(data); err != nil {
		return nil, fmt.Errorf("kernel %q internal SPIR-V validation: %w", k.Name, err)
	}
	return data, nil
}

// EmitSPIRV menghasilkan modul SPIR-V untuk setiap kernel dalam program.
func (p *Program) EmitSPIRV() ([]SPIRVModule, error) {
	if err := p.Validate(); err != nil {
		return nil, err
	}
	modules := make([]SPIRVModule, 0, len(p.Kernels))
	for _, bk := range p.Kernels {
		data, err := CompileSPIRV(bk.Kernel)
		if err != nil {
			return nil, fmt.Errorf("kernel %q: %w", bk.Kernel.Name, err)
		}
		modules = append(modules, SPIRVModule{Kernel: bk.Kernel.Name, Bytes: data})
	}
	return modules, nil
}

func emitSPIRVElementwise(b *spvBuilder, k Kernel) {
	bufs := make([]uint32, len(k.Bindings))
	for i := range k.Bindings {
		bufs[i] = b.addStorageBuffer(uint32(i))
	}
	gidVar := b.addInputVec3Builtin(spvBuiltInGlobalInvocationId)
	f32, u32, boolT := b.typeFloat(), b.typeUint(), b.typeBool()
	outShape := k.Bindings[k.Output].Shape
	outCount, _ := numel(outShape)
	b.beginMain(k.WorkgroupSize())

	b.label()
	gidVec := b.load(b.typeVec3Uint(), gidVar)
	idx := b.compositeExtract(u32, gidVec, 0)
	cond := b.binary(spvOpUGreaterThanEq, boolT, idx, b.constUint(uint32(outCount)))
	skip := b.newID()
	work := b.newID()
	merge := b.newID()
	b.selectionMerge(merge)
	b.branchConditional(cond, skip, work)
	b.labelAt(skip)
	b.branch(merge)
	b.labelAt(work)

	reads := readBindings(k)
	values := make([]uint32, len(reads))
	for n, rb := range reads {
		inIdx := b.broadcastIndexSPIRV(idx, k.Bindings[rb].Shape, outShape)
		ptr := b.bufferElementPtr(bufs[rb], inIdx)
		values[n] = b.load(f32, ptr)
	}
	var result uint32
	if k.Op.IsElementwiseBinary() {
		opcode := map[Op]uint16{OpAdd: spvOpFAdd, OpSub: spvOpFSub, OpMul: spvOpFMul, OpDiv: spvOpFDiv}[k.Op]
		result = b.binary(opcode, f32, values[0], values[1])
	} else {
		result = b.unaryExprSPIRV(k.Op, values[0])
	}
	outPtr := b.bufferElementPtr(bufs[k.Output], idx)
	b.store(outPtr, result)
	b.branch(merge)
	b.labelAt(merge)
	b.emit(&b.functions, spvOpReturn)
	b.endMain()
}

func (b *spvBuilder) broadcastIndexSPIRV(idx uint32, inShape, outShape []int64) uint32 {
	if shapesEqual(inShape, outShape) {
		return idx
	}
	count, _ := numel(inShape)
	if count == 1 {
		return b.constUint(0)
	}
	u32 := b.typeUint()
	outStrides := strides(outShape)
	inStrides := strides(inShape)
	rankDiff := len(outShape) - len(inShape)
	var result uint32
	for d := 0; d < len(outShape); d++ {
		inDimIndex := d - rankDiff
		if inDimIndex < 0 || inShape[inDimIndex] == 1 {
			continue
		}
		coord := idx
		if outStrides[d] != 1 {
			coord = b.binary(spvOpUDiv, u32, coord, b.constUint(outStrides[d]))
		}
		coord = b.binary(spvOpUMod, u32, coord, b.constUint(uint32(outShape[d])))
		if inStride := inStrides[inDimIndex]; inStride != 1 {
			coord = b.binary(spvOpIMul, u32, coord, b.constUint(inStride))
		}
		if result == 0 {
			result = coord
		} else {
			result = b.binary(spvOpIAdd, u32, result, coord)
		}
	}
	if result == 0 {
		return b.constUint(0)
	}
	return result
}

func (b *spvBuilder) unaryExprSPIRV(op Op, x uint32) uint32 {
	f32 := b.typeFloat()
	one := b.constFloat(1)
	switch op {
	case OpRelu:
		return b.extInst(spvGLSLFMax, f32, x, b.constFloat(0))
	case OpSigmoid:
		neg := b.unary(spvOpFNegate, f32, x)
		ex := b.extInst(spvGLSLExp, f32, neg)
		denom := b.binary(spvOpFAdd, f32, one, ex)
		return b.binary(spvOpFDiv, f32, one, denom)
	case OpTanh:
		return b.extInst(spvGLSLTanh, f32, x)
	case OpExp:
		return b.extInst(spvGLSLExp, f32, x)
	case OpLog:
		return b.extInst(spvGLSLLog, f32, x)
	case OpSqrt:
		return b.extInst(spvGLSLSqrt, f32, x)
	default:
		return x
	}
}

func emitSPIRVReduce(b *spvBuilder, k Kernel) {
	reads := readBindings(k)
	inBinding := reads[0]
	inCount, _ := numel(k.Bindings[inBinding].Shape)
	const local = uint32(128)
	inBuf := b.addStorageBuffer(uint32(inBinding))
	outBuf := b.addStorageBuffer(uint32(k.Output))
	lidVar := b.addInputVec3Builtin(spvBuiltInLocalInvocationId)
	partialVar := b.addWorkgroupArray(local)
	f32, u32, boolT := b.typeFloat(), b.typeUint(), b.typeBool()
	ptrFnF32 := b.pointerType(spvClassFunction, f32)
	ptrFnU32 := b.pointerType(spvClassFunction, u32)
	ptrWgF32 := b.pointerType(spvClassWorkgroup, f32)
	b.beginMain([3]uint32{local, 1, 1})

	b.label()
	iVar := b.functionVar(ptrFnU32)
	accVar := b.functionVar(ptrFnF32)
	lidVec := b.load(b.typeVec3Uint(), lidVar)
	tid := b.compositeExtract(u32, lidVec, 0)
	b.store(iVar, tid)
	b.store(accVar, b.constFloat(0))

	loop, body, cont, merge := b.newID(), b.newID(), b.newID(), b.newID()
	b.branch(loop)
	b.labelAt(loop)
	iVal := b.load(u32, iVar)
	cond := b.binary(spvOpUGreaterThanEq, boolT, iVal, b.constUint(uint32(inCount)))
	b.loopMerge(merge, cont)
	b.branchConditional(cond, merge, body)
	b.labelAt(body)
	inPtr := b.bufferElementPtr(inBuf, iVal)
	inVal := b.load(f32, inPtr)
	acc := b.load(f32, accVar)
	b.store(accVar, b.binary(spvOpFAdd, f32, acc, inVal))
	b.branch(cont)
	b.labelAt(cont)
	iNext := b.binary(spvOpIAdd, u32, b.load(u32, iVar), b.constUint(local))
	b.store(iVar, iNext)
	b.branch(loop)
	b.labelAt(merge)

	accFinal := b.load(f32, accVar)
	b.store(b.accessChain(ptrWgF32, partialVar, tid), accFinal)
	b.controlBarrier()
	for stride := local / 2; stride >= 1; stride /= 2 {
		less := b.binary(spvOpULessThan, boolT, tid, b.constUint(stride))
		doBlock, nextBlock := b.newID(), b.newID()
		b.selectionMerge(nextBlock)
		b.branchConditional(less, doBlock, nextBlock)
		b.labelAt(doBlock)
		ptrT := b.accessChain(ptrWgF32, partialVar, tid)
		valT := b.load(f32, ptrT)
		off := b.binary(spvOpIAdd, u32, tid, b.constUint(stride))
		ptrOther := b.accessChain(ptrWgF32, partialVar, off)
		valOther := b.load(f32, ptrOther)
		b.store(ptrT, b.binary(spvOpFAdd, f32, valT, valOther))
		b.branch(nextBlock)
		b.labelAt(nextBlock)
		b.controlBarrier()
	}
	cond0 := b.binary(spvOpULessThan, boolT, tid, b.constUint(1))
	do0, end0 := b.newID(), b.newID()
	b.selectionMerge(end0)
	b.branchConditional(cond0, do0, end0)
	b.labelAt(do0)
	ptr0 := b.accessChain(ptrWgF32, partialVar, b.constUint(0))
	total := b.load(f32, ptr0)
	if k.Op == OpMean {
		total = b.binary(spvOpFDiv, f32, total, b.constFloat(float32(inCount)))
	}
	b.store(b.bufferElementPtr(outBuf, b.constUint(0)), total)
	b.branch(end0)
	b.labelAt(end0)
	b.emit(&b.functions, spvOpReturn)
	b.endMain()
}

func emitSPIRVMatMul(b *spvBuilder, k Kernel) {
	reads := readBindings(k)
	aBinding, bBinding := k.Bindings[reads[0]], k.Bindings[reads[1]]
	m, inner, n := aBinding.Shape[0], aBinding.Shape[1], bBinding.Shape[1]
	bufs := make([]uint32, len(k.Bindings))
	for i := range k.Bindings {
		bufs[i] = b.addStorageBuffer(uint32(i))
	}
	gidVar := b.addInputVec3Builtin(spvBuiltInGlobalInvocationId)
	f32, u32, boolT := b.typeFloat(), b.typeUint(), b.typeBool()
	ptrFnF32 := b.pointerType(spvClassFunction, f32)
	ptrFnU32 := b.pointerType(spvClassFunction, u32)
	b.beginMain(k.WorkgroupSize())

	b.label()
	accVar := b.functionVar(ptrFnF32)
	kVar := b.functionVar(ptrFnU32)
	gidVec := b.load(b.typeVec3Uint(), gidVar)
	col := b.compositeExtract(u32, gidVec, 0)
	row := b.compositeExtract(u32, gidVec, 1)
	rowCond := b.binary(spvOpUGreaterThanEq, boolT, row, b.constUint(uint32(m)))
	colCond := b.binary(spvOpUGreaterThanEq, boolT, col, b.constUint(uint32(n)))
	oob := b.binary(spvOpLogicalOr, boolT, rowCond, colCond)
	skip, work, exit := b.newID(), b.newID(), b.newID()
	b.selectionMerge(exit)
	b.branchConditional(oob, skip, work)
	b.labelAt(skip)
	b.branch(exit)
	b.labelAt(work)
	b.store(accVar, b.constFloat(0))
	b.store(kVar, b.constUint(0))

	loop, body, cont, afterLoop := b.newID(), b.newID(), b.newID(), b.newID()
	b.branch(loop)
	b.labelAt(loop)
	kV := b.load(u32, kVar)
	done := b.binary(spvOpUGreaterThanEq, boolT, kV, b.constUint(uint32(inner)))
	b.loopMerge(afterLoop, cont)
	b.branchConditional(done, afterLoop, body)
	b.labelAt(body)
	rowOffset := b.binary(spvOpIMul, u32, row, b.constUint(uint32(inner)))
	aAddr := b.binary(spvOpIAdd, u32, rowOffset, kV)
	aVal := b.load(f32, b.bufferElementPtr(bufs[reads[0]], aAddr))
	kOffset := b.binary(spvOpIMul, u32, kV, b.constUint(uint32(n)))
	bAddr := b.binary(spvOpIAdd, u32, kOffset, col)
	bVal := b.load(f32, b.bufferElementPtr(bufs[reads[1]], bAddr))
	prod := b.binary(spvOpFMul, f32, aVal, bVal)
	sum := b.binary(spvOpFAdd, f32, b.load(f32, accVar), prod)
	b.store(accVar, sum)
	b.branch(cont)
	b.labelAt(cont)
	kNext := b.binary(spvOpIAdd, u32, b.load(u32, kVar), b.constUint(1))
	b.store(kVar, kNext)
	b.branch(loop)
	b.labelAt(afterLoop)
	outRow := b.binary(spvOpIMul, u32, row, b.constUint(uint32(n)))
	outIdx := b.binary(spvOpIAdd, u32, outRow, col)
	b.store(b.bufferElementPtr(bufs[k.Output], outIdx), b.load(f32, accVar))
	b.branch(exit)
	b.labelAt(exit)
	b.emit(&b.functions, spvOpReturn)
	b.endMain()
}
