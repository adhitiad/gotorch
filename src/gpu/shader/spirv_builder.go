package shader

import (
	"encoding/binary"
	"math"
)

// Konstanta SPIR-V 1.0 yang dipakai emitter. Nilai mengikuti spesifikasi
// SPIR-V; modul divalidasi oleh driver Vulkan pada tes hardware.
const (
	spvMagic   = 0x07230203
	spvVersion = 0x00010000

	spvOpExtInstImport     = 11
	spvOpExtInst           = 12
	spvOpMemoryModel       = 14
	spvOpEntryPoint        = 15
	spvOpExecutionMode     = 16
	spvOpCapability        = 17
	spvOpTypeVoid          = 19
	spvOpTypeBool          = 20
	spvOpTypeInt           = 21
	spvOpTypeFloat         = 22
	spvOpTypeVector        = 23
	spvOpTypeArray         = 28
	spvOpTypeRuntimeArray  = 29
	spvOpTypeStruct        = 30
	spvOpTypePointer       = 32
	spvOpTypeFunction      = 33
	spvOpConstant          = 43
	spvOpFunction          = 54
	spvOpFunctionEnd       = 56
	spvOpVariable          = 59
	spvOpLoad              = 61
	spvOpStore             = 62
	spvOpAccessChain       = 65
	spvOpDecorate          = 71
	spvOpMemberDecorate    = 72
	spvOpCompositeExtract  = 81
	spvOpFNegate           = 127
	spvOpIAdd              = 128
	spvOpFAdd              = 129
	spvOpISub              = 130
	spvOpFSub              = 131
	spvOpIMul              = 132
	spvOpFMul              = 133
	spvOpUDiv              = 134
	spvOpFDiv              = 136
	spvOpUMod              = 137
	spvOpLogicalOr         = 166
	spvOpUGreaterThanEq    = 174
	spvOpULessThan         = 176
	spvOpControlBarrier    = 224
	spvOpLoopMerge         = 246
	spvOpSelectionMerge    = 247
	spvOpLabel             = 248
	spvOpBranch            = 249
	spvOpBranchConditional = 250
	spvOpReturn            = 253

	spvCapabilityShader = 1

	spvAddressingLogical  = 0
	spvMemoryGLSL450      = 1
	spvExecModelGLCompute = 5
	spvExecModeLocalSize  = 17

	spvClassInput     = 1
	spvClassUniform   = 2
	spvClassWorkgroup = 4
	spvClassFunction  = 7

	spvDecArrayStride   = 6
	spvDecBufferBlock   = 3
	spvDecBuiltIn       = 11
	spvDecBinding       = 33
	spvDecDescriptorSet = 34
	spvDecOffset        = 35

	spvBuiltInLocalInvocationId  = 27
	spvBuiltInGlobalInvocationId = 28

	spvGLSLFMax = 40
	spvGLSLTanh = 21
	spvGLSLExp  = 27
	spvGLSLLog  = 28
	spvGLSLSqrt = 31

	spvScopeWorkgroup     = 2
	spvSemanticsWorkgroup = 0x108 // AcquireRelease | WorkgroupMemory
)

type spvArrayKey struct {
	elem  uint32
	count uint32
}

type spvBuilder struct {
	caps        []uint32
	imports     []uint32
	memoryModel []uint32
	debug       []uint32
	annotations []uint32
	globals     []uint32
	functions   []uint32
	iface       []uint32

	nextID uint32
	glslID uint32
	mainID uint32

	localSize       [3]uint32
	hasLocalSize    bool
	voidID          uint32
	boolID          uint32
	uintID          uint32
	floatID         uint32
	vec3UintID      uint32
	functionTypeID  uint32
	runtimeArrayID  uint32
	storageStructID uint32
	storagePtrID    uint32

	ptrCache map[[2]uint32]uint32
	arrCache map[spvArrayKey]uint32
	uConsts  map[uint32]uint32
	fConsts  map[uint32]uint32
}

func newSPVBuilder() *spvBuilder {
	b := &spvBuilder{
		nextID:   1,
		ptrCache: make(map[[2]uint32]uint32),
		arrCache: make(map[spvArrayKey]uint32),
		uConsts:  make(map[uint32]uint32),
		fConsts:  make(map[uint32]uint32),
	}
	b.emit(&b.caps, spvOpCapability, spvCapabilityShader)
	b.glslID = b.newID()
	ops := append([]uint32{b.glslID}, encodeSPVString("GLSL.std.450")...)
	b.emit(&b.imports, spvOpExtInstImport, ops...)
	b.emit(&b.memoryModel, spvOpMemoryModel, spvAddressingLogical, spvMemoryGLSL450)
	return b
}

func (b *spvBuilder) newID() uint32 {
	id := b.nextID
	b.nextID++
	return id
}

func (b *spvBuilder) emit(dst *[]uint32, opcode uint16, operands ...uint32) {
	*dst = append(*dst, (uint32(len(operands)+1)<<16)|uint32(opcode))
	*dst = append(*dst, operands...)
}

func encodeSPVString(s string) []uint32 {
	raw := append([]byte(s), 0)
	words := make([]uint32, (len(raw)+3)/4)
	for i, c := range raw {
		words[i/4] |= uint32(c) << (8 * uint(i%4))
	}
	return words
}

func (b *spvBuilder) typeVoid() uint32 {
	if b.voidID == 0 {
		b.voidID = b.newID()
		b.emit(&b.globals, spvOpTypeVoid, b.voidID)
	}
	return b.voidID
}

func (b *spvBuilder) typeBool() uint32 {
	if b.boolID == 0 {
		b.boolID = b.newID()
		b.emit(&b.globals, spvOpTypeBool, b.boolID)
	}
	return b.boolID
}

func (b *spvBuilder) typeUint() uint32 {
	if b.uintID == 0 {
		b.uintID = b.newID()
		b.emit(&b.globals, spvOpTypeInt, b.uintID, 32, 0)
	}
	return b.uintID
}

func (b *spvBuilder) typeFloat() uint32 {
	if b.floatID == 0 {
		b.floatID = b.newID()
		b.emit(&b.globals, spvOpTypeFloat, b.floatID, 32)
	}
	return b.floatID
}

func (b *spvBuilder) typeVec3Uint() uint32 {
	if b.vec3UintID == 0 {
		b.vec3UintID = b.newID()
		b.emit(&b.globals, spvOpTypeVector, b.vec3UintID, b.typeUint(), 3)
	}
	return b.vec3UintID
}

func (b *spvBuilder) pointerType(storageClass, elem uint32) uint32 {
	key := [2]uint32{storageClass, elem}
	if id, ok := b.ptrCache[key]; ok {
		return id
	}
	id := b.newID()
	b.emit(&b.globals, spvOpTypePointer, id, storageClass, elem)
	b.ptrCache[key] = id
	return id
}

func (b *spvBuilder) constUint(v uint32) uint32 {
	if id, ok := b.uConsts[v]; ok {
		return id
	}
	id := b.newID()
	b.emit(&b.globals, spvOpConstant, b.typeUint(), id, v)
	b.uConsts[v] = id
	return id
}

func (b *spvBuilder) constFloat(v float32) uint32 {
	bits := math.Float32bits(v)
	if id, ok := b.fConsts[bits]; ok {
		return id
	}
	id := b.newID()
	b.emit(&b.globals, spvOpConstant, b.typeFloat(), id, bits)
	b.fConsts[bits] = id
	return id
}

func (b *spvBuilder) decorate(target, decoration uint32, params ...uint32) {
	ops := append([]uint32{target, decoration}, params...)
	b.emit(&b.annotations, spvOpDecorate, ops...)
}

func (b *spvBuilder) memberDecorate(target, member, decoration uint32, params ...uint32) {
	ops := append([]uint32{target, member, decoration}, params...)
	b.emit(&b.annotations, spvOpMemberDecorate, ops...)
}

func (b *spvBuilder) ensureStorageTypes() {
	if b.storagePtrID != 0 {
		return
	}
	f32 := b.typeFloat()
	b.runtimeArrayID = b.newID()
	b.emit(&b.globals, spvOpTypeRuntimeArray, b.runtimeArrayID, f32)
	b.decorate(b.runtimeArrayID, spvDecArrayStride, 4)
	b.storageStructID = b.newID()
	b.emit(&b.globals, spvOpTypeStruct, b.storageStructID, b.runtimeArrayID)
	b.memberDecorate(b.storageStructID, 0, spvDecOffset, 0)
	b.decorate(b.storageStructID, spvDecBufferBlock)
	b.storagePtrID = b.pointerType(spvClassUniform, b.storageStructID)
}

// addStorageBuffer mendeklarasikan storage buffer runtime array f32 pada
// set=0 binding=index dengan BufferBlock (kompatibel SPIR-V 1.0/Vulkan).
func (b *spvBuilder) addStorageBuffer(binding uint32) uint32 {
	b.ensureStorageTypes()
	v := b.newID()
	b.emit(&b.globals, spvOpVariable, b.storagePtrID, v, spvClassUniform)
	b.decorate(v, spvDecDescriptorSet, 0)
	b.decorate(v, spvDecBinding, binding)
	return v
}

func (b *spvBuilder) addInputVec3Builtin(builtin uint32) uint32 {
	ptr := b.pointerType(spvClassInput, b.typeVec3Uint())
	v := b.newID()
	b.emit(&b.globals, spvOpVariable, ptr, v, spvClassInput)
	b.decorate(v, spvDecBuiltIn, builtin)
	b.iface = append(b.iface, v)
	return v
}

func (b *spvBuilder) addWorkgroupArray(count uint32) uint32 {
	countID := b.constUint(count)
	key := spvArrayKey{elem: b.typeFloat(), count: countID}
	arrID, ok := b.arrCache[key]
	if !ok {
		arrID = b.newID()
		b.emit(&b.globals, spvOpTypeArray, arrID, b.typeFloat(), countID)
		b.arrCache[key] = arrID
	}
	ptr := b.pointerType(spvClassWorkgroup, arrID)
	v := b.newID()
	b.emit(&b.globals, spvOpVariable, ptr, v, spvClassWorkgroup)
	return v
}

func (b *spvBuilder) beginMain(local [3]uint32) {
	b.mainID = b.newID()
	fnType := b.newID()
	b.emit(&b.globals, spvOpTypeFunction, fnType, b.typeVoid())
	b.functionTypeID = fnType
	b.localSize = local
	b.hasLocalSize = true
	b.emit(&b.functions, spvOpFunction, b.typeVoid(), b.mainID, 0, fnType)
}

func (b *spvBuilder) endMain() {
	b.emit(&b.functions, spvOpFunctionEnd)
}

func (b *spvBuilder) label() uint32 {
	id := b.newID()
	b.labelAt(id)
	return id
}

func (b *spvBuilder) labelAt(id uint32) {
	b.emit(&b.functions, spvOpLabel, id)
}

func (b *spvBuilder) functionVar(ptrType uint32) uint32 {
	id := b.newID()
	b.emit(&b.functions, spvOpVariable, ptrType, id, spvClassFunction)
	return id
}

func (b *spvBuilder) branch(target uint32) {
	b.emit(&b.functions, spvOpBranch, target)
}

func (b *spvBuilder) branchConditional(cond, trueLabel, falseLabel uint32) {
	b.emit(&b.functions, spvOpBranchConditional, cond, trueLabel, falseLabel)
}

func (b *spvBuilder) selectionMerge(merge uint32) {
	b.emit(&b.functions, spvOpSelectionMerge, merge, 0)
}

func (b *spvBuilder) loopMerge(merge, cont uint32) {
	b.emit(&b.functions, spvOpLoopMerge, merge, cont, 0)
}

func (b *spvBuilder) load(typ, ptr uint32) uint32 {
	id := b.newID()
	b.emit(&b.functions, spvOpLoad, typ, id, ptr)
	return id
}

func (b *spvBuilder) store(ptr, value uint32) {
	b.emit(&b.functions, spvOpStore, ptr, value)
}

func (b *spvBuilder) accessChain(ptrType, base uint32, indexes ...uint32) uint32 {
	id := b.newID()
	ops := append([]uint32{ptrType, id, base}, indexes...)
	b.emit(&b.functions, spvOpAccessChain, ops...)
	return id
}

func (b *spvBuilder) compositeExtract(typ, composite uint32, index uint32) uint32 {
	id := b.newID()
	b.emit(&b.functions, spvOpCompositeExtract, typ, id, composite, index)
	return id
}

func (b *spvBuilder) unary(opcode uint16, typ, a uint32) uint32 {
	id := b.newID()
	b.emit(&b.functions, opcode, typ, id, a)
	return id
}

func (b *spvBuilder) binary(opcode uint16, typ, a, c uint32) uint32 {
	id := b.newID()
	b.emit(&b.functions, opcode, typ, id, a, c)
	return id
}

func (b *spvBuilder) extInst(instruction, typ uint32, args ...uint32) uint32 {
	id := b.newID()
	ops := append([]uint32{typ, id, b.glslID, instruction}, args...)
	b.emit(&b.functions, spvOpExtInst, ops...)
	return id
}

func (b *spvBuilder) controlBarrier() {
	b.emit(&b.functions, spvOpControlBarrier,
		b.constUint(spvScopeWorkgroup), b.constUint(spvScopeWorkgroup), b.constUint(spvSemanticsWorkgroup))
}

func (b *spvBuilder) bufferElementPtr(bufferVar, index uint32) uint32 {
	ptr := b.pointerType(spvClassUniform, b.typeFloat())
	return b.accessChain(ptr, bufferVar, b.constUint(0), index)
}

func (b *spvBuilder) storageFloat() uint32 { return b.pointerType(spvClassUniform, b.typeFloat()) }

// build menyusun header dan seluruh section sesuai urutan logis SPIR-V.
func (b *spvBuilder) build() []byte {
	var words []uint32
	words = append(words, spvMagic, spvVersion, 0, b.nextID, 0)
	words = append(words, b.caps...)
	words = append(words, b.imports...)
	words = append(words, b.memoryModel...)
	if b.mainID != 0 {
		ops := append([]uint32{spvExecModelGLCompute, b.mainID}, encodeSPVString("main")...)
		ops = append(ops, b.iface...)
		b.emit(&words, spvOpEntryPoint, ops...)
		if b.hasLocalSize {
			b.emit(&words, spvOpExecutionMode, b.mainID, spvExecModeLocalSize,
				b.localSize[0], b.localSize[1], b.localSize[2])
		}
	}
	words = append(words, b.debug...)
	words = append(words, b.annotations...)
	words = append(words, b.globals...)
	words = append(words, b.functions...)
	out := make([]byte, len(words)*4)
	for i, w := range words {
		binary.LittleEndian.PutUint32(out[i*4:], w)
	}
	return out
}
