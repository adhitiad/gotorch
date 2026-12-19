package shader

import (
	"bytes"
	"encoding/binary"
	"errors"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

func TestKernelValidation(t *testing.T) {
	validElem, err := NewElementwiseKernel("add", OpAdd, []int64{2, 3}, []int64{1, 3}, []int64{2, 3})
	if err != nil {
		t.Fatalf("NewElementwiseKernel: %v", err)
	}
	if err := validElem.Validate(); err != nil {
		t.Fatalf("valid kernel failed: %v", err)
	}
	dispatch, err := validElem.Dispatch()
	if err != nil {
		t.Fatalf("Dispatch: %v", err)
	}
	if dispatch[0] != 1 || dispatch[1] != 1 || dispatch[2] != 1 {
		t.Fatalf("dispatch = %v, want [1 1 1]", dispatch)
	}
	bytes, err := validElem.BindingBytes(0)
	if err != nil || bytes != 24 {
		t.Fatalf("BindingBytes(0) = %d, %v", bytes, err)
	}

	cases := []struct {
		name string
		mut  func(*Kernel)
		want error
	}{
		{"empty name", func(k *Kernel) { k.Name = "" }, errs.ErrInvalidArgument},
		{"unknown op", func(k *Kernel) { k.Op = "cos" }, errs.ErrUnsupportedOperation},
		{"float64", func(k *Kernel) { k.Bindings[0].DType = dtype.Float64 }, errs.ErrUnsupportedDType},
		{"nil shape", func(k *Kernel) { k.Bindings[0].Shape = nil }, errs.ErrInvalidShape},
		{"zero dim", func(k *Kernel) { k.Bindings[0].Shape = []int64{2, 0} }, errs.ErrUnsupportedOperation},
		{"broadcast mismatch", func(k *Kernel) { k.Bindings[2].Shape = []int64{4, 3} }, errs.ErrInvalidShape},
		{"output index", func(k *Kernel) { k.Output = 3 }, errs.ErrInvalidArgument},
		{"wrong access", func(k *Kernel) { k.Bindings[0].Access = AccessWrite }, errs.ErrInvalidArgument},
		{"binding count", func(k *Kernel) { k.Bindings = k.Bindings[:2] }, errs.ErrInvalidArgument},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			k := validElem
			k.Bindings = append([]Binding(nil), validElem.Bindings...)
			for i := range k.Bindings {
				k.Bindings[i].Shape = cloneShape(validElem.Bindings[i].Shape)
			}
			tc.mut(&k)
			err := k.Validate()
			if !errors.Is(err, tc.want) {
				t.Fatalf("err = %v, want %v", err, tc.want)
			}
		})
	}
	if _, err := NewUnaryKernel("bad", OpAdd, []int64{2}, []int64{2}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("binary op accepted as unary: %v", err)
	}
	if _, err := NewReduceKernel("bad", OpRelu, []int64{2}, []int64{}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("unary accepted as reduction: %v", err)
	}
	if _, err := NewReduceKernel("bad", OpSum, []int64{2}, []int64{1}); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("non-scalar reduction accepted: %v", err)
	}
	if _, err := NewMatMulKernel("bad", []int64{2, 3}, []int64{2, 2}, []int64{2, 2}); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("matmul inner mismatch accepted: %v", err)
	}
	if _, err := NewMatMulKernel("bad", []int64{2, 3}, []int64{3, 2}, []int64{2, 3}); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("matmul output mismatch accepted: %v", err)
	}
}

func TestCompileWGSLStructure(t *testing.T) {
	kernels := []Kernel{}
	add, err := NewElementwiseKernel("add", OpAdd, []int64{2, 3}, []int64{1, 3}, []int64{2, 3})
	if err != nil {
		t.Fatal(err)
	}
	kernels = append(kernels, add)
	relu, err := NewUnaryKernel("relu", OpRelu, []int64{4}, []int64{4})
	if err != nil {
		t.Fatal(err)
	}
	kernels = append(kernels, relu)
	sum, err := NewReduceKernel("sum", OpSum, []int64{5}, []int64{})
	if err != nil {
		t.Fatal(err)
	}
	kernels = append(kernels, sum)
	mean, err := NewReduceKernel("mean", OpMean, []int64{5}, []int64{})
	if err != nil {
		t.Fatal(err)
	}
	kernels = append(kernels, mean)
	mm, err := NewMatMulKernel("mm", []int64{2, 3}, []int64{3, 4}, []int64{2, 4})
	if err != nil {
		t.Fatal(err)
	}
	kernels = append(kernels, mm)

	for _, k := range kernels {
		source, err := CompileWGSL(k)
		if err != nil {
			t.Fatalf("%s WGSL: %v", k.Name, err)
		}
		for i := range k.Bindings {
			want := "@binding(" + itoa(i) + ")"
			if !strings.Contains(source, want) {
				t.Fatalf("%s WGSL missing %s:\n%s", k.Name, want, source)
			}
		}
		local := k.WorkgroupSize()
		header := "@workgroup_size(" + itoa(int(local[0])) + ", " + itoa(int(local[1])) + ", " + itoa(int(local[2])) + ")"
		if !strings.Contains(source, header) {
			t.Fatalf("%s WGSL missing %s:\n%s", k.Name, header, source)
		}
		rest, err := CompileWGSL(k)
		if err != nil || rest != source {
			t.Fatalf("%s WGSL not deterministic", k.Name)
		}
		switch {
		case k.Op.IsReduction():
			if !strings.Contains(source, "workgroupBarrier()") || !strings.Contains(source, "array<f32, 128>") {
				t.Fatalf("reduction WGSL missing barrier/partial array:\n%s", source)
			}
			if k.Op == OpMean && !strings.Contains(source, "/ 5.0") {
				t.Fatalf("mean WGSL missing divisor:\n%s", source)
			}
		case k.Op == OpMatMul:
			if !strings.Contains(source, "row * 3u + k") || !strings.Contains(source, "k * 4u + col") {
				t.Fatalf("matmul WGSL indexing unexpected:\n%s", source)
			}
		case k.Op == OpAdd:
			if !strings.Contains(source, "v0 + v1") {
				t.Fatalf("add WGSL missing operation:\n%s", source)
			}
			if !strings.Contains(source, "% 3u") {
				t.Fatalf("broadcast WGSL missing coordinate modulo:\n%s", source)
			}
		}
	}
	// Sigmoid must be expressed portably without relying on non-WGSL builtin.
	sig, err := NewUnaryKernel("sig", OpSigmoid, []int64{4}, []int64{4})
	if err != nil {
		t.Fatal(err)
	}
	src, err := CompileWGSL(sig)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(src, "1.0 / (1.0 + exp(-(v0)))") {
		t.Fatalf("sigmoid WGSL unexpected:\n%s", src)
	}
}

func TestCompileSPIRVStructure(t *testing.T) {
	specs := []struct {
		name string
		k    Kernel
	}{
		{"add", mustBinaryKernel(t, OpAdd, []int64{2, 3}, []int64{1, 3})},
		{"sub", mustBinaryKernel(t, OpSub, []int64{3}, []int64{3})},
		{"mul", mustBinaryKernel(t, OpMul, []int64{2, 2}, []int64{2, 1})},
		{"div", mustBinaryKernel(t, OpDiv, []int64{2, 2}, []int64{2, 2})},
		{"relu", mustUnaryKernel(t, OpRelu, []int64{7})},
		{"sigmoid", mustUnaryKernel(t, OpSigmoid, []int64{7})},
		{"tanh", mustUnaryKernel(t, OpTanh, []int64{7})},
		{"exp", mustUnaryKernel(t, OpExp, []int64{7})},
		{"log", mustUnaryKernel(t, OpLog, []int64{7})},
		{"sqrt", mustUnaryKernel(t, OpSqrt, []int64{7})},
		{"sum", mustReduceKernel(t, OpSum, []int64{9})},
		{"mean", mustReduceKernel(t, OpMean, []int64{9})},
		{"matmul", mustMatMulKernel(t, []int64{3, 4}, []int64{4, 2}, []int64{3, 2})},
	}
	for _, spec := range specs {
		t.Run(spec.name, func(t *testing.T) {
			data, err := CompileSPIRV(spec.k)
			if err != nil {
				t.Fatalf("CompileSPIRV: %v", err)
			}
			if err := ValidateSPIRV(data); err != nil {
				t.Fatalf("ValidateSPIRV: %v", err)
			}
			if len(data)%4 != 0 || len(data) < 20 {
				t.Fatalf("unexpected module size %d", len(data))
			}
			if got := binary.LittleEndian.Uint32(data[0:]); got != spvMagic {
				t.Fatalf("magic = 0x%x", got)
			}
			if got := binary.LittleEndian.Uint32(data[4:]); got != spvVersion {
				t.Fatalf("version = 0x%x", got)
			}
			local, err := SPIRVLocalSize(data)
			if err != nil {
				t.Fatalf("SPIRVLocalSize: %v", err)
			}
			wantLocal := spec.k.WorkgroupSize()
			if local != wantLocal {
				t.Fatalf("LocalSize = %v, want %v", local, wantLocal)
			}
			again, err := CompileSPIRV(spec.k)
			if err != nil || !bytes.Equal(again, data) {
				t.Fatalf("SPIR-V emission not deterministic: %v", err)
			}
			// Setiap binding harus muncul sebagai pasangan DescriptorSet=0 dan
			// Binding=i pada bagian anotasi.
			for i := range spec.k.Bindings {
				if countDecorations(data, spvDecBinding, uint32(i)) != 1 {
					t.Fatalf("binding %d decoration count != 1", i)
				}
			}
		})
	}
}

func TestProgramEmitModules(t *testing.T) {
	g := testGraphForEmit(t)
	mustAssign(t, g)
	p := mustLower(t, g)
	wgsl, err := p.EmitWGSL()
	if err != nil {
		t.Fatalf("EmitWGSL: %v", err)
	}
	if len(wgsl) != len(p.Kernels) {
		t.Fatalf("WGSL modules = %d, want %d", len(wgsl), len(p.Kernels))
	}
	spirv, err := p.EmitSPIRV()
	if err != nil {
		t.Fatalf("EmitSPIRV: %v", err)
	}
	if len(spirv) != len(p.Kernels) {
		t.Fatalf("SPIR-V modules = %d, want %d", len(spirv), len(p.Kernels))
	}
	for i := range spirv {
		if spirv[i].Kernel != p.Kernels[i].Kernel.Name {
			t.Fatalf("module %d kernel name mismatch", i)
		}
		if err := ValidateSPIRV(spirv[i].Bytes); err != nil {
			t.Fatalf("module %d: %v", i, err)
		}
		if wgsl[i].Kernel != spirv[i].Kernel {
			t.Fatalf("module %d WGSL/SPIR-V name mismatch", i)
		}
	}
	if p.ProgramSummary() == "" {
		t.Fatal("empty summary")
	}
	var nilProgram *Program
	if _, err := nilProgram.EmitWGSL(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil Program EmitWGSL err = %v", err)
	}
	if _, err := nilProgram.Fingerprint(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil Program Fingerprint err = %v", err)
	}
}

func TestValidateSPIRVRejectsMalformed(t *testing.T) {
	good, err := CompileSPIRV(mustUnaryKernel(t, OpRelu, []int64{4}))
	if err != nil {
		t.Fatal(err)
	}
	if err := ValidateSPIRV(good); err != nil {
		t.Fatalf("good module rejected: %v", err)
	}
	if err := ValidateSPIRV(nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil err = %v", err)
	}
	if err := ValidateSPIRV(good[:19]); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("short err = %v", err)
	}
	if err := ValidateSPIRV(good[:len(good)-1]); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("unaligned err = %v", err)
	}
	badMagic := append([]byte(nil), good...)
	binary.LittleEndian.PutUint32(badMagic, 0xdeadbeef)
	if err := ValidateSPIRV(badMagic); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("bad magic err = %v", err)
	}
	badVersion := append([]byte(nil), good...)
	binary.LittleEndian.PutUint32(badVersion[4:], 0x00010600)
	if err := ValidateSPIRV(badVersion); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("bad version err = %v", err)
	}
	zeroCount := append([]byte(nil), good...)
	binary.LittleEndian.PutUint32(zeroCount[20:], 0)
	if err := ValidateSPIRV(zeroCount); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("zero word count err = %v", err)
	}
	overrun := append([]byte(nil), good...)
	binary.LittleEndian.PutUint32(overrun[20:], (1000<<16)|spvOpCapability)
	if err := ValidateSPIRV(overrun); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("overrun err = %v", err)
	}
	// Modul kosong yang valid secara header tetapi tanpa entry point.
	emptyHeader := make([]byte, 20)
	binary.LittleEndian.PutUint32(emptyHeader[0:], spvMagic)
	binary.LittleEndian.PutUint32(emptyHeader[4:], spvVersion)
	binary.LittleEndian.PutUint32(emptyHeader[12:], 2)
	if err := ValidateSPIRV(emptyHeader); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("empty module err = %v", err)
	}
}

func itoa(v int) string {
	if v == 0 {
		return "0"
	}
	var buf [20]byte
	pos := len(buf)
	neg := v < 0
	if neg {
		v = -v
	}
	for v > 0 {
		pos--
		buf[pos] = byte('0' + v%10)
		v /= 10
	}
	if neg {
		pos--
		buf[pos] = '-'
	}
	return string(buf[pos:])
}

func mustBinaryKernel(t *testing.T, op Op, a, b []int64) Kernel {
	t.Helper()
	out, err := broadcastShape(a, b)
	if err != nil {
		t.Fatalf("broadcastShape: %v", err)
	}
	k, err := NewElementwiseKernel("k_"+string(op), op, a, b, out)
	if err != nil {
		t.Fatalf("NewElementwiseKernel: %v", err)
	}
	return k
}

func mustUnaryKernel(t *testing.T, op Op, shape []int64) Kernel {
	t.Helper()
	k, err := NewUnaryKernel("k_"+string(op), op, shape, shape)
	if err != nil {
		t.Fatalf("NewUnaryKernel: %v", err)
	}
	return k
}

func mustReduceKernel(t *testing.T, op Op, shape []int64) Kernel {
	t.Helper()
	k, err := NewReduceKernel("k_"+string(op), op, shape, []int64{})
	if err != nil {
		t.Fatalf("NewReduceKernel: %v", err)
	}
	return k
}

func mustMatMulKernel(t *testing.T, a, b, out []int64) Kernel {
	t.Helper()
	k, err := NewMatMulKernel("k_mm", a, b, out)
	if err != nil {
		t.Fatalf("NewMatMulKernel: %v", err)
	}
	return k
}

func countDecorations(data []byte, decoration, target uint32) int {
	words := len(data) / 4
	count := 0
	for i := 5; i < words; {
		w := binary.LittleEndian.Uint32(data[i*4:])
		wc := int(w >> 16)
		op := uint16(w & 0xffff)
		if wc == 0 {
			break
		}
		if op == spvOpDecorate && wc >= 3 {
			d := binary.LittleEndian.Uint32(data[(i+2)*4:])
			p := binary.LittleEndian.Uint32(data[(i+3)*4:])
			if d == decoration && p == target {
				count++
			}
		}
		i += wc
	}
	return count
}

func testGraphForEmit(t *testing.T) *compiler.Graph {
	t.Helper()
	g := compiler.NewGraph("emit")
	a := mustValue(t, g, dtype.Float32, 2, 2)
	b := mustValue(t, g, dtype.Float32, 2, 2)
	mm := mustNode(t, g, compiler.OpMatMul, a, b)
	relu := mustNode(t, g, compiler.OpRelu, mm.Outputs[0])
	mustNode(t, g, compiler.OpOutput, relu.Outputs[0])
	return g
}

// TestKernelNameRejectsControlCharacters adalah regresi bug-hunt 2026-12-20
// (BUG-2): nama kernel dicetak apa adanya ke komentar WGSL, sehingga nama
// dengan karakter kontrol (newline/CR/tab) harus ditolak validasi — bukan
// merusak atau menyuntikkan source shader yang dihasilkan.
func TestKernelNameRejectsControlCharacters(t *testing.T) {
	badNames := []string{
		"bad\nname",
		"bad\rname",
		"bad\tname",
		"bad\x0bname",
		"bad\x7fname",
	}
	for _, name := range badNames {
		_, err := NewElementwiseKernel(name, OpAdd, []int64{2, 3}, []int64{1, 3}, []int64{2, 3})
		if err == nil {
			t.Fatalf("nama %q harus ditolak", name)
		}
		if !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("nama %q: err = %v, want ErrInvalidArgument", name, err)
		}
	}
	// Nama aman tetap diterima (termasuk karakter non-Kontrol umum).
	k, err := NewElementwiseKernel("lw_add-1.0_x", OpAdd, []int64{2, 3}, []int64{1, 3}, []int64{2, 3})
	if err != nil {
		t.Fatalf("nama aman ditolak: %v", err)
	}
	if err := k.Validate(); err != nil {
		t.Fatalf("validate nama aman: %v", err)
	}
}
