package quantization

import (
	"errors"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestGPTQRejectsSparseAndStaleGidx memastikan varian sparse GPTQ dan
// g_idx tanpa desc_act ditolak secara eksplisit, bukan ditafsir ulang.
func TestGPTQRejectsSparseAndStaleGidx(t *testing.T) {
	qweight, qzeros, scales := gptqFixtureTensors(t)
	defer qweight.Close()
	defer qzeros.Close()
	defer scales.Close()

	if _, err := DequantizeGPTQWeight(qweight, qzeros, scales, nil, GPTQConfig{Bits: 4, GroupSize: 4, Sparse: true}); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("sparse GPTQ: got %v, want ErrUnsupportedOperation", err)
	} else if !strings.Contains(err.Error(), "sparse") {
		t.Fatalf("sparse GPTQ error = %q, want mention of sparse", err.Error())
	}

	gidx := gptqTestTensor(t, []int32{0, 0, 0, 0, 1, 1, 1, 1}, 8)
	defer gidx.Close()
	if _, err := DequantizeGPTQWeight(qweight, qzeros, scales, gidx, GPTQConfig{Bits: 4, GroupSize: 4, DescAct: false}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("gidx without desc_act: got %v, want ErrInvalidArgument", err)
	} else if !strings.Contains(err.Error(), "desc_act") {
		t.Fatalf("gidx error = %q, want mention of desc_act", err.Error())
	}
}

// TestAWQRejectsNonGEMMPacking memastikan varian packing GEMV/marlin
// ditolak secara eksplisit alih-alih didekode dengan urutan lane GEMM.
func TestAWQRejectsNonGEMMPacking(t *testing.T) {
	b128 := int32(128)
	qweight := awqTestTensor(t, []int32{
		int32(130) | b128<<8 | b128<<16 | b128<<24,
		b128 | b128<<8 | b128<<16 | b128<<24,
		b128 | b128<<8 | b128<<16 | b128<<24,
		b128 | b128<<8 | b128<<16 | b128<<24,
	}, 4, 1)
	defer qweight.Close()
	qzeros := awqTestTensor(t, []int32{b128 | b128<<8 | b128<<16 | b128<<24}, 1, 1)
	defer qzeros.Close()
	scales := awqTestTensor(t, []float32{0.5, 0.5, 0.5, 0.5}, 1, 4)
	defer scales.Close()

	for _, packing := range []string{"gemv", "gemv-fast", "llm-awq", "marlin", "awq_marlin"} {
		if _, err := DequantizeAWQWeight(qweight, qzeros, scales, AWQConfig{Bits: 8, GroupSize: 4, Packing: packing}); !errors.Is(err, errs.ErrUnsupportedOperation) {
			t.Fatalf("packing %q: got %v, want ErrUnsupportedOperation", packing, err)
		} else if !strings.Contains(err.Error(), "packing") {
			t.Fatalf("packing %q error = %q, want mention of packing", packing, err.Error())
		}
	}
	// Kemasan GEMM (termasuk kapitalisasi) tetap diterima.
	result, err := DequantizeAWQWeight(qweight, qzeros, scales, AWQConfig{Bits: 8, GroupSize: 4, Packing: "GEMM"})
	if err != nil {
		t.Fatalf("GEMM packing: %v", err)
	}
	_ = result.Close()
}

// TestEXL2RejectsSparseAndBadBits memastikan varian sparse EXL2 dan
// bit-width per grup di luar subset ditolak secara eksplisit.
func TestEXL2RejectsSparseAndBadBits(t *testing.T) {
	if _, err := DequantizeEXL2Weight(nil, nil, nil, nil, nil, EXL2Config{GroupSizes: []int64{32}, OutFeatures: 32, Sparse: true}); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("sparse EXL2: got %v, want ErrUnsupportedOperation", err)
	}

	// Satu grup 32 baris @7bit: di luar subset {2,3,4,5,6,8}.
	qweight := exl2TestTensor(t, make([]int32, 7*32), 7, 32)
	defer qweight.Close()
	scaleCols := make([][]int32, 1)
	scaleCols[0] = make([]int32, 32)
	for i := range scaleCols[0] {
		scaleCols[0][i] = 1
	}
	qscale := exl2TestTensor(t, exl2QScalePacked(scaleCols), 1, 4)
	defer qscale.Close()
	qscaleMax := exl2TestTensor(t, []tensor.Float16Bits{0x3800}, 1)
	defer qscaleMax.Close()
	qgroups := exl2TestTensor(t, []int16{7, 0}, 2)
	defer qgroups.Close()
	invperm := make([]int32, 32)
	for i := range invperm {
		invperm[i] = int32(i)
	}
	qinvperm := exl2TestTensor(t, invperm, 32)
	defer qinvperm.Close()

	if _, err := DequantizeEXL2Weight(qweight, qscale, qscaleMax, qgroups, qinvperm,
		EXL2Config{GroupSizes: []int64{32}, OutFeatures: 32}); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("EXL2 bits=7: got %v, want ErrUnsupportedOperation", err)
	}
}

// TestCrossSchemeTensorsRejected memastikan tensor satu skema yang
// diberikan ke decoder skema lain ditolak oleh validasi bentuk/dtype
// skema tujuan, bukan didekode diam-diam dengan tafsir yang salah.
func TestCrossSchemeTensorsRejected(t *testing.T) {
	// Tensor GPTQ (fixture in=8,out=2) ke decoder AWQ.
	gq, gz, gs := gptqFixtureTensors(t)
	defer gq.Close()
	defer gz.Close()
	defer gs.Close()
	if _, err := DequantizeAWQWeight(gq, gz, gs, AWQConfig{Bits: 4, GroupSize: 4}); err == nil {
		t.Fatal("GPTQ tensors accepted by AWQ decoder, want rejection")
	} else if !strings.Contains(err.Error(), "AWQ") {
		t.Fatalf("GPTQ->AWQ error = %q, want AWQ context", err.Error())
	}

	// Tensor AWQ 8-bit (in=4,out=4) ke decoder GPTQ.
	b128 := int32(128)
	aw := awqTestTensor(t, []int32{
		int32(130) | b128<<8 | b128<<16 | b128<<24,
		b128 | b128<<8 | b128<<16 | b128<<24,
		b128 | b128<<8 | b128<<16 | b128<<24,
		b128 | b128<<8 | b128<<16 | b128<<24,
	}, 4, 1)
	defer aw.Close()
	az := awqTestTensor(t, []int32{b128 | b128<<8 | b128<<16 | b128<<24}, 1, 1)
	defer az.Close()
	asc := awqTestTensor(t, []float32{0.5, 0.5, 0.5, 0.5}, 1, 4)
	defer asc.Close()
	if _, err := DequantizeGPTQWeight(aw, az, asc, nil, GPTQConfig{Bits: 8, GroupSize: 4}); err == nil {
		t.Fatal("AWQ tensors accepted by GPTQ decoder, want rejection")
	} else if !strings.Contains(err.Error(), "GPTQ") {
		t.Fatalf("AWQ->GPTQ error = %q, want GPTQ context", err.Error())
	}

	// Tensor EXL2 (q_weight [7,32] dari fixture bits=7) ke decoder GPTQ.
	eq := exl2TestTensor(t, make([]int32, 7*32), 7, 32)
	defer eq.Close()
	maxT := exl2TestTensor(t, []tensor.Float16Bits{0x3800}, 1)
	defer maxT.Close()
	if _, err := DequantizeGPTQWeight(eq, nil, maxT, nil, GPTQConfig{Bits: 4, GroupSize: 32}); err == nil {
		t.Fatal("EXL2 tensors accepted by GPTQ decoder, want rejection")
	} else if !strings.Contains(err.Error(), "GPTQ") {
		t.Fatalf("EXL2->GPTQ error = %q, want GPTQ context", err.Error())
	}
}
