package interop

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestDeriveEXL2LinearMetadata menguji penurunan GroupSizes dari q_groups
// seperti sensus fixture terpin T41.3: bits 5 dengan 5 packed rows berarti
// tepat 32 baris grup.
func TestDeriveEXL2LinearMetadata(t *testing.T) {
	derived, err := DeriveEXL2LinearMetadata(exl2MetaTensors(t, 5, 0, 5), metaEXL2Prefix, 32)
	if err != nil {
		t.Fatalf("DeriveEXL2LinearMetadata bits5: %v", err)
	}
	if len(derived.GroupSizes) != 1 || derived.GroupSizes[0] != 32 || derived.OutFeatures != 32 {
		t.Fatalf("derived = %+v, want groups [32] out 32", derived)
	}
	// 5 packed rows pada 6 bit tidak habis dibagi menjadi baris bulat.
	if _, err := DeriveEXL2LinearMetadata(exl2MetaTensors(t, 6, 0, 5), metaEXL2Prefix, 32); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("non-divisible derivation error = %v, want ErrInvalidArgument", err)
	}
	// Start row bukan nol pada grup pertama.
	if _, err := DeriveEXL2LinearMetadata(exl2MetaTensors(t, 4, 1, 4), metaEXL2Prefix, 32); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("startRow=1 derivation error = %v, want ErrInvalidArgument", err)
	}
	// Jumlah baris terderivasi tidak sama dengan panjang q_invperm.
	if _, err := DeriveEXL2LinearMetadata(exl2MetaTensors(t, 4, 0, 4), metaEXL2Prefix, 64); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("wrong outFeatures derivation error = %v, want ErrInvalidArgument", err)
	}
}

func denseDims(t *testing.T, value *tensor.Tensor) []int64 {
	t.Helper()
	metadata, err := value.Metadata()
	if err != nil {
		t.Fatalf("dense Metadata: %v", err)
	}
	return metadata.Shape().Dims()
}

func TestQuantizedMetadataArtifactBridge(t *testing.T) {
	limits := DefaultArtifactContractLimits()
	gptq, err := NewGPTQLinearMetadata(4, 128, true, false, false)
	if err != nil {
		t.Fatalf("gptq metadata: %v", err)
	}
	bridge := gptq.ArtifactQuantization()
	if err := bridge.Validate(limits); err != nil {
		t.Fatalf("GPTQ bridge Validate: %v", err)
	}
	if bridge.Encoding != "gptq" || bridge.Bits != 4 || bridge.GroupSize != 128 {
		t.Fatalf("GPTQ bridge = %+v, want gptq/4/128", *bridge)
	}
	awq, err := NewAWQLinearMetadata(4, 128, true)
	if err != nil {
		t.Fatalf("awq metadata: %v", err)
	}
	if bridge := awq.ArtifactQuantization(); bridge.Encoding != "awq" || bridge.Validate(limits) != nil {
		t.Fatalf("AWQ bridge = %+v, want valid awq summary", *bridge)
	}
	exl2, err := NewEXL2LinearMetadata([]int64{896}, 4864)
	if err != nil {
		t.Fatalf("exl2 metadata: %v", err)
	}
	if bridge := exl2.ArtifactQuantization(); bridge.Encoding != "exl2" || bridge.Bits != 0 || bridge.Validate(limits) != nil {
		t.Fatalf("EXL2 bridge = %+v, want valid exl2 summary with variable bits omitted", *bridge)
	}
	if got := exl2.Config(); got.OutFeatures != 4864 || len(got.GroupSizes) != 1 || got.GroupSizes[0] != 896 {
		t.Fatalf("EXL2 decoder config = %+v, want groups [896] out 4864", got)
	}
}

// TestGPTQDecodeNonContiguousPackedTensor membuktikan decoder membaca
// tensor terpaket non-contiguous (view transpos) dalam urutan logis:
// qweight logis [1,2] disimpan sebagai tensor [2,1] tertranspos.
func TestGPTQDecodeNonContiguousPackedTensor(t *testing.T) {
	meta, err := NewGPTQLinearMetadata(4, 4, false, false, false)
	if err != nil {
		t.Fatalf("metadata: %v", err)
	}
	tensors := gptqMetaTensors(t, false, false)
	packed := func(values ...uint32) int32 {
		var word uint32
		for i, v := range values {
			word |= (v & 0xF) << (4 * uint(i))
		}
		return int32(word)
	}
	// Fisik [2,1] berisi kolom transpos dari logis [1,2] pada fixture builder.
	stored := metaTensor(t, "qweight-stored", []int32{
		packed(9, 8, 8, 8, 8, 8, 8, 8),
		packed(8, 8, 8, 8, 8, 8, 8, 6),
	}, 2, 1)
	view, err := stored.Transpose(1, 0)
	if err != nil {
		t.Fatalf("Transpose qweight: %v", err)
	}
	t.Cleanup(func() { _ = view.Close() })
	tensors[metaGPTQPrefix+".qweight"] = view
	dense, err := DecodeGPTQLinearWeightWithMetadata(tensors, metaGPTQPrefix, meta)
	if err != nil {
		t.Fatalf("decode non-contiguous qweight: %v", err)
	}
	defer dense.Close()
	values, err := tensor.Read[float32](dense)
	if err != nil {
		t.Fatalf("tensor.Read dense: %v", err)
	}
	want := []float32{0.5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -0.5}
	for i := range want {
		if values[i] != want[i] {
			t.Fatalf("dense[%d] = %v, want %v", i, values[i], want[i])
		}
	}
}

// TestEXL2DecodeRejectsDuplicateInvperm: permutasi dengan baris duplikat
// harus ditolak decoder (validasi metadata hanya memeriksa bentuk).
func TestEXL2DecodeRejectsDuplicateInvperm(t *testing.T) {
	meta, err := NewEXL2LinearMetadata([]int64{32}, 32)
	if err != nil {
		t.Fatalf("metadata: %v", err)
	}
	tensors := exl2MetaTensors(t, 4, 0, 4)
	dup := make([]int32, 32)
	for i := range dup {
		dup[i] = 0
	}
	tensors[metaEXL2Prefix+".q_invperm"] = metaTensor(t, "invperm-dup", dup, 32)
	if _, err := DecodeEXL2LinearWeightWithMetadata(tensors, metaEXL2Prefix, meta); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("duplicate invperm error = %v, want ErrInvalidArgument", err)
	}
}

// TestAWQDecodeZeroScales: scales nol menghasilkan bobot nol finite.
func TestAWQDecodeZeroScales(t *testing.T) {
	meta, err := NewAWQLinearMetadata(8, 4, true)
	if err != nil {
		t.Fatalf("metadata: %v", err)
	}
	tensors := awqMetaTensors(t)
	tensors[metaAWQPrefix+".scales"] = metaTensor(t, "awq-scales-zero", []float32{0, 0, 0, 0}, 1, 4)
	dense, err := DecodeAWQLinearWeightWithMetadata(tensors, metaAWQPrefix, meta)
	if err != nil {
		t.Fatalf("decode zero scales: %v", err)
	}
	defer dense.Close()
	values, err := tensor.Read[float32](dense)
	if err != nil {
		t.Fatalf("tensor.Read dense: %v", err)
	}
	for i, v := range values {
		if v != 0 {
			t.Fatalf("zero-scale dense[%d] = %v, want 0", i, v)
		}
	}
}

// TestDecodeGPTQWithMetadataSpacedPrefix: prefix dengan spasi pinggir
// harus dinormalisasi sebelum pencarian g_idx (regresi review: pencarian
// memakai prefix mentah sehingga g_idx sekuensial tidak terdeteksi dan
// decoder menolaknya).
func TestDecodeGPTQWithMetadataSpacedPrefix(t *testing.T) {
	meta, err := NewGPTQLinearMetadata(4, 4, false, false, false)
	if err != nil {
		t.Fatalf("metadata: %v", err)
	}
	tensors := gptqMetaTensors(t, false, true) // gidx sekuensial hadir
	dense, err := DecodeGPTQLinearWeightWithMetadata(tensors, "  "+metaGPTQPrefix+"  ", meta)
	if err != nil {
		t.Fatalf("decode with spaced prefix: %v", err)
	}
	defer dense.Close()
}
