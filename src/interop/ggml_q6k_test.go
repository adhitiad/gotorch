package interop

import (
	"encoding/binary"
	"errors"
	"math"
	"math/rand"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

// Toleransi terdeklarasi T36.1 untuk Q6_K:
//   - Golden dyadic (skala pangkat dua, hasil eksak dalam float32):
//     kesamaan persis nilai-per-nilai.
//   - Diferensial acak terhadap formula per-elemen independen di berkas
//     ini: kesamaan bitwise, karena urutan operasi float32-nya sama
//     (d * skala * (code-32) dievaluasi kiri-ke-kanan).
//   - DotGGMLTensorFloat32 vs jumlah manual atas nilai hasil dekode:
//     |selisih| <= 1e-6 * max(1, |jumlah|) (akumulator float64 sekuensial
//     pada kedua sisi; batas ini longgar terhadap hasil persis 0).
//
// Toleransi paritas terhadap runtime eksternal (logit/token model utuh)
// bukan urusan sini; itu dideklarasikan pada kualifikasi T36.4.

// buildQ6KBlockFromCodes menyusun satu blok Q6_K dari kode logis 0..63 per
// posisi, skala int8 per sub-blok 16 nilai, dan bit float16 skala super-blok.
// Pemetaan posisi->byte/nibble mengikuti struktur loop upstream.
func buildQ6KBlockFromCodes(t *testing.T, codes [256]int, scales [16]int8, dBits uint16) []byte {
	t.Helper()
	block := make([]byte, 210)
	ql := block[0:128]
	qh := block[128:192]
	for i, code := range codes {
		if code < 0 || code > 63 {
			t.Fatalf("kode posisi %d di luar 0..63: %d", i, code)
		}
		half := i / 128
		r := i % 128
		quarter := r / 32
		l := r % 32
		qlIdx := half*64 + l
		if quarter%2 == 1 {
			qlIdx += 32
		}
		if quarter < 2 {
			ql[qlIdx] |= byte(code & 0x0f)
		} else {
			ql[qlIdx] |= byte(code&0x0f) << 4
		}
		qh[half*32+l] |= byte((code>>4)&3) << uint(quarter*2)
	}
	for i, s := range scales {
		block[192+i] = byte(s)
	}
	binary.LittleEndian.PutUint16(block[208:210], dBits)
	return block
}

// q6KExpectedValueFormula adalah formula per-elemen independen (indeksasi
// langsung per posisi) yang dipakai sebagai pembanding diferensial; rumus
// ini ditulis dari spesifikasi layout, bukan dengan meniru loop produksi.
func q6KExpectedValueFormula(block []byte) []float32 {
	out := make([]float32, 256)
	d := ggmlHalfToFloat32(binary.LittleEndian.Uint16(block[208:210]))
	for i := 0; i < 256; i++ {
		half := i / 128
		r := i % 128
		quarter := r / 32
		l := r % 32
		qlIdx := half*64 + l
		if quarter%2 == 1 {
			qlIdx += 32
		}
		var nib int32
		if quarter < 2 {
			nib = int32(block[qlIdx] & 0x0f)
		} else {
			nib = int32(block[qlIdx] >> 4)
		}
		code := nib | int32((block[128+half*32+l]>>uint(quarter*2))&3)<<4
		scaleIdx := half*8 + l/16 + quarter*2
		out[i] = d * float32(int8(block[192+scaleIdx])) * float32(code-32)
	}
	return out
}

func TestQ6KGoldenDyadicBlocks(t *testing.T) {
	t.Run("skala_super_1_semua_subskala_1", func(t *testing.T) {
		var codes [256]int
		for i := range codes {
			codes[i] = 32 // (32-32)=0: semua nol kecuali yang diubah
		}
		codes[0] = 63
		codes[1] = 0
		codes[32] = 48
		codes[64] = 33
		codes[127] = 63
		codes[128] = 63
		codes[255] = 0
		var scales [16]int8
		for i := range scales {
			scales[i] = 1
		}
		block := buildQ6KBlockFromCodes(t, codes, scales, 0x3C00) // d=1
		values, err := DequantizeGGMLTensor(GGMLTypeQ6_K, block, 256)
		if err != nil {
			t.Fatalf("Dequantize Q6_K: %v", err)
		}
		want := make([]float32, 256)
		want[0] = 31
		want[1] = -32
		want[32] = 16
		want[64] = 1
		want[127] = 31
		want[128] = 31
		want[255] = -32
		for i := range want {
			if values[i] != want[i] {
				t.Fatalf("posisi %d: got %v want %v", i, values[i], want[i])
			}
		}
	})

	t.Run("subskala_beragam_dan_paruh_kedua", func(t *testing.T) {
		var codes [256]int
		for i := range codes {
			codes[i] = 32
		}
		codes[0] = 40  // skala[0]=3:  2 * 3 * 8    = 48
		codes[16] = 16 // skala[1]=-2: 2 * -2 * -16 = 64
		codes[80] = 0  // skala[5]=-1: 2 * -1 * -32 = 64
		codes[128] = 63
		codes[144] = 0 // skala[9]=-3: 2 * -3 * -32 = 192
		var scales [16]int8
		for i := range scales {
			scales[i] = 1
		}
		scales[0] = 3
		scales[1] = -2
		scales[5] = -1
		scales[9] = -3
		block := buildQ6KBlockFromCodes(t, codes, scales, 0x4000) // d=2
		values, err := DequantizeGGMLTensor(GGMLTypeQ6_K, block, 256)
		if err != nil {
			t.Fatalf("Dequantize Q6_K: %v", err)
		}
		want := make([]float32, 256)
		want[0] = 48
		want[16] = 64
		want[80] = 64
		want[128] = 62 // 2 * 1 * 31
		want[144] = 192
		for i := range want {
			if values[i] != want[i] {
				t.Fatalf("posisi %d: got %v want %v", i, values[i], want[i])
			}
		}
	})

	t.Run("skala_super_nol_menghasilkan_nol", func(t *testing.T) {
		var codes [256]int
		var scales [16]int8
		for i := range codes {
			codes[i] = i % 64
		}
		for i := range scales {
			scales[i] = int8(i - 8)
		}
		block := buildQ6KBlockFromCodes(t, codes, scales, 0x0000) // d=0
		values, err := DequantizeGGMLTensor(GGMLTypeQ6_K, block, 256)
		if err != nil {
			t.Fatalf("Dequantize Q6_K: %v", err)
		}
		for i, v := range values {
			if v != 0 {
				t.Fatalf("posisi %d: got %v want 0", i, v)
			}
		}
	})

	t.Run("skala_super_subnormal_terkecil", func(t *testing.T) {
		var codes [256]int
		for i := range codes {
			codes[i] = 32
		}
		codes[255] = 63
		var scales [16]int8
		for i := range scales {
			scales[i] = 1
		}
		block := buildQ6KBlockFromCodes(t, codes, scales, 0x0001) // d=2^-24
		values, err := DequantizeGGMLTensor(GGMLTypeQ6_K, block, 256)
		if err != nil {
			t.Fatalf("Dequantize Q6_K: %v", err)
		}
		want := float32(math.Ldexp(31, -24))
		if values[255] != want {
			t.Fatalf("posisi 255: got %v want %v", values[255], want)
		}
	})
}

func TestQ6KDifferentialRandomBlocks(t *testing.T) {
	rng := rand.New(rand.NewSource(20261211))
	dChoices := []uint16{0x3800, 0x3C00, 0x4000, 0xBC00, 0x3400} // 0.5, 1, 2, -0.5, 0.25
	for iter := 0; iter < 64; iter++ {
		block := make([]byte, 210)
		if _, err := rng.Read(block); err != nil {
			t.Fatalf("rng: %v", err)
		}
		binary.LittleEndian.PutUint16(block[208:210], dChoices[iter%len(dChoices)])
		want := q6KExpectedValueFormula(block)
		got, err := DequantizeGGMLTensor(GGMLTypeQ6_K, block, 256)
		if err != nil {
			t.Fatalf("iter %d Dequantize Q6_K: %v", iter, err)
		}
		for i := range want {
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				t.Fatalf("iter %d posisi %d: got %v want %v (bitwise)", iter, i, got[i], want[i])
			}
		}
	}
}

func TestQ6KMultiBlockAndDot(t *testing.T) {
	var codes [256]int
	for i := range codes {
		codes[i] = (i * 7) % 64
	}
	var scales [16]int8
	for i := range scales {
		scales[i] = int8(i - 4)
	}
	scales[0] = 2
	blockA := buildQ6KBlockFromCodes(t, codes, scales, 0x3800) // d=0.5
	blockB := buildQ6KBlockFromCodes(t, codes, scales, 0x4000) // d=2
	payload := append(append([]byte(nil), blockA...), blockB...)

	values, err := DequantizeGGMLTensor(GGMLTypeQ6_K, payload, 512)
	if err != nil {
		t.Fatalf("Dequantize Q6_K 2 blok: %v", err)
	}
	if len(values) != 512 {
		t.Fatalf("panjang = %d want 512", len(values))
	}
	wantA := q6KExpectedValueFormula(blockA)
	wantB := q6KExpectedValueFormula(blockB)
	for i := 0; i < 256; i++ {
		if values[i] != wantA[i] || values[256+i] != wantB[i] {
			t.Fatalf("posisi %d: got (%v,%v) want (%v,%v)", i, values[i], values[256+i], wantA[i], wantB[i])
		}
	}

	input := make([]float32, 512)
	var wantDot float64
	for i := range input {
		input[i] = float32((i*7)%11 - 5)
	}
	for i, v := range values {
		wantDot += float64(input[i]) * float64(v)
	}
	gotDot, err := DotGGMLTensorFloat32(input, GGMLTypeQ6_K, payload)
	if err != nil {
		t.Fatalf("DotGGMLTensorFloat32 Q6_K: %v", err)
	}
	limit := 1e-6 * math.Max(1, math.Abs(wantDot))
	if math.Abs(gotDot-wantDot) > limit {
		t.Fatalf("dot got %v want %v (batas %v)", gotDot, wantDot, limit)
	}
}

func TestQ6KRejections(t *testing.T) {
	block := buildQ6KBlockFromCodes(t, [256]int{}, [16]int8{}, 0x3C00)

	t.Run("payload_terpotong", func(t *testing.T) {
		if _, err := DequantizeGGMLTensor(GGMLTypeQ6_K, block[:209], 256); !errors.Is(err, errs.ErrInvalidSerialization) {
			t.Fatalf("err = %v want ErrInvalidSerialization", err)
		}
	})
	t.Run("payload_kelebihan", func(t *testing.T) {
		long := append(append([]byte(nil), block...), 0)
		if _, err := DequantizeGGMLTensor(GGMLTypeQ6_K, long, 256); !errors.Is(err, errs.ErrInvalidSerialization) {
			t.Fatalf("err = %v want ErrInvalidSerialization", err)
		}
	})
	t.Run("elemen_bukan_kelipatan_256", func(t *testing.T) {
		if _, err := DequantizeGGMLTensor(GGMLTypeQ6_K, block, 255); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("err = %v want ErrInvalidArgument", err)
		}
	})
	t.Run("elemen_negatif", func(t *testing.T) {
		if _, err := DequantizeGGMLTensor(GGMLTypeQ6_K, block, -256); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("err = %v want ErrInvalidArgument", err)
		}
	})
	t.Run("blok_pendek_pada_decoder", func(t *testing.T) {
		if err := decodeGGMLBlock(GGMLTypeQ6_K, block[:100], make([]float32, 256)); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("err = %v want ErrInvalidArgument", err)
		}
		if err := decodeQ6KBlock(block, make([]float32, 255)); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("err = %v want ErrInvalidArgument", err)
		}
	})
	t.Run("tipe_k_lain_tetap_ditolak", func(t *testing.T) {
		for _, typ := range []GGMLType{GGMLTypeQ2_K, GGMLTypeQ3_K, GGMLTypeQ4_K, GGMLTypeQ5_K, GGMLTypeQ8_K} {
			if _, err := DequantizeGGMLTensor(typ, []byte{0}, 256); !errors.Is(err, errs.ErrUnsupportedOperation) {
				t.Fatalf("tipe %s err = %v want ErrUnsupportedOperation", typ, err)
			}
		}
	})
}

func TestQ6KRegistry(t *testing.T) {
	elems, bytes, ok := GGMLTypeQ6_K.BlockLayout()
	if !ok || elems != 256 || bytes != 210 {
		t.Fatalf("layout Q6_K = (%d,%d,%v) want (256,210,true)", elems, bytes, ok)
	}
	found := false
	for _, typ := range GGMLTypes() {
		if typ == GGMLTypeQ6_K {
			found = true
		}
	}
	if !found {
		t.Fatal("GGMLTypes() harus memuat Q6_K sebagai tipe terdekode")
	}
	got, err := GGMLTensorBytes(GGMLTypeQ6_K, 512)
	if err != nil || got != 420 {
		t.Fatalf("GGMLTensorBytes(Q6_K,512) = (%d,%v) want (420,nil)", got, err)
	}
}
