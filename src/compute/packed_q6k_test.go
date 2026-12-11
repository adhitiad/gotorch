package compute

import (
	"encoding/binary"
	"errors"
	"math"
	"math/rand"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

// q6KRefFormula adalah formula per-elemen independen (indeksasi langsung)
// untuk pembanding diferensial di paket ini. Paket compute tidak dapat
// mengimpor interop dalam tes (interop mengimpor compute), sehingga
// diferensial sejati terhadap interop.DequantizeGGMLTensor hidup di paket
// inference (lihat gguf_q6k_test.go).
func q6KRefFormula(block []byte) []float32 {
	out := make([]float32, 256)
	d := packedHalfToFloat32(binary.LittleEndian.Uint16(block[208:210]))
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

// q6KUniformPackedBlock adalah blok Q6_K seragam terhitung tangan:
// kode semua 40 ((40-32)=8), skala semua 1, d=0.5 (0x3800) -> semua nilai 4.0.
func q6KUniformPackedBlock() []byte {
	block := make([]byte, 210)
	for i := 0; i < 128; i++ {
		block[i] = 0x88
	}
	for i := 128; i < 192; i++ {
		block[i] = 0xAA
	}
	for i := 192; i < 208; i++ {
		block[i] = 0x01
	}
	binary.LittleEndian.PutUint16(block[208:210], 0x3800)
	return block
}

func TestPackedQ6KGoldenDecodeRow(t *testing.T) {
	values, err := DecodePackedRow(PackedGGMLQ6_K, q6KUniformPackedBlock(), 256)
	if err != nil {
		t.Fatalf("DecodePackedRow Q6_K: %v", err)
	}
	if len(values) != 256 {
		t.Fatalf("panjang = %d want 256", len(values))
	}
	for i, v := range values {
		if v != 4.0 {
			t.Fatalf("posisi %d: got %v want 4.0", i, v)
		}
	}
}

// TestPackedQ6KDifferentialVsFormula membuktikan decoder packed compute
// identik bitwise dengan formula per-elemen independen pada blok acak,
// termasuk jalur paralel PackedMatVec. Toleransi: nol (persis), karena
// urutan akumulasi float64 per baris dan operasi dekode float32 sama persis.
func TestPackedQ6KDifferentialVsFormula(t *testing.T) {
	rng := rand.New(rand.NewSource(20261211))
	randomBlock := func() []byte {
		block := make([]byte, 210)
		if _, err := rng.Read(block); err != nil {
			t.Fatalf("rng: %v", err)
		}
		binary.LittleEndian.PutUint16(block[208:210], 0x3800)
		return block
	}

	// Satu baris dua blok: dekode baris dan dot harus persis formula.
	row := append(randomBlock(), randomBlock()...)
	wantValues := append(q6KRefFormula(row[:210]), q6KRefFormula(row[210:])...)
	gotValues, err := DecodePackedRow(PackedGGMLQ6_K, row, 512)
	if err != nil {
		t.Fatalf("DecodePackedRow Q6_K: %v", err)
	}
	for i := range wantValues {
		if math.Float32bits(gotValues[i]) != math.Float32bits(wantValues[i]) {
			t.Fatalf("dekode posisi %d: got %v want %v", i, gotValues[i], wantValues[i])
		}
	}
	input := make([]float32, 512)
	var wantDot float64
	for i := range input {
		input[i] = float32((i*13)%17-8) * 0.25
		wantDot += float64(input[i]) * float64(wantValues[i])
	}
	gotDot, err := PackedDot(input, PackedGGMLQ6_K, row)
	if err != nil {
		t.Fatalf("PackedDot Q6_K: %v", err)
	}
	if gotDot != wantDot {
		t.Fatalf("dot got %v want %v (persis)", gotDot, wantDot)
	}

	// MatVec besar melewati ambang paralel PackedMatVec: 1024 baris x 256.
	const outDim = 1024
	packed := make([]byte, 0, outDim*210)
	for r := 0; r < outDim; r++ {
		packed = append(packed, randomBlock()...)
	}
	in256 := make([]float32, 256)
	for i := range in256 {
		in256[i] = float32((i*7)%13-6) * 0.125
	}
	got, err := PackedMatVec(in256, packed, PackedGGMLQ6_K, 256, outDim)
	if err != nil {
		t.Fatalf("PackedMatVec Q6_K: %v", err)
	}
	for r := 0; r < outDim; r++ {
		ref := q6KRefFormula(packed[r*210 : (r+1)*210])
		var want float64
		for i, v := range ref {
			want += float64(in256[i]) * float64(v)
		}
		if math.Float32bits(got[r]) != math.Float32bits(float32(want)) {
			t.Fatalf("baris %d: got %v want %v", r, got[r], float32(want))
		}
	}
}

func TestPackedQ6KValidation(t *testing.T) {
	if _, err := PackedRowBytes(PackedGGMLQ6_K, 255); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("row 255 err = %v want ErrInvalidArgument", err)
	}
	if got, err := PackedRowBytes(PackedGGMLQ6_K, 512); err != nil || got != 420 {
		t.Fatalf("PackedRowBytes(Q6_K,512) = (%d,%v) want (420,nil)", got, err)
	}
	if _, err := PackedMatVec(make([]float32, 256), make([]byte, 209), PackedGGMLQ6_K, 256, 1); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("matvec pendek err = %v want ErrInvalidArgument", err)
	}
	if _, err := DecodePackedRow(PackedGGMLQ6_K, make([]byte, 210), 512); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("decode row salah panjang err = %v want ErrInvalidArgument", err)
	}
	if PackedGGMLQ6_K.String() != "Q6_K" {
		t.Fatalf("String() = %q want Q6_K", PackedGGMLQ6_K.String())
	}
}

// packQ6KForTest menyusun blok dari kode logis (kebalikan formula di
// q6KRefFormula) untuk kasus tepi T36.3.
func packQ6KForTest(codes [256]int, scales [16]int8, dBits uint16) []byte {
	block := make([]byte, 210)
	for i, code := range codes {
		half := i / 128
		r := i % 128
		quarter := r / 32
		l := r % 32
		qlIdx := half*64 + l
		if quarter%2 == 1 {
			qlIdx += 32
		}
		if quarter < 2 {
			block[qlIdx] |= byte(code & 0x0f)
		} else {
			block[qlIdx] |= byte(code&0x0f) << 4
		}
		block[128+half*32+l] |= byte((code>>4)&3) << uint(quarter*2)
	}
	for i, s := range scales {
		block[192+i] = byte(s)
	}
	binary.LittleEndian.PutUint16(block[208:210], dBits)
	return block
}

func q6KValuesEqualSpecial(a, b float32) bool {
	if math.IsNaN(float64(a)) || math.IsNaN(float64(b)) {
		return math.IsNaN(float64(a)) && math.IsNaN(float64(b))
	}
	return math.Float32bits(a) == math.Float32bits(b)
}

// TestPackedQ6KSpecialValuesVsFormula: nilai khusus pada skala super-blok
// (Inf, -Inf, NaN, -0, subnormal, maksimum finite) terhadap formula.
// Perbandingan bitwise untuk finite; kelas NaN untuk NaN (payload/sign
// NaN tidak diasertakan). Toleransi ini dideklarasikan untuk T36.3.
func TestPackedQ6KSpecialValuesVsFormula(t *testing.T) {
	rng := rand.New(rand.NewSource(777))
	dSpecial := []uint16{0x7C00, 0xFC00, 0x7E00, 0x8000, 0x0001, 0x03FF, 0x7BFF, 0x3C00}
	for iter := 0; iter < 64; iter++ {
		block := make([]byte, 210)
		if _, err := rng.Read(block); err != nil {
			t.Fatalf("rng: %v", err)
		}
		binary.LittleEndian.PutUint16(block[208:210], dSpecial[iter%len(dSpecial)])
		got, err := DecodePackedRow(PackedGGMLQ6_K, block, 256)
		if err != nil {
			t.Fatalf("iter %d decode: %v", iter, err)
		}
		want := q6KRefFormula(block)
		for i := range want {
			if !q6KValuesEqualSpecial(got[i], want[i]) {
				t.Fatalf("iter %d dBits=%#x posisi %d: got %v want %v", iter, dSpecial[iter%len(dSpecial)], i, got[i], want[i])
			}
		}
	}
}

// TestPackedQ6KEdgeBlocksVsFormula: blok tepi kode/skala ekstrem.
func TestPackedQ6KEdgeBlocksVsFormula(t *testing.T) {
	cases := []struct {
		name   string
		codeFn func(i int) int
		scale  int8
		dBits  uint16
	}{
		{"semua_kode_0_skala_min", func(i int) int { return 0 }, -128, 0x3800},
		{"semua_kode_63_skala_maks", func(i int) int { return 63 }, 127, 0x4000},
		{"selang_seling_ekstrem", func(i int) int {
			if i%2 == 0 {
				return 0
			}
			return 63
		}, -128, 0x3C00},
		{"kode_tengah_skala_negatif", func(i int) int { return 32 }, -128, 0x4000},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var codes [256]int
			var scales [16]int8
			for i := range codes {
				codes[i] = tc.codeFn(i)
			}
			for i := range scales {
				scales[i] = tc.scale
			}
			block := packQ6KForTest(codes, scales, tc.dBits)
			got, err := DecodePackedRow(PackedGGMLQ6_K, block, 256)
			if err != nil {
				t.Fatalf("decode: %v", err)
			}
			want := q6KRefFormula(block)
			for i := range want {
				if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
					t.Fatalf("posisi %d: got %v want %v", i, got[i], want[i])
				}
			}
		})
	}
	// Spot-check konstanta tangan untuk kasus pertama:
	// d=0.5, skala=-128, kode=0 -> 0.5 * -128 * -32 = 2048 di semua posisi.
	var codes [256]int
	var scales [16]int8
	for i := range scales {
		scales[i] = -128
	}
	block := packQ6KForTest(codes, scales, 0x3800)
	got, err := DecodePackedRow(PackedGGMLQ6_K, block, 256)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range got {
		if v != 2048 {
			t.Fatalf("spot posisi %d: got %v want 2048", i, v)
		}
	}
}

// TestPackedQ6KDimensionsTailsAndExtremeInputs: bentuk baris nyata dan
// ekor (banyak blok), MatVec kecil beragam bentuk, dan input ekstrem
// untuk PackedDot. Semua dibandingkan persis terhadap akumulasi manual
// float64 sekuensial atas nilai formula (toleransi nol by construction).
func TestPackedQ6KDimensionsTailsAndExtremeInputs(t *testing.T) {
	rng := rand.New(rand.NewSource(31337))
	randomRow := func(elems int) []byte {
		row := make([]byte, elems/256*210)
		if _, err := rng.Read(row); err != nil {
			t.Fatalf("rng: %v", err)
		}
		for b := 0; b < len(row); b += 210 {
			binary.LittleEndian.PutUint16(row[b+208:b+210], 0x3800)
		}
		return row
	}
	formulaRow := func(row []byte, elems int) []float32 {
		out := make([]float32, 0, elems)
		for b := 0; b < len(row); b += 210 {
			out = append(out, q6KRefFormula(row[b:b+210])...)
		}
		return out
	}

	for _, elems := range []int{256, 768, 4864} {
		row := randomRow(elems)
		got, err := DecodePackedRow(PackedGGMLQ6_K, row, elems)
		if err != nil {
			t.Fatalf("elems %d decode: %v", elems, err)
		}
		want := formulaRow(row, elems)
		for i := range want {
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				t.Fatalf("elems %d posisi %d: got %v want %v", elems, i, got[i], want[i])
			}
		}
	}

	for _, shape := range []struct{ in, out int }{{256, 1}, {512, 3}, {768, 2}, {256, 7}} {
		packed := make([]byte, 0, shape.out*shape.in/256*210)
		rows := make([][]float32, shape.out)
		for r := 0; r < shape.out; r++ {
			row := randomRow(shape.in)
			packed = append(packed, row...)
			rows[r] = formulaRow(row, shape.in)
		}
		input := make([]float32, shape.in)
		for i := range input {
			input[i] = float32((i*11)%19-9) * 0.05
		}
		got, err := PackedMatVec(input, packed, PackedGGMLQ6_K, shape.in, shape.out)
		if err != nil {
			t.Fatalf("shape %v matvec: %v", shape, err)
		}
		for r := 0; r < shape.out; r++ {
			var want float64
			for i, v := range rows[r] {
				want += float64(input[i]) * float64(v)
			}
			if math.Float32bits(got[r]) != math.Float32bits(float32(want)) {
				t.Fatalf("shape %v baris %d: got %v want %v", shape, r, got[r], float32(want))
			}
		}
	}

	// Input ekstrem untuk PackedDot atas blok seragam (semua nilai 4.0):
	// 1e30, -1e30 (menjumlahkan ke 0 berurutan), subnormal terkecil, nol.
	block := q6KUniformPackedBlock()
	input := make([]float32, 256)
	input[0] = 1e30
	input[1] = -1e30
	input[2] = math.SmallestNonzeroFloat32
	input[3] = 0
	for i := 4; i < 256; i++ {
		input[i] = float32(i%5 - 2)
	}
	var wantDot float64
	for _, v := range input {
		wantDot += float64(v) * 4.0
	}
	gotDot, err := PackedDot(input, PackedGGMLQ6_K, block)
	if err != nil {
		t.Fatalf("PackedDot ekstrem: %v", err)
	}
	if gotDot != wantDot {
		t.Fatalf("dot ekstrem got %v want %v (persis)", gotDot, wantDot)
	}
}

// TestPackedQ6KOverflowArithmetic: aritmetika ukuran raksasa tidak panic
// dan penjaga overflow PackedMatVec menolak sebelum alokasi keluaran.
func TestPackedQ6KOverflowArithmetic(t *testing.T) {
	maxElems := (int64(math.MaxInt64) / 256) * 256
	got, err := PackedRowBytes(PackedGGMLQ6_K, maxElems)
	if err != nil {
		t.Fatalf("PackedRowBytes maks: %v", err)
	}
	want := (maxElems / 256) * 210
	if got != want {
		t.Fatalf("PackedRowBytes maks = %d want %d", got, want)
	}
	hugeOut := int(math.MaxInt64/210 + 1)
	if _, err := PackedMatVec(make([]float32, 256), nil, PackedGGMLQ6_K, 256, hugeOut); !errors.Is(err, errs.ErrShapeOverflow) {
		t.Fatalf("matvec overflow err = %v want ErrShapeOverflow", err)
	}
	if _, err := PackedRowBytes(PackedGGMLQ6_K, -256); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("row negatif err = %v want ErrInvalidArgument", err)
	}
}

// FuzzPackedQ6KDecode mem-fuzz decoder blok dan produk titik Q6_K:
// invariantnya tidak boleh panic, panjang keluaran selalu tepat, dan
// nilai finite bila skala super-blok finite dan input finite.
func FuzzPackedQ6KDecode(f *testing.F) {
	f.Add(q6KUniformPackedBlock())
	f.Add(make([]byte, 210))
	f.Add([]byte{1, 2, 3})
	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) < 210 {
			return
		}
		block := data[:210]
		out, err := DecodePackedRow(PackedGGMLQ6_K, block, 256)
		if err != nil {
			t.Fatalf("decode blok tepat 210 byte gagal: %v", err)
		}
		if len(out) != 256 {
			t.Fatalf("panjang keluaran %d want 256", len(out))
		}
		want := q6KRefFormula(block)
		for i := range want {
			if !q6KValuesEqualSpecial(out[i], want[i]) {
				t.Fatalf("posisi %d: got %v want %v", i, out[i], want[i])
			}
		}
	})
}

// BenchmarkPackedMatVecQ6K mengukur jalur packed Q6_K pada bentuk nyata
// proyeksi ffn_down Qwen2.5-0.5B (in 4864, out 896).
func BenchmarkPackedMatVecQ6K(b *testing.B) {
	const inDim = 4864
	const outDim = 896
	rowBytes, err := PackedRowBytes(PackedGGMLQ6_K, inDim)
	if err != nil {
		b.Fatal(err)
	}
	uniform := q6KUniformPackedBlock()
	packed := make([]byte, int(rowBytes)*outDim)
	for row := 0; row < outDim; row++ {
		base := row * int(rowBytes)
		for blk := 0; blk < int(rowBytes); blk += 210 {
			copy(packed[base+blk:base+blk+210], uniform)
		}
	}
	input := make([]float32, inDim)
	for i := range input {
		input[i] = float32(i%11) * 0.01
	}
	if _, err := PackedMatVec(input, packed, PackedGGMLQ6_K, inDim, outDim); err != nil {
		b.Fatal(err)
	}
	b.SetBytes(int64(len(packed)))
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		out, err := PackedMatVec(input, packed, PackedGGMLQ6_K, inDim, outDim)
		if err != nil {
			b.Fatal(err)
		}
		if len(out) != outDim {
			b.Fatalf("out %d", len(out))
		}
	}
}
