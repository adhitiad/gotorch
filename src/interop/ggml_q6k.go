package interop

import (
	"encoding/binary"
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

// Layout blok Q6_K (TASK_36 T36.1; dipilih pada T36.0, bukan Q4_K).
// Satu blok menampung 256 nilai dalam 210 byte tanpa padding antar-blok:
//
//	byte 0..127   ql[128]    nibble rendah (4 bit) dari setiap kode 6-bit
//	byte 128..191 qh[64]     2 bit tertinggi dari setiap kode 6-bit
//	byte 192..207 scales[16] skala int8 per sub-blok 16 nilai
//	byte 208..209 d          skala super-blok float16 little-endian
//
// Nilai keluaran: y = d * scales[s] * (code - 32), dengan code 0..63
// sehingga (code-32) berada di rentang -32..31. Spesifikasi ini mengikuti
// definisi struct block_q6_K dan dequantize_row_q6_K pada ggml upstream
// (ggml-common.h / ggml-quants.c); indeksasi di bawah meniru struktur loop
// upstream persis: dua paruh 128 nilai, di dalamnya empat kelompok 32 nilai
// yang berbagi byte qh per posisi l.
//
// Kontrak validasi yang sudah ditanggung pemanggil (DequantizeGGMLTensor):
// jumlah elemen kelipatan 256 dan panjang payload persis
// (elemen/256)*210 dengan pemeriksaan overflow di GGMLTensorBytes.
// Fungsi ini hanya menerima satu blok utuh dan menolak ukuran lain.
const (
	q6KBlockElems = 256
	q6KBlockBytes = 210
	q6KQLBytes    = 128
	q6KQHBytes    = 64
	q6KScaleCount = 16
)

// decodeQ6KBlock mendekode satu blok Q6_K (210 byte) menjadi 256 nilai
// float32 dalam urutan elemen logis. Setiap pola bit ql/qh/scales adalah
// kode yang sah (tidak ada bit "terlarang"); satu-satunya penolakan adalah
// panjang blok atau segmen keluaran yang salah.
func decodeQ6KBlock(block []byte, out []float32) error {
	if len(block) != q6KBlockBytes || len(out) != q6KBlockElems {
		return fmt.Errorf("%w: Q6_K block has %d bytes and %d outputs, want %d bytes and %d outputs",
			errs.ErrInvalidArgument, len(block), len(out), q6KBlockBytes, q6KBlockElems)
	}
	d := ggmlHalfToFloat32(binary.LittleEndian.Uint16(block[208:210]))
	ql := block[:q6KQLBytes]
	qh := block[q6KQLBytes : q6KQLBytes+q6KQHBytes]
	scales := block[q6KQLBytes+q6KQHBytes : q6KQLBytes+q6KQHBytes+q6KScaleCount]

	// Dua paruh meningkatkan penunjuk ql sebanyak 64, qh sebanyak 32, dan
	// scales sebanyak 8 per paruh (persis loop upstream).
	for half := 0; half < 2; half++ {
		qlHalf := ql[half*64:]
		qhHalf := qh[half*32:]
		scHalf := scales[half*8:]
		outHalf := out[half*128:]
		for l := 0; l < 32; l++ {
			is := l / 16
			q1 := int32(qlHalf[l]&0x0f) | int32((qhHalf[l]>>0)&3)<<4
			q2 := int32(qlHalf[l+32]&0x0f) | int32((qhHalf[l]>>2)&3)<<4
			q3 := int32(qlHalf[l]>>4) | int32((qhHalf[l]>>4)&3)<<4
			q4 := int32(qlHalf[l+32]>>4) | int32((qhHalf[l]>>6)&3)<<4
			outHalf[l] = d * float32(int8(scHalf[is])) * float32(q1-32)
			outHalf[l+32] = d * float32(int8(scHalf[is+2])) * float32(q2-32)
			outHalf[l+64] = d * float32(int8(scHalf[is+4])) * float32(q3-32)
			outHalf[l+96] = d * float32(int8(scHalf[is+6])) * float32(q4-32)
		}
	}
	return nil
}
