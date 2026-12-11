package compute

import (
	"encoding/binary"
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

// Decoder blok Q6_K untuk kernel packed (TASK_36 T36.2).
//
// Layout 210 byte / 256 nilai ini persis kontrak T36.1 di interop
// (ql[128], qh[64], scales int8[16], d float16 di ekor) dan rumus
// y = d * scales[s] * (code-32). Duplikasi pemeran ini mengikuti pola
// enam tipe lama: paket compute tidak mengimpor paket format berkas
// interop, dan equivalensi kedua decoder dijaga tes diferensial
// (compute vs interop.DequantizeGGMLTensor) di packed_q6k_test.go.
const (
	packedQ6KBlockElems = 256
	packedQ6KBlockBytes = 210
)

// decodePackedQ6KBlock mendekode satu blok Q6_K ke 256 nilai float32.
// Panjang blok dan keluaran harus persis; pola bit apa pun pada ql/qh/scales
// adalah kode yang sah.
func decodePackedQ6KBlock(block []byte, out []float32) error {
	if len(block) != packedQ6KBlockBytes || len(out) != packedQ6KBlockElems {
		return fmt.Errorf("%w: packed Q6_K block has %d bytes and %d outputs, want %d bytes and %d outputs",
			errs.ErrInvalidArgument, len(block), len(out), packedQ6KBlockBytes, packedQ6KBlockElems)
	}
	d := packedHalfToFloat32(binary.LittleEndian.Uint16(block[208:210]))
	ql := block[:128]
	qh := block[128:192]
	scales := block[192:208]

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
