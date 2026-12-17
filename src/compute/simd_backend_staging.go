//go:build goexperiment.simd && (amd64 || arm64)

package compute

import (
	"encoding/binary"
	"fmt"
	"github.com/adhitiad/gotorch/src/errs"
	"math"
)

func simdByteSize(count, width int64) (int, error) {
	if count < 0 || width <= 0 || count > int64(int(^uint(0)>>1))/width {
		return 0, errs.ErrShapeOverflow
	}
	return int(count * width), nil
}

func readSIMDBytes(arg Argument, count, width int64) ([]byte, error) {
	size, err := simdByteSize(count, width)
	if err != nil {
		return nil, err
	}
	if err := storageRange(arg, int64(size)); err != nil {
		return nil, err
	}
	if size == 0 {
		return []byte{}, nil
	}
	// Fast-path langsung: kembalikan slice pinjaman; semua pemakai SIMD
	// mendecode segera dalam panggilan Execute yang sama.
	if span, direct := directSpan(arg, int64(size)); direct {
		return span, nil
	}
	buf := make([]byte, size)
	n, err := arg.Storage.ReadAt(buf, arg.Offset)
	if err != nil {
		return nil, fmt.Errorf("SIMD input read: %w", err)
	}
	if n != size {
		return nil, errs.ErrInvalidState
	}
	return buf, nil
}

func storageRange(arg Argument, length int64) error {
	if arg.Offset < 0 || length < 0 || arg.Offset > arg.Storage.Size() || length > arg.Storage.Size()-arg.Offset {
		return errs.ErrOutOfBounds
	}
	return nil
}

func readSIMDFloat32(arg Argument, count int64) ([]float32, error) {
	// Jalur view bertipe (T44.2): bila storage dapat dipinjam langsung,
	// kernel membaca view tersebut selama Execute sinkron ini tanpa alokasi
	// dan tanpa loop decode per elemen. Pemanggil harus memastikan output
	// tidak menimpa input yang belum dibaca (jalur direct-output elementwise
	// hanya aktif saat output tidak overlap input; jalur dst memakai buffer
	// terpisah lalu menulis output setelah komputasi). Kegagalan view
	// (tak sejajar, bukan DirectAccess, host big-endian) jatuh ke decode.
	if view, ok := float32DirectView(arg, count); ok {
		return view, nil
	}
	raw, err := readSIMDBytes(arg, count, 4)
	if err != nil {
		return nil, err
	}
	values := make([]float32, int(count))
	for i := range values {
		values[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
	}
	return values, nil
}

func readSIMDFloat64(arg Argument, count int64) ([]float64, error) {
	// Pasangan float64 dari jalur view bertipe di readSIMDFloat32 (T44.2).
	if view, ok := float64DirectView(arg, count); ok {
		return view, nil
	}
	raw, err := readSIMDBytes(arg, count, 8)
	if err != nil {
		return nil, err
	}
	values := make([]float64, int(count))
	for i := range values {
		values[i] = math.Float64frombits(binary.LittleEndian.Uint64(raw[i*8:]))
	}
	return values, nil
}

func writeSIMDBytes(arg Argument, raw []byte) error {
	if err := storageRange(arg, int64(len(raw))); err != nil {
		return err
	}
	// Fast-path langsung: salin ke slice pinjaman output (perhitungan SIMD
	// sudah selesai pada buffer hasilnya sendiri sebelum titik ini).
	if span, direct := directSpan(arg, int64(len(raw))); direct {
		copy(span, raw)
		return nil
	}
	n, err := arg.Storage.WriteAt(raw, arg.Offset)
	if err != nil {
		return fmt.Errorf("SIMD output write: %w", err)
	}
	if n != len(raw) {
		return errs.ErrInvalidState
	}
	return nil
}

// executeStridedElementwiseFloat32 menjalankan elemenwise binary/unary pada
// input dengan layout strided. Elemen dibaca secara individu melalui
// readFloat (yang menghormati stride), komputasi dilakukan di buffer
// kontigu dengan kernel SIMD, lalu hasil ditulis kembali melalui writeFloat.
// Ini memungkinkan SIMD untuk memproses input strided tanpa mengubah
// semantik output.
