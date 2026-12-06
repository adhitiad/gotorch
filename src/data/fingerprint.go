package data

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/errs"
)

// FingerprintSample menghitung SHA-256 atas encoding kanonis isi sampel:
// nama field terurut dengan prefix panjang yang eksplisit per nilai
// (tertagih per tipe). Output hanya digest hex — nilai sampel itu sendiri
// tidak pernah terekspos oleh fungsi ini, sehingga aman dipakai sebagai
// kunci cache atau identitas konten untuk data sensitif.
//
// Tipe nilai yang didukung: nil, string, []byte, bool, int, int64, float32,
// float64, []string, []int64, []float64. Tipe lain mengembalikan error
// (hanya nama tipe yang disebutkan, bukan nilainya).
func FingerprintSample(sample Sample) (string, error) {
	hash := sha256.New()
	var lenBuf [binary.MaxVarintLen64]byte
	writeLen := func(n uint64) {
		m := binary.PutUvarint(lenBuf[:], n)
		_, _ = hash.Write(lenBuf[:m])
	}
	for _, name := range sample.Names() {
		value, _ := sample.Value(name)
		writeLen(uint64(len(name)))
		_, _ = hash.Write([]byte(name))
		if err := writeFingerprintValue(hash, value); err != nil {
			return "", fmt.Errorf("%w: field %q: %w", errs.ErrInvalidArgument, name, err)
		}
	}
	return hex.EncodeToString(hash.Sum(nil)), nil
}

type fingerprintHasher interface {
	Write([]byte) (int, error)
}

func writeFingerprintValue(hash fingerprintHasher, value any) error {
	var scratch [binary.MaxVarintLen64]byte
	writeUvarint := func(n uint64) {
		m := binary.PutUvarint(scratch[:], n)
		_, _ = hash.Write(scratch[:m])
	}
	writeBytes := func(payload []byte) {
		writeUvarint(uint64(len(payload)))
		_, _ = hash.Write(payload)
	}
	writeUint64 := func(tag byte, bits uint64) {
		_, _ = hash.Write([]byte{tag})
		var word [8]byte
		binary.LittleEndian.PutUint64(word[:], bits)
		_, _ = hash.Write(word[:])
	}
	switch typed := value.(type) {
	case nil:
		_, _ = hash.Write([]byte{0})
	case string:
		_, _ = hash.Write([]byte{'s'})
		writeBytes([]byte(typed))
	case []byte:
		_, _ = hash.Write([]byte{'y'})
		writeBytes(typed)
	case bool:
		tag := byte('b')
		if typed {
			tag = 'B'
		}
		_, _ = hash.Write([]byte{tag})
	case int:
		writeUint64('i', uint64(int64(typed)))
	case int64:
		writeUint64('i', uint64(typed))
	case float32:
		writeUint64('F', uint64(math.Float32bits(typed)))
	case float64:
		writeUint64('f', math.Float64bits(typed))
	case []string:
		_, _ = hash.Write([]byte{'S'})
		writeUvarint(uint64(len(typed)))
		for _, item := range typed {
			writeBytes([]byte(item))
		}
	case []int64:
		_, _ = hash.Write([]byte{'I'})
		writeUvarint(uint64(len(typed)))
		for _, item := range typed {
			writeUint64('v', uint64(item))
		}
	case []float64:
		_, _ = hash.Write([]byte{'D'})
		writeUvarint(uint64(len(typed)))
		for _, item := range typed {
			writeUint64('d', math.Float64bits(item))
		}
	default:
		return fmt.Errorf("unsupported sample value type %T", value)
	}
	return nil
}
