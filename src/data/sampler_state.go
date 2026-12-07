package data

import (
	"encoding/binary"
	"fmt"
	"math/rand"

	"github.com/adhitiad/gotorch/src/errs"
)

// StatefulSampler adalah Sampler yang parameter konstruksinya dapat
// diserialisasi untuk checkpoint/resume. Karena Sampler pada dasarnya
// stateless (Index adalah fungsi murni posisi), state yang disimpan adalah
// identitas konstruksi: jenis sampler, panjang, dan seed. Memulihkan state
// pada sampler dengan panjang yang sama mereproduksi urutan Index persis;
// posisi batch yang sudah terpakai dalam epok adalah tanggung jawab
// pemanggil resume (misalnya dilewati memakai step checkpoint).
type StatefulSampler interface {
	Sampler
	MarshalState() ([]byte, error)
	UnmarshalState(data []byte) error
}

var samplerStateMagic = [8]byte{'G', 'D', 'S', 'A', 'M', 'P', 'S', 'T'}

const samplerStateVersion uint32 = 1

// samplerStateV2Version menambahkan field epok untuk RandomSampler; dekode
// tetap menerima state v1 (epok 0) agar checkpoint lama tetap terbaca.
const samplerStateV2Version uint32 = 2

const (
	samplerKindRandom     byte = 1
	samplerKindSequential byte = 2
)

// Ukuran pasti state sampler terenkode:
// v1 = magic(8) + version(4) + kind(1) + length(8) + seed(8) = 29
// v2 = v1 + epoch(8) = 37
const (
	samplerStateV1Len = 29
	samplerStateV2Len = 37
)

func encodeSamplerState(kind byte, length, seed int64) []byte {
	buffer := make([]byte, 0, samplerStateV1Len)
	buffer = append(buffer, samplerStateMagic[:]...)
	var encoded [4]byte
	binary.LittleEndian.PutUint32(encoded[:], samplerStateVersion)
	buffer = append(buffer, encoded[:]...)
	buffer = append(buffer, kind)
	var word [8]byte
	binary.LittleEndian.PutUint64(word[:], uint64(length))
	buffer = append(buffer, word[:]...)
	binary.LittleEndian.PutUint64(word[:], uint64(seed))
	buffer = append(buffer, word[:]...)
	return buffer
}

// encodeSamplerStateV2 menyandikan state versi 2 (dengan epok).
func encodeSamplerStateV2(kind byte, length, seed, epoch int64) []byte {
	buffer := make([]byte, 0, samplerStateV2Len)
	buffer = append(buffer, samplerStateMagic[:]...)
	var encoded [4]byte
	binary.LittleEndian.PutUint32(encoded[:], samplerStateV2Version)
	buffer = append(buffer, encoded[:]...)
	buffer = append(buffer, kind)
	var word [8]byte
	binary.LittleEndian.PutUint64(word[:], uint64(length))
	buffer = append(buffer, word[:]...)
	binary.LittleEndian.PutUint64(word[:], uint64(seed))
	buffer = append(buffer, word[:]...)
	binary.LittleEndian.PutUint64(word[:], uint64(epoch))
	buffer = append(buffer, word[:]...)
	return buffer
}

// decodeSamplerState membaca state v1 maupun v2. State v1 menghasilkan
// epok 0. Ukuran harus cocok persis dengan versi yang dinyatakan header.
func decodeSamplerState(data []byte) (kind byte, length, seed, epoch int64, err error) {
	if len(data) != samplerStateV1Len && len(data) != samplerStateV2Len {
		return 0, 0, 0, 0, fmt.Errorf("%w: sampler state size %d, want %d or %d", errs.ErrInvalidSerialization, len(data), samplerStateV1Len, samplerStateV2Len)
	}
	for index, item := range samplerStateMagic {
		if data[index] != item {
			return 0, 0, 0, 0, fmt.Errorf("%w: invalid sampler state magic", errs.ErrInvalidSerialization)
		}
	}
	version := binary.LittleEndian.Uint32(data[8:])
	switch version {
	case samplerStateVersion:
		if len(data) != samplerStateV1Len {
			return 0, 0, 0, 0, fmt.Errorf("%w: sampler state v1 size %d, want %d", errs.ErrInvalidSerialization, len(data), samplerStateV1Len)
		}
	case samplerStateV2Version:
		if len(data) != samplerStateV2Len {
			return 0, 0, 0, 0, fmt.Errorf("%w: sampler state v2 size %d, want %d", errs.ErrInvalidSerialization, len(data), samplerStateV2Len)
		}
	default:
		return 0, 0, 0, 0, fmt.Errorf("%w: sampler state version %d", errs.ErrUnsupportedSerializationVersion, version)
	}
	kind = data[12]
	length = int64(binary.LittleEndian.Uint64(data[13:]))
	seed = int64(binary.LittleEndian.Uint64(data[21:]))
	if version == samplerStateV2Version {
		epoch = int64(binary.LittleEndian.Uint64(data[29:]))
	}
	if length < 0 {
		return 0, 0, 0, 0, fmt.Errorf("%w: sampler state length %d invalid", errs.ErrInvalidSerialization, length)
	}
	return kind, length, seed, epoch, nil
}

var _ StatefulSampler = (*RandomSampler)(nil)

// MarshalState menyandikan seed, panjang, dan epok RandomSampler (v2).
func (s *RandomSampler) MarshalState() ([]byte, error) {
	if s == nil {
		return nil, fmt.Errorf("%w: nil random sampler", errs.ErrInvalidArgument)
	}
	return encodeSamplerStateV2(samplerKindRandom, s.length, s.seed, s.epoch), nil
}

// UnmarshalState memulihkan RandomSampler dari state terenkode. Panjang
// state harus sama dengan panjang sampler penerima; seed dan permutasi
// diganti hanya setelah seluruh validasi lolos. Pemulihan tidak aman
// dipanggil bersamaan dengan Index dan dimaksudkan sebagai operasi
// sebelum sampler dipakai.
func (s *RandomSampler) UnmarshalState(data []byte) error {
	if s == nil {
		return fmt.Errorf("%w: nil random sampler", errs.ErrInvalidArgument)
	}
	kind, length, seed, epoch, err := decodeSamplerState(data)
	if err != nil {
		return err
	}
	if kind != samplerKindRandom {
		return fmt.Errorf("%w: sampler state kind %d is not random", errs.ErrInvalidState, kind)
	}
	if length != s.length {
		return fmt.Errorf("%w: sampler state length %d does not match sampler length %d",
			errs.ErrInvalidState, length, s.length)
	}
	s.order = rand.New(rand.NewSource(seed + epoch)).Perm(int(s.length))
	s.seed = seed
	s.epoch = epoch
	return nil
}

var _ StatefulSampler = (*SequentialSampler)(nil)

// MarshalState menyandikan panjang SequentialSampler.
func (s *SequentialSampler) MarshalState() ([]byte, error) {
	if s == nil {
		return nil, fmt.Errorf("%w: nil sequential sampler", errs.ErrInvalidArgument)
	}
	return encodeSamplerState(samplerKindSequential, s.length, 0), nil
}

// UnmarshalState memvalidasi state SequentialSampler. Sampler ini tidak
// memiliki state yang dapat berubah; pemulihan hanya memeriksa jenis dan
// kecocokan panjang.
func (s *SequentialSampler) UnmarshalState(data []byte) error {
	if s == nil {
		return fmt.Errorf("%w: nil sequential sampler", errs.ErrInvalidArgument)
	}
	kind, length, seed, epoch, err := decodeSamplerState(data)
	if err != nil {
		return err
	}
	if kind != samplerKindSequential {
		return fmt.Errorf("%w: sampler state kind %d is not sequential", errs.ErrInvalidState, kind)
	}
	if epoch != 0 {
		return fmt.Errorf("%w: sequential sampler state epoch %d invalid", errs.ErrInvalidSerialization, epoch)
	}
	if seed != 0 {
		return fmt.Errorf("%w: sequential sampler state seed %d invalid", errs.ErrInvalidSerialization, seed)
	}
	if length != s.length {
		return fmt.Errorf("%w: sampler state length %d does not match sampler length %d",
			errs.ErrInvalidState, length, s.length)
	}
	return nil
}
