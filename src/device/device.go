// Package device menyediakan deteksi perangkat keras, spesifikasi
// minimum/wajib, dan rekomendasi perangkat untuk GoTorch.
package device

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/platform"
)

// JenisPerangkat mengidentifikasi kelas perangkat komputasi.
type JenisPerangkat uint8

const (
	// TidakDiketahui berarti perangkat belum teridentifikasi.
	TidakDiketahui JenisPerangkat = iota
	// CPU berarti perangkat menggunakan prosesor umum.
	CPU
	// GPU berarti perangkat menggunakan unit pemroses grafis.
	GPU
	// APU berarti perangkat menggunakan prosesor terpadu (CPU+GPU).
	APU
	// TPU berarti perangkat menggunakan Tensor Processing Unit.
	TPU
	// NPU berarti perangkat menggunakan Neural Processing Unit.
	NPU
)

// String mengembalikan nama kanonik jenis perangkat.
func (j JenisPerangkat) String() string {
	switch j {
	case CPU:
		return "cpu"
	case GPU:
		return "gpu"
	case APU:
		return "apu"
	case TPU:
		return "tpu"
	case NPU:
		return "npu"
	default:
		return "tidak_diketahui"
	}
}

// SIMFitur mendeteksi dukungan instruksi SIMD pada prosesor.
type SIMFitur struct {
	AVX2  bool
	ASIMD bool
	AES   bool
}

// InfoCPU menyimpan informasi prosesor yang terdeteksi.
type InfoCPU struct {
	VendorID  string
	ModelNama string
	Inti      int
	Utas      int
	Fitur     []string
	SIM       SIMFitur
}

// InfoMemori menyimpan informasi memori sistem.
type InfoMemori struct {
	TotalBytes    int64
	TersediaBytes int64
}

// InfoGPU menyimpan informasi satu perangkat GPU.
type InfoGPU struct {
	Pabrikan string
	Model    string
	Memori   int64
}

// InfoPerangkat menyimpan informasi lengkap perangkat yang terdeteksi.
type InfoPerangkat struct {
	Jenis    JenisPerangkat
	CPU      InfoCPU
	Memori   InfoMemori
	GPU      []InfoGPU
	Platform platform.Target
}

// String mengembalikan ringkasan perangkat untuk logging dan diagnostik.
func (i InfoPerangkat) String() string {
	return fmt.Sprintf("jenis=%s cpu=%s ram=%dMB platform=%s/%s",
		i.Jenis, i.CPU.ModelNama, i.Memori.TotalBytes/(1024*1024),
		i.Platform.OS, i.Platform.Arch)
}
