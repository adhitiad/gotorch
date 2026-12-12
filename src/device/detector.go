// Package device menyediakan deteksi perangkat keras, spesifikasi
// minimum/wajib, dan rekomendasi perangkat untuk GoTorch.
package device

import (
	"bufio"
	"fmt"
	"os"
	"strings"

	cpu "golang.org/x/sys/cpu"
	goruntime "runtime"

	"github.com/adhitiad/gotorch/src/platform"
)

// Deteksi mendeteksi informasi perangkat saat ini.
func Deteksi() (InfoPerangkat, error) {
	info := InfoPerangkat{
		Jenis:    CPU,
		Platform: platform.Current(),
	}

	info.CPU = deteksiCPU()
	info.Memori = deteksiMemori()
	info.GPU = deteksiGPU()

	return info, nil
}

func deteksiCPU() InfoCPU {
	c := InfoCPU{
		Inti: goruntime.NumCPU(),
		Utas: goruntime.NumCPU(),
	}

	if goruntime.GOARCH == "amd64" {
		if cpu.X86.HasAVX2 {
			c.SIM.AVX2 = true
			c.Fitur = append(c.Fitur, "AVX2")
		}
		if cpu.X86.HasAES {
			c.SIM.AES = true
			c.Fitur = append(c.Fitur, "AES")
		}
	}
	if goruntime.GOARCH == "arm64" {
		if cpu.ARM64.HasASIMD {
			c.SIM.ASIMD = true
			c.Fitur = append(c.Fitur, "ASIMD")
		}
		if cpu.ARM64.HasAES {
			c.SIM.AES = true
			c.Fitur = append(c.Fitur, "AES")
		}
	}

	// Coba baca vendor/model dari /proc/cpuinfo (Linux) atau 환경 lainnya.
	if vendor, model := bacaCPUInfo(); vendor != "" {
		c.VendorID = vendor
		c.ModelNama = model
	}

	return c
}

// bacaCPUInfo mencoba membaca vendor dan model prosesor dari /proc/cpuinfo.
func bacaCPUInfo() (string, string) {
	file, err := os.Open("/proc/cpuinfo")
	if err != nil {
		return "", ""
	}
	defer file.Close()

	var vendor, model string
	scanner := bufio.NewScanner(file)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if strings.HasPrefix(line, "vendor_id") {
			if parts := strings.SplitN(line, ":", 2); len(parts) == 2 {
				vendor = strings.TrimSpace(parts[1])
			}
		}
		if strings.HasPrefix(line, "model name") {
			if parts := strings.SplitN(line, ":", 2); len(parts) == 2 {
				model = strings.TrimSpace(parts[1])
			}
		}
	}
	return vendor, model
}

func deteksiMemori() InfoMemori {
	m := InfoMemori{}

	// Baca meminfo Linux bila tersedia.
	if total, tersedia := bacaMemInfoLinux(); total > 0 {
		m.TotalBytes = total
		m.TersediaBytes = tersedia
		return m
	}

	// Platform lain (terutama Windows): pakai snapshot resource platform
	// yang sudah portabel. Tanpa ini RAM selalu 0 di Windows dan gerbang
	// wajib PraPelatihan selalu gagal walau mesin memadai.
	if snap, err := platform.DetectResources("."); err == nil && snap.RAMTotalBytes > 0 {
		m.TotalBytes = snap.RAMTotalBytes
		m.TersediaBytes = snap.RAMFreeBytes
		return m
	}

	// Fallback: tidak dapat menentukan secara portabel tanpa CGo.
	return m
}

// bacaMemInfoLinux membaca total dan available memory dari /proc/meminfo.
func bacaMemInfoLinux() (int64, int64) {
	file, err := os.Open("/proc/meminfo")
	if err != nil {
		return 0, 0
	}
	defer file.Close()

	var total, tersedia int64
	scanner := bufio.NewScanner(file)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if strings.HasPrefix(line, "MemTotal:") {
			total = parseKilobytes(line)
		}
		if strings.HasPrefix(line, "MemAvailable:") {
			tersedia = parseKilobytes(line)
		}
	}
	return total * 1024, tersedia * 1024
}

func parseKilobytes(line string) int64 {
	// Format: "MemTotal:       16384000 kB"
	parts := strings.Fields(line)
	if len(parts) < 2 {
		return 0
	}
	var nilai int64
	fmt.Sscanf(parts[1], "%d", &nilai)
	return nilai
}

func deteksiGPU() []InfoGPU {
	// GoTorch adalah CPU-first; GPU adalah opsional. Deteksi GPU berdasarkan
	// variabel lingkungan yang umum digunakan oleh backend akselerasi.
	var gpus []InfoGPU

	// Nilai env kosong berarti tidak ada perangkat yang diekspos
	// (semantik CUDA_VISIBLE_DEVICES=""), bukan deteksi positif.
	if v, ada := os.LookupEnv("CUDA_VISIBLE_DEVICES"); ada && v != "" {
		gpus = append(gpus, InfoGPU{
			Pabrikan: "NVIDIA",
			Model:    "terdeteksi_via_CUDA_VISIBLE_DEVICES",
			Memori:   0,
		})
	}
	if v, ada := os.LookupEnv("DIRECTML"); ada && v != "" {
		gpus = append(gpus, InfoGPU{
			Pabrikan: "Microsoft DirectML",
			Model:    "terdeteksi_via_DIRECTML",
			Memori:   0,
		})
	}
	if v, ada := os.LookupEnv("TPU_VISIBLE_DEVICES"); ada && v != "" {
		gpus = append(gpus, InfoGPU{
			Pabrikan: "Google",
			Model:    "terdeteksi_via_TPU_VISIBLE_DEVICES",
			Memori:   0,
		})
	}
	if v, ada := os.LookupEnv("NPU_VISIBLE_DEVICES"); ada && v != "" {
		gpus = append(gpus, InfoGPU{
			Pabrikan: "NPU",
			Model:    "terdeteksi_via_NPU_VISIBLE_DEVICES",
			Memori:   0,
		})
	}

	return gpus
}
