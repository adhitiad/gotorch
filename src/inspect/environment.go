package inspect

import (
	goruntime "runtime"

	"github.com/adhitiad/gotorch"
	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/device"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/platform"
)

// CPUInfo adalah ringkasan fitur CPU yang aman untuk keluaran JSON.
type CPUInfo struct {
	Architecture string   `json:"architecture"`
	Initialized  bool     `json:"initialized"`
	AVX2         bool     `json:"avx2"`
	ASIMD        bool     `json:"asimd"`
	AES          bool     `json:"aes"`
	Vendor       string   `json:"vendor"`
	Model        string   `json:"model"`
	Features     []string `json:"features"`
}

// MemoryInfo adalah ringkasan memori yang terdeteksi. Nol berarti tidak
// tersedia pada platform tempat biner berjalan.
type MemoryInfo struct {
	TotalBytes     int64 `json:"total_bytes"`
	AvailableBytes int64 `json:"available_bytes"`
}

// BackendSnapshot adalah ringkasan backend CPU yang terdeteksi/terdaftar.
type BackendSnapshot struct {
	Name       string `json:"name"`
	Kind       string `json:"kind"`
	Precedence int    `json:"precedence"`
}

// EnvironmentInfo adalah snapshot lingkungan kerja GoTorch.
type EnvironmentInfo struct {
	GoVersion      string                `json:"go_version"`
	GoTorchVersion string                `json:"gotorch_version"`
	OS             string                `json:"os"`
	Arch           string                `json:"arch"`
	Support        string                `json:"support"`
	CPUCores       int                   `json:"cpu_cores"`
	GOMAXPROCS     int                   `json:"gomaxprocs"`
	CPU            CPUInfo               `json:"cpu"`
	Memory         MemoryInfo            `json:"memory"`
	Compatibility  interop.MatrixSummary `json:"compatibility"`
	Backends       []BackendSnapshot     `json:"backends"`
	Problems       []Problem             `json:"problems"`
}

// Environment mengambil snapshot tanpa memodifikasi GOMAXPROCS atau state global.
func Environment() EnvironmentInfo {
	target := platform.Current()
	features := compute.DetectCPUFeatures()
	info := EnvironmentInfo{
		GoVersion:      goruntime.Version(),
		GoTorchVersion: gotorch.Version,
		OS:             target.OS,
		Arch:           target.Arch,
		Support:        target.SupportLevel().String(),
		CPUCores:       goruntime.NumCPU(),
		GOMAXPROCS:     goruntime.GOMAXPROCS(0),
		CPU: CPUInfo{
			Architecture: features.Architecture,
			Initialized:  features.Initialized,
			AVX2:         features.AVX2,
			ASIMD:        features.ASIMD,
			AES:          features.AES,
			Features:     []string{},
		},
		Compatibility: interop.Summary(),
		Backends:      []BackendSnapshot{},
		Problems:      []Problem{},
	}
	if !target.Supported() {
		info.Problems = append(info.Problems, newProblem(ProblemUnsupportedPlatform,
			"platform "+target.OS+"/"+target.Arch+" is not a declared target"))
	}
	if !features.Initialized {
		info.Problems = append(info.Problems, newProblem(ProblemCPUFeaturesUnavailable,
			"CPU feature snapshot is unavailable"))
	}
	if err := interop.ValidateMatrix(); err != nil {
		info.Problems = append(info.Problems, newProblem(ProblemInvalidMatrix, err.Error()))
	}

	detected, err := device.Deteksi()
	if err != nil {
		info.Problems = append(info.Problems, newProblem(ProblemDeviceDetection, err.Error()))
	} else {
		info.CPU.Vendor = detected.CPU.VendorID
		info.CPU.Model = detected.CPU.ModelNama
		info.CPU.Features = append([]string(nil), detected.CPU.Fitur...)
		if info.CPU.Features == nil {
			info.CPU.Features = []string{}
		}
		info.Memory.TotalBytes = detected.Memori.TotalBytes
		info.Memory.AvailableBytes = detected.Memori.TersediaBytes
		if info.Memory.TotalBytes <= 0 {
			info.Problems = append(info.Problems, newProblem(ProblemMemoryUnavailable,
				"total memory is not reported on this platform"))
		}
	}
	reg, err := compute.NewDefaultCPURegistry()
	if err != nil {
		info.Problems = append(info.Problems, newProblem(ProblemDeviceDetection, err.Error()))
	} else {
		for _, k := range reg.Kernels() {
			info.Backends = append(info.Backends, BackendSnapshot{Name: k.Name, Kind: backendKindName(k.Backend), Precedence: k.Precedence})
		}
		_ = reg.Close()
	}
	sortProblems(info.Problems)
	return info
}

func backendKindName(kind compute.BackendKind) string {
	switch kind {
	case compute.BackendReference:
		return "reference"
	case compute.BackendSIMD:
		return "simd"
	case compute.BackendBLAS:
		return "blas"
	default:
		return "unknown"
	}
}
