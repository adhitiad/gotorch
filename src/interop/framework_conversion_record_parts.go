package interop

import (
	"fmt"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// Bagian tipe sumber dan identitas converter untuk record konversi
// framework (TASK_40 T40.3), dipisah mengikuti pola record PyTorch.

// FrameworkSourceFile adalah satu berkas sumber checkpoint beserta ukuran dan
// digestnya. Name adalah jalur relatif POSIX di dalam direktori sumber;
// validator menolak path absolut, drive, dan segmen "."/"..".
type FrameworkSourceFile struct {
	Name      string `json:"name"`
	SizeBytes int64  `json:"size_bytes"`
	SHA256    string `json:"sha256"`
}

// FrameworkConversionSource mendeskripsikan sumber multi-berkas: produser dan
// versinya, dialek terverifikasi, dan seluruh berkas checkpoint. Ukuran dan
// digest setiap berkas dihitung ulang oleh Go saat verifikasi.
type FrameworkConversionSource struct {
	Producer        string                `json:"producer"`
	ProducerVersion string                `json:"producer_version"`
	Dialect         string                `json:"dialect"`
	Files           []FrameworkSourceFile `json:"files"`
}

// Validate memeriksa deskripsi sumber.
func (s FrameworkConversionSource) Validate(limits ArtifactContractLimits) error {
	if err := validateArtifactContractString(s.Producer, limits.MaxStringBytes, "framework source producer", false); err != nil {
		return err
	}
	if err := validatePinnedVersion("framework producer version", s.ProducerVersion); err != nil {
		return err
	}
	if err := validateArtifactContractString(s.Dialect, limits.MaxStringBytes, "framework source dialect", false); err != nil {
		return err
	}
	if len(s.Files) == 0 || len(s.Files) > 4096 {
		return &ResourceLimitError{Limit: "framework_source_files", Actual: int64(len(s.Files)), Allowed: 4096}
	}
	for i, file := range s.Files {
		if err := validateFrameworkSourcePath(file.Name, limits.MaxStringBytes); err != nil {
			return err
		}
		if i > 0 && s.Files[i-1].Name >= file.Name {
			return fmt.Errorf("%w: framework source files must be sorted and unique", errs.ErrInvalidArgument)
		}
		if file.SizeBytes <= 0 {
			return fmt.Errorf("%w: framework source file %q size must be positive", errs.ErrInvalidArgument, file.Name)
		}
		if err := validateArtifactDigestField(file.SHA256, "framework source sha256"); err != nil {
			return err
		}
		if file.SHA256 == "" {
			return fmt.Errorf("%w: framework source file %q sha256 is required", errs.ErrInvalidArgument, file.Name)
		}
	}
	return nil
}

// totalBytes menjumlahkan ukuran berkas sumber dengan penjaga overflow.
func (s FrameworkConversionSource) totalBytes() (int64, error) {
	var total int64
	for _, file := range s.Files {
		if file.SizeBytes > maxSafetensorsInt64-total {
			return 0, fmt.Errorf("%w: framework source total size overflows", errs.ErrShapeOverflow)
		}
		total += file.SizeBytes
	}
	return total, nil
}

// validateFrameworkSourcePath menerima hanya jalur relatif POSIX yang aman
// untuk digabung dengan direktori sumber saat verifikasi.
func validateFrameworkSourcePath(name string, maxBytes int) error {
	if err := validateArtifactContractString(name, maxBytes, "framework source file name", false); err != nil {
		return err
	}
	if strings.ContainsAny(name, "\\\x00") || strings.HasPrefix(name, "/") {
		return fmt.Errorf("%w: framework source file %q must be a relative POSIX path", errs.ErrInvalidArgument, name)
	}
	if len(name) >= 2 && name[1] == ':' && (name[0] >= 'a' && name[0] <= 'z' || name[0] >= 'A' && name[0] <= 'Z') {
		return fmt.Errorf("%w: framework source file %q must be a relative POSIX path", errs.ErrInvalidArgument, name)
	}
	for _, segment := range strings.Split(name, "/") {
		if segment == "" || segment == "." || segment == ".." {
			return fmt.Errorf("%w: framework source file %q has an unsafe path segment", errs.ErrInvalidArgument, name)
		}
	}
	return nil
}

// FrameworkConverterIdentity mengidentifikasi converter eksternal yang
// dijalankan operator. Bentuknya mengikuti identitas converter PyTorch, tetapi
// dependensi wajib mem-pin paket framework pada framework_version bila
// runtime framework dijalankan.
type FrameworkConverterIdentity struct {
	Name                 string                        `json:"name"`
	Version              string                        `json:"version"`
	SHA256               string                        `json:"sha256"`
	License              string                        `json:"license"`
	Runtime              PyTorchConverterRuntime       `json:"runtime"`
	DependencyLockSHA256 string                        `json:"dependency_lock_sha256"`
	Dependencies         []PyTorchConversionDependency `json:"dependencies"`
}

// Validate memeriksa identitas converter framework dan konsistensi dependensi.
func (c FrameworkConverterIdentity) Validate(limits ArtifactContractLimits, params FrameworkConversionParameters) error {
	if err := validateArtifactToken(c.Name, limits.MaxStringBytes, "framework converter name"); err != nil {
		return err
	}
	if err := validatePinnedVersion("framework converter version", c.Version); err != nil {
		return err
	}
	if err := validateArtifactDigestField(c.SHA256, "framework converter sha256"); err != nil {
		return err
	}
	if c.SHA256 == "" {
		return fmt.Errorf("%w: framework converter sha256 is required", errs.ErrInvalidArgument)
	}
	if err := validateArtifactContractString(c.License, limits.MaxStringBytes, "framework converter license", false); err != nil {
		return err
	}
	if strings.TrimSpace(c.License) != c.License {
		return fmt.Errorf("%w: framework converter license has surrounding whitespace", errs.ErrInvalidArgument)
	}
	if err := c.Runtime.Validate(); err != nil {
		return err
	}
	if err := validateArtifactDigestField(c.DependencyLockSHA256, "framework converter dependency_lock_sha256"); err != nil {
		return err
	}
	if c.DependencyLockSHA256 == "" {
		return fmt.Errorf("%w: framework converter dependency lock digest is required", errs.ErrInvalidArgument)
	}
	if len(c.Dependencies) == 0 || len(c.Dependencies) > 64 {
		return &ResourceLimitError{Limit: "framework_converter_dependencies", Actual: int64(len(c.Dependencies)), Allowed: 64}
	}
	frameworkPinned := false
	safetensorsPinned := false
	for i, dependency := range c.Dependencies {
		if err := dependency.Validate(limits); err != nil {
			return err
		}
		if i > 0 && c.Dependencies[i-1].Name >= dependency.Name {
			return fmt.Errorf("%w: framework converter dependencies must be sorted by unique name", errs.ErrInvalidArgument)
		}
		switch dependency.Name {
		case params.Framework.packageName():
			frameworkPinned = dependency.Version == params.FrameworkVersion
		case "safetensors":
			safetensorsPinned = true
		}
	}
	if params.FrameworkRuntime && !frameworkPinned {
		return fmt.Errorf("%w: framework converter dependencies must pin %s at the declared framework version %q", errs.ErrInvalidArgument, params.Framework.packageName(), params.FrameworkVersion)
	}
	if !safetensorsPinned {
		return fmt.Errorf("%w: framework converter dependencies must pin safetensors", errs.ErrInvalidArgument)
	}
	return nil
}
