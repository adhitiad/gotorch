package extension

import (
	"errors"
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

// CompatibilityMatrixVersion adalah versi matriks kompatibilitas extension
// yang diterbitkan biner ini.
const CompatibilityMatrixVersion = 2

// Compatibility adalah matriks kemampuan runtime extension yang aktif. Nilai
// ProcessIsolation=false berarti biner ini tidak menjalankan kode third-party
// dalam sandbox proses terpisah.
type Compatibility struct {
	Version              int          `json:"version"`
	APIVersion           int          `json:"api_version"`
	Capabilities         []Capability `json:"capabilities"`
	Permissions          []Permission `json:"permissions"`
	MaxExtensions        int          `json:"max_extensions"`
	MaxOperators         int          `json:"max_operators"`
	OperatorRegistration bool         `json:"operator_registration"`
	KernelRegistration   bool         `json:"kernel_registration"`
	Lifecycle            bool         `json:"lifecycle"`
	ProcessIsolation     bool         `json:"process_isolation"`
	TrustModel           string       `json:"trust_model"`
}

// CurrentCompatibility mengembalikan matriks runtime yang berlaku.
func CurrentCompatibility() Compatibility {
	return Compatibility{
		Version:              CompatibilityMatrixVersion,
		APIVersion:           APIVersion,
		Capabilities:         []Capability{CapabilityOperator, CapabilityTokenizer, CapabilityBackend, CapabilityDiagnostics},
		Permissions:          []Permission{PermissionFilesystem, PermissionNetwork, PermissionProcess, PermissionDevice},
		MaxExtensions:        MaxExtensions,
		MaxOperators:         MaxOperators,
		OperatorRegistration: true,
		KernelRegistration:   true,
		Lifecycle:            true,
		ProcessIsolation:     false,
		TrustModel:           "compile-time in-process trusted build; metadata/conformance process boundary available; no OS sandbox for untrusted code",
	}
}

// Check memeriksa API version dan kapabilitas descriptor terhadap matriks.
func (c Compatibility) Check(descriptor Descriptor) error {
	var problems []error
	if descriptor.APIVersion != c.APIVersion {
		problems = append(problems, fmt.Errorf("%w: descriptor API version %d, runtime %d", ErrIncompatibleAPI, descriptor.APIVersion, c.APIVersion))
	}
	for _, capability := range descriptor.Capabilities {
		if !compatibilityHasCapability(c.Capabilities, capability) {
			problems = append(problems, fmtInvalidArgument("capability %q is not supported by this runtime", capability))
		}
	}
	return errors.Join(problems...)
}

func compatibilityHasCapability(capabilities []Capability, target Capability) bool {
	for _, capability := range capabilities {
		if capability == target {
			return true
		}
	}
	return false
}

// ConformanceCheck adalah hasil satu pemeriksaan konformance.
type ConformanceCheck struct {
	Name   string `json:"name"`
	Passed bool   `json:"passed"`
	Error  string `json:"error,omitempty"`
}

// ConformanceReport merangkum hasil RunConformance.
type ConformanceReport struct {
	Extension string             `json:"extension"`
	Passed    bool               `json:"passed"`
	Checks    []ConformanceCheck `json:"checks"`
}

// Validate memeriksa struktur laporan konformance.
func (r ConformanceReport) Validate() error {
	if len(r.Checks) == 0 {
		return fmt.Errorf("%w: conformance report must contain checks", errs.ErrInvalidArgument)
	}
	if len(r.Checks) > MaxOperators+8 {
		return fmt.Errorf("%w: conformance report has too many checks", errs.ErrInvalidArgument)
	}
	passed := true
	for i, check := range r.Checks {
		if check.Name == "" || len(check.Name) > MaxOperatorNameBytes+16 {
			return fmt.Errorf("%w: conformance check %d has invalid name", errs.ErrInvalidArgument, i)
		}
		if check.Passed && check.Error != "" {
			return fmt.Errorf("%w: conformance check %q is inconsistent", errs.ErrInvalidArgument, check.Name)
		}
		if !check.Passed && check.Error == "" {
			return fmt.Errorf("%w: conformance check %q missing error", errs.ErrInvalidArgument, check.Name)
		}
		if !check.Passed {
			passed = false
		}
	}
	if r.Passed != passed {
		return fmt.Errorf("%w: conformance report passed flag is inconsistent", errs.ErrInvalidArgument)
	}
	if r.Extension != "" {
		if err := validateName(r.Extension); err != nil {
			return err
		}
	}
	return nil
}

// RunConformance memeriksa descriptor, kompatibilitas runtime, dan operator
// kustom yang dideklarasikan OperatorProvider. Fungsi ini tidak memanggil hook
// lifecycle dan tidak melakukan I/O; panic extension ditangkap sebagai kegagalan.
func RunConformance(ext Extension) ConformanceReport {
	report := ConformanceReport{}
	if ext == nil {
		report.Checks = append(report.Checks, ConformanceCheck{Name: "extension", Error: "nil extension"})
		return report
	}
	var descriptor Descriptor
	report.Checks = append(report.Checks, runConformanceCheck("descriptor", func() error {
		value, err := safeDescriptor(ext)
		if err != nil {
			return err
		}
		descriptor = value
		return descriptor.Validate()
	}))
	report.Extension = descriptor.Name

	if descriptor.Name != "" {
		report.Checks = append(report.Checks, runConformanceCheck("compatibility", func() error {
			return CurrentCompatibility().Check(descriptor)
		}))
	}

	if provider, ok := ext.(OperatorProvider); ok {
		report.Checks = append(report.Checks, runConformanceCheck("operator-provider", func() error {
			operators, err := safeOperators(provider)
			if err != nil {
				return err
			}
			registry := NewOperatorRegistry()
			for _, operator := range operators {
				operatorDescriptor, descriptorErr := safeOperatorDescriptor(operator)
				name := "operator"
				if descriptorErr == nil && operatorDescriptor.Name != "" {
					name = "operator:" + operatorDescriptor.Name
				}
				report.Checks = append(report.Checks, runConformanceCheck(name, func() error {
					return registry.RegisterOperator(ext, operator)
				}))
			}
			return nil
		}))
	}

	report.Passed = len(report.Checks) > 0
	for _, check := range report.Checks {
		if !check.Passed {
			report.Passed = false
			break
		}
	}
	return report
}

func runConformanceCheck(name string, check func() error) (result ConformanceCheck) {
	result = ConformanceCheck{Name: name, Passed: true}
	defer func() {
		if recovered := recover(); recovered != nil {
			result.Passed = false
			result.Error = fmt.Sprintf("panic: %v", recovered)
		}
	}()
	if err := check(); err != nil {
		result.Passed = false
		result.Error = err.Error()
	}
	return result
}

func safeDescriptor(ext Extension) (descriptor Descriptor, err error) {
	defer func() {
		if recovered := recover(); recovered != nil {
			descriptor = Descriptor{}
			err = fmt.Errorf("%w: descriptor panicked: %v", errs.ErrInvalidArgument, recovered)
		}
	}()
	return ext.Descriptor().Clone(), nil
}

func safeOperators(provider OperatorProvider) (operators []Operator, err error) {
	defer func() {
		if recovered := recover(); recovered != nil {
			operators = nil
			err = fmt.Errorf("%w: operator provider panicked: %v", ErrOperatorConformance, recovered)
		}
	}()
	return provider.Operators(), nil
}
