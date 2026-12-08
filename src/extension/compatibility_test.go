package extension

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

func TestCurrentCompatibilityMatrix(t *testing.T) {
	matrix := CurrentCompatibility()
	if matrix.Version != CompatibilityMatrixVersion || matrix.APIVersion != APIVersion {
		t.Fatalf("matrix versions = %+v", matrix)
	}
	if matrix.MaxExtensions != MaxExtensions || matrix.MaxOperators != MaxOperators {
		t.Fatalf("matrix limits = %+v", matrix)
	}
	if !matrix.OperatorRegistration || !matrix.KernelRegistration || !matrix.Lifecycle {
		t.Fatalf("matrix capabilities = %+v", matrix)
	}
	if matrix.ProcessIsolation {
		t.Fatal("in-process extension loading must not claim process isolation")
	}
	if matrix.TrustModel == "" {
		t.Fatal("trust model must be explicit")
	}
	for _, capability := range []Capability{CapabilityOperator, CapabilityTokenizer, CapabilityBackend, CapabilityDiagnostics} {
		if !compatibilityHasCapability(matrix.Capabilities, capability) {
			t.Fatalf("matrix does not declare %q", capability)
		}
	}
	for _, permission := range []Permission{PermissionFilesystem, PermissionNetwork, PermissionProcess, PermissionDevice} {
		found := false
		for _, declared := range matrix.Permissions {
			if declared == permission {
				found = true
				break
			}
		}
		if !found {
			t.Fatalf("matrix does not declare permission %q", permission)
		}
	}
}

func TestCompatibilityCheck(t *testing.T) {
	matrix := CurrentCompatibility()
	descriptor := validDescriptor("demo")
	if err := matrix.Check(descriptor); err != nil {
		t.Fatalf("Check: %v", err)
	}
	descriptor.APIVersion = APIVersion + 1
	if err := matrix.Check(descriptor); !errors.Is(err, ErrIncompatibleAPI) {
		t.Fatalf("API mismatch error = %v", err)
	}
	descriptor = validDescriptor("demo")
	descriptor.Capabilities = []Capability{"script"}
	if err := matrix.Check(descriptor); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("capability error = %v", err)
	}
}

func TestRunConformancePasses(t *testing.T) {
	extension := operatorExtensionFor(&testOperator{descriptor: validOperatorDescriptor()})
	report := RunConformance(extension)
	if !report.Passed || report.Extension != "demo" {
		t.Fatalf("report = %+v", report)
	}
	seen := make(map[string]bool, len(report.Checks))
	for _, check := range report.Checks {
		seen[check.Name] = check.Passed
	}
	for _, name := range []string{"descriptor", "compatibility", "operator-provider", "operator:demo.scale"} {
		if passed, ok := seen[name]; !ok || !passed {
			t.Fatalf("check %q = %v, checks = %+v", name, passed, report.Checks)
		}
	}
}

func TestRunConformanceFailures(t *testing.T) {
	nilReport := RunConformance(nil)
	if nilReport.Passed || len(nilReport.Checks) != 1 || nilReport.Checks[0].Passed {
		t.Fatalf("nil report = %+v", nilReport)
	}

	badDescriptor := RunConformance(confExt{d: Descriptor{Name: "Bad_Name"}})
	if badDescriptor.Passed {
		t.Fatalf("bad descriptor report = %+v", badDescriptor)
	}

	operator := &testOperator{
		descriptor: validOperatorDescriptor(),
		infer: func([]TensorType) ([]TensorType, error) {
			return []TensorType{{DType: dtype.Float32, Dims: []int64{6}}}, nil
		},
	}
	badOperator := RunConformance(operatorExtensionFor(operator))
	if badOperator.Passed {
		t.Fatalf("bad operator report = %+v", badOperator)
	}
	failed := false
	for _, check := range badOperator.Checks {
		if check.Name == "operator:demo.scale" && !check.Passed {
			failed = true
		}
	}
	if !failed {
		t.Fatalf("operator failure not reported: %+v", badOperator.Checks)
	}
}

type panicExtension struct{}

func (panicExtension) Descriptor() Descriptor { panic("descriptor panic") }

func TestRunConformanceRecoversPanic(t *testing.T) {
	report := RunConformance(panicExtension{})
	if report.Passed || len(report.Checks) == 0 || report.Checks[0].Passed {
		t.Fatalf("panic report = %+v", report)
	}
}
