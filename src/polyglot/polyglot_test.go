package polyglot_test

import (
	"fmt"
	"os"
	"testing"

	"github.com/adhitiad/gotorch/src/machine"
	"github.com/adhitiad/gotorch/src/polyglot"
)

func TestMain(m *testing.M) {
	if err := machine.Check(); err != nil {
		fmt.Fprintln(os.Stderr, "machine check failed:", err)
		os.Exit(1)
	}
	os.Exit(m.Run())
}

func validEntry() polyglot.ResponsibilityEntry {
	return polyglot.ResponsibilityEntry{
		Area:          "compute_kernels",
		GoCore:        polyglot.LanguageRole{Responsibility: "Kernel Pure Go adalah referensi dan fallback.", Level: polyglot.IntegrationRequired},
		PythonTooling: polyglot.LanguageRole{Responsibility: "Tidak menyediakan kernel.", Level: polyglot.IntegrationUnsupported},
		RustAdapter:   polyglot.LanguageRole{Responsibility: "Adapter opsional dengan fallback Pure Go.", Level: polyglot.IntegrationExperimental},
	}
}

func validAdvertisement() polyglot.Advertisement {
	return polyglot.Advertisement{
		AdapterID:             "rust-kernels-1",
		Language:              polyglot.LanguageRust,
		ProtocolVersion:       polyglot.ProtocolVersion,
		ImplementationVersion: "1.2.0",
		Operations: []polyglot.OperationCapability{
			{Name: "matmul.f32", Level: polyglot.IntegrationOptional},
			{Name: "softmax.f32", Level: polyglot.IntegrationExperimental},
		},
	}
}

func validHost() polyglot.HostRequirements {
	return polyglot.HostRequirements{
		ProtocolVersions:   []int{polyglot.ProtocolVersion},
		RequiredOperations: []string{"matmul.f32"},
		AllowExperimental:  false,
		Fallback:           polyglot.FallbackPureGo,
	}
}
