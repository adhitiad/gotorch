package opencl

import (
	"context"
	"testing"
)

func TestDiagnoseSeparatesProbedFromExecutable(t *testing.T) {
	d, err := Diagnose(context.Background())
	if err != nil {
		t.Fatalf("Diagnose: %v", err)
	}
	if d.Execution == ExecutionStatusExecutable {
		t.Fatalf("execution must not be reported as executable_hardware_backend: %+v", d)
	}
	if d.ProbedDevices > 0 && d.Execution != ExecutionStatusProbed {
		t.Fatalf("probed devices must report detected_probed: %+v", d)
	}
	if d.ProbedDevices == 0 && d.RuntimeDetected == false && d.Execution != ExecutionStatusUnavailable {
		t.Fatalf("no runtime/devices must report unavailable: %+v", d)
	}
}
