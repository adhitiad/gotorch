package interop

import (
	"encoding/json"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestTask41CompatibilityMatrixValidates(t *testing.T) {
	matrix := Task41CompatibilityMatrix()
	if err := matrix.Validate(); err != nil {
		t.Fatalf("Task41CompatibilityMatrix.Validate: %v", err)
	}
	if len(matrix.Records) != 7 {
		t.Fatalf("records = %d, want 7", len(matrix.Records))
	}
	wantLevels := map[string]InteropSupportLevel{
		"awq-gemm-qwen":   InteropL4InferenceExecuted,
		"exl2-0.2.4-cgus": InteropL4InferenceExecuted,
		"fp8-e4m3fn-ocp":  InteropL2TensorDataLoaded,
		"fp8-e5m2-ocp":    InteropL2TensorDataLoaded,
		"gptq-int4-qwen":  InteropL4InferenceExecuted,
		"mxfp4-ocp":       InteropL2TensorDataLoaded,
		"nvfp4-nvidia":    InteropL2TensorDataLoaded,
	}
	for _, record := range matrix.Records {
		want, ok := wantLevels[record.ProducerVersion]
		if !ok {
			t.Fatalf("unexpected record producer %q", record.ProducerVersion)
		}
		if record.SupportLevel != want {
			t.Fatalf("record %s level = %s, want %s", record.ProducerVersion, record.SupportLevel, want)
		}
		if record.Format != ArtifactFormatSafetensors {
			t.Fatalf("record %s format = %s, want safetensors (TASK_38 adapter identity)", record.ProducerVersion, record.Format)
		}
		if len(record.Evidence) == 0 {
			t.Fatalf("record %s has no evidence", record.ProducerVersion)
		}
	}
	// Round-trip JSON deterministik.
	encoded, err := json.Marshal(matrix)
	if err != nil {
		t.Fatalf("Marshal matrix: %v", err)
	}
	var decoded CompatibilityMatrix
	if err := json.Unmarshal(encoded, &decoded); err != nil {
		t.Fatalf("Unmarshal matrix: %v", err)
	}
	if err := decoded.Validate(); err != nil {
		t.Fatalf("decoded matrix Validate: %v", err)
	}
	reencoded, err := json.Marshal(decoded)
	if err != nil {
		t.Fatalf("re-Marshal: %v", err)
	}
	if string(encoded) != string(reencoded) {
		t.Fatalf("matrix JSON round-trip not deterministic")
	}
	// Clone bebas alias.
	clone := matrix.Clone()
	clone.Records[0].Evidence[0] = "mutated"
	if matrix.Records[0].Evidence[0] == "mutated" {
		t.Fatalf("matrix Clone aliases evidence slice")
	}
}

func TestCompatibilityMatrixRejections(t *testing.T) {
	valid := Task41CompatibilityMatrix().Records[0]

	t.Run("wrong schema version", func(t *testing.T) {
		m := Task41CompatibilityMatrix()
		m.SchemaVersion = 99
		if err := m.Validate(); !errors.Is(err, errs.ErrUnsupportedSerializationVersion) {
			t.Fatalf("error = %v, want ErrUnsupportedSerializationVersion", err)
		}
	})
	t.Run("elevated level without evidence", func(t *testing.T) {
		r := valid
		r.Evidence = nil
		if err := r.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("error = %v, want ErrInvalidArgument", err)
		}
	})
	t.Run("projection cannot carry elevated level", func(t *testing.T) {
		r := valid
		r.EvidenceKind = CompatibilityEvidenceProjection
		if err := r.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("error = %v, want ErrInvalidArgument", err)
		}
	})
	t.Run("untested requires unsupported reason", func(t *testing.T) {
		r := valid
		r.EvidenceKind = CompatibilityEvidenceUntested
		r.SupportLevel = InteropL0Detected
		r.UnsupportedReason = ""
		if err := r.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("error = %v, want ErrInvalidArgument", err)
		}
		r.UnsupportedReason = "no fixture exists yet"
		if err := r.Validate(); err != nil {
			t.Fatalf("untested L0 with reason must validate: %v", err)
		}
	})
	t.Run("url evidence rejected", func(t *testing.T) {
		r := valid
		r.Evidence = []string{"https://example.com/evidence"}
		if err := r.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("error = %v, want ErrInvalidArgument", err)
		}
	})
	t.Run("unsorted evidence rejected", func(t *testing.T) {
		r := valid
		r.Evidence = []string{"src/zeta_test.go:TestZ", "docs/audit.md"}
		if err := r.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("error = %v, want ErrInvalidArgument", err)
		}
	})
	t.Run("bad review date rejected", func(t *testing.T) {
		r := valid
		r.ReviewDate = "12/12/2026"
		if err := r.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("error = %v, want ErrInvalidArgument", err)
		}
	})
	t.Run("bad platform rejected", func(t *testing.T) {
		r := valid
		r.Platform = "windows"
		if err := r.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("error = %v, want ErrInvalidArgument", err)
		}
	})
	t.Run("unsorted records rejected", func(t *testing.T) {
		m := Task41CompatibilityMatrix()
		m.Records[0], m.Records[1] = m.Records[1], m.Records[0]
		if err := m.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("error = %v, want ErrInvalidArgument", err)
		}
	})
	t.Run("unknown format rejected", func(t *testing.T) {
		r := valid
		r.Format = ArtifactFormatID("bogus-format")
		if err := r.Validate(); err == nil {
			t.Fatalf("unknown format must be rejected")
		}
	})
}
