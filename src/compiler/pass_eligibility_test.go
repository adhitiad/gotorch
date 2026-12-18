package compiler

import (
	"context"
	"fmt"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

// TestPassEligibilityMetadataDeclared memastikan setiap pass terdaftar
// mendeklarasikan kontrak kelayakannya (preconditions + invariants) dan
// metadatanya valid: tidak ada pass yang berjalan tanpa aturan eksplisit.
func TestPassEligibilityMetadataDeclared(t *testing.T) {
	metas := RegisteredPasses()
	if len(metas) == 0 {
		t.Fatal("no registered passes; test would be vacuous")
	}
	for _, meta := range metas {
		if err := meta.Validate(); err != nil {
			t.Fatalf("pass %s metadata invalid: %v", meta.Name, err)
		}
		if len(meta.Preconditions) == 0 {
			t.Fatalf("pass %s declares no preconditions", meta.Name)
		}
		if len(meta.Invariants) == 0 {
			t.Fatalf("pass %s declares no invariants", meta.Name)
		}
		if !meta.Group.Valid() {
			t.Fatalf("pass %s group %q invalid", meta.Name, meta.Group)
		}
	}
}

// TestFallbackCompileErrorBoundary mempin tabel fallback-ke-eager vs
// gagal-jelas: hanya dua sentinel yang memicu fallback; error lain diteruskan.
func TestFallbackCompileErrorBoundary(t *testing.T) {
	for _, err := range []error{errs.ErrUnsupportedOperation, errs.ErrUnsupportedBackend} {
		if !isFallbackCompileError(fmt.Errorf("node 3: %w", err)) {
			t.Fatalf("%v should fall back to eager (wrapped)", err)
		}
	}
	for _, err := range []error{
		errs.ErrInvalidArgument, errs.ErrInvalidShape, errs.ErrShapeOverflow,
		errs.ErrInvalidState, errs.ErrUnsupportedDType, context.Canceled, context.DeadlineExceeded,
	} {
		if isFallbackCompileError(err) {
			t.Fatalf("%v must fail clearly, not fall back to eager", err)
		}
	}
	if isFallbackCompileError(nil) {
		t.Fatal("nil must not be a fallback error")
	}
}

// TestPresetPassSetsArePinned mempin kumpulan pass per preset debug sehingga
// perubahan eligibility-by-preset terlihat (bukan diam-diam).
func TestPresetPassSetsArePinned(t *testing.T) {
	want := map[string]int{
		PassPresetDefault:      6,
		PassPresetAnalysisOnly: 1,
		PassPresetNoFusion:     5,
		PassPresetReference:    0,
	}
	for preset, count := range want {
		g := buildAttributionGraph(t)
		diags, err := RunPipeline(g, &PassConfig{Preset: preset})
		if err != nil {
			t.Fatalf("preset %s: %v", preset, err)
		}
		if len(diags) != count {
			names := make([]string, len(diags))
			for i, d := range diags {
				names[i] = d.Pass
			}
			t.Fatalf("preset %s ran %d passes %v, want %d", preset, len(diags), names, count)
		}
	}
}
