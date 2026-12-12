package interop

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

type staticLimitsArtifactAdapter struct {
	*fakeArtifactAdapter
	limits ArtifactContractLimits
}

func (a *staticLimitsArtifactAdapter) Limits() ArtifactContractLimits { return a.limits }

type blockingArtifactAdapter struct {
	*fakeArtifactAdapter
	limits                 ArtifactContractLimits
	returnHandleOnDeadline bool
	lastHandle             *fakeArtifactHandle
}

func (a *blockingArtifactAdapter) Limits() ArtifactContractLimits { return a.limits }

func (a *blockingArtifactAdapter) Inspect(ctx context.Context, _ ArtifactLocator) (ArtifactInspection, error) {
	<-ctx.Done()
	return ArtifactInspection{}, ctx.Err()
}

func (a *blockingArtifactAdapter) Open(ctx context.Context, _ ArtifactLocator) (ArtifactHandle, error) {
	<-ctx.Done()
	if !a.returnHandleOnDeadline {
		return nil, ctx.Err()
	}
	a.lastHandle = &fakeArtifactHandle{insp: a.inspection()}
	return a.lastHandle, nil
}

func artifactSecurityGGUFAdapter() *fakeArtifactAdapter {
	return &fakeArtifactAdapter{
		format:  ArtifactFormatGGUF,
		kind:    ArtifactKindStorage,
		min:     2,
		max:     2,
		caps:    fakeTestCaps(),
		version: 2,
	}
}

func TestArtifactContractLimitsRejectInvalidExtendedBudgets(t *testing.T) {
	tests := []struct {
		name   string
		mutate func(*ArtifactContractLimits)
	}{
		{"zero dimension budget", func(l *ArtifactContractLimits) { l.MaxDimension = 0 }},
		{"zero element budget", func(l *ArtifactContractLimits) { l.MaxElements = 0 }},
		{"zero metadata budget", func(l *ArtifactContractLimits) { l.MaxMetadataBytes = 0 }},
		{"zero parser depth", func(l *ArtifactContractLimits) { l.MaxParserDepth = 0 }},
		{"parser depth above ceiling", func(l *ArtifactContractLimits) { l.MaxParserDepth = 257 }},
		{"negative decompression budget", func(l *ArtifactContractLimits) { l.MaxDecompressedBytes = -1 }},
		{"zero read budget", func(l *ArtifactContractLimits) { l.MaxReadTime = 0 }},
		{"negative read budget", func(l *ArtifactContractLimits) { l.MaxReadTime = -time.Second }},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			limits := DefaultArtifactContractLimits()
			tc.mutate(&limits)
			if err := limits.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
				t.Fatalf("Validate error = %v, want ErrInvalidArgument", err)
			}
		})
	}
}

func TestArtifactAdapterLimitDeclarationValidation(t *testing.T) {
	base := func() *fakeArtifactAdapter { return artifactSecurityGGUFAdapter() }
	tests := []struct {
		name   string
		caps   ArtifactCapabilities
		limits ArtifactContractLimits
		want   error
	}{
		{
			name:   "valid default budget",
			caps:   fakeTestCaps(),
			limits: DefaultArtifactContractLimits(),
		},
		{
			name:   "invalid zero budget",
			caps:   fakeTestCaps(),
			limits: ArtifactContractLimits{},
			want:   errs.ErrInvalidArgument,
		},
		{
			name: "decompression without budget",
			caps: ArtifactCapabilities{
				ArtifactReadable: true,
				Decompresses:     true,
				LoadingMode:      ArtifactLoadingEager,
			},
			limits: DefaultArtifactContractLimits(),
			want:   errs.ErrInvalidArgument,
		},
		{
			name: "budget without decompression",
			caps: fakeTestCaps(),
			limits: func() ArtifactContractLimits {
				limits := DefaultArtifactContractLimits()
				limits.MaxDecompressedBytes = 1 << 20
				return limits
			}(),
			want: errs.ErrInvalidArgument,
		},
		{
			name: "decompression with budget",
			caps: ArtifactCapabilities{
				ArtifactReadable: true,
				Decompresses:     true,
				LoadingMode:      ArtifactLoadingEager,
			},
			limits: func() ArtifactContractLimits {
				limits := DefaultArtifactContractLimits()
				limits.MaxDecompressedBytes = 1 << 20
				return limits
			}(),
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			adapter := &staticLimitsArtifactAdapter{fakeArtifactAdapter: base(), limits: tc.limits}
			adapter.caps = tc.caps
			registry := NewArtifactAdapterRegistry()
			err := registry.Register(adapter)
			if tc.want == nil {
				if err != nil {
					t.Fatalf("Register error = %v, want nil", err)
				}
				return
			}
			if !errors.Is(err, tc.want) {
				t.Fatalf("Register error = %v, want errors.Is %v", err, tc.want)
			}
		})
	}
}

func TestArtifactAdapterReadTimeBudgetIsCooperative(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "weights.gguf")
	if err := os.WriteFile(path, artifactTestGGUFHeader(2), 0o600); err != nil {
		t.Fatal(err)
	}
	budget := DefaultArtifactContractLimits()
	budget.MaxReadTime = time.Nanosecond
	adapter := &blockingArtifactAdapter{
		fakeArtifactAdapter: artifactSecurityGGUFAdapter(),
		limits:              budget,
	}
	registry := NewArtifactAdapterRegistry()
	if err := registry.Register(adapter); err != nil {
		t.Fatal(err)
	}
	limits := DefaultArtifactContractLimits()

	if _, err := InspectArtifact(context.Background(), registry, ArtifactLocator{Path: path}, limits); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("InspectArtifact error = %v, want context.DeadlineExceeded", err)
	}
	if _, err := OpenArtifact(context.Background(), registry, ArtifactLocator{Path: path}, limits); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("OpenArtifact error = %v, want context.DeadlineExceeded", err)
	}

	adapter.returnHandleOnDeadline = true
	handle, err := OpenArtifact(context.Background(), registry, ArtifactLocator{Path: path}, limits)
	if handle != nil {
		t.Fatal("expired read budget must not publish a handle")
	}
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("late handle error = %v, want context.DeadlineExceeded", err)
	}
	if adapter.lastHandle == nil || !adapter.lastHandle.closed {
		t.Fatal("late handle must be closed when the read budget expires")
	}
}

func TestSafetensorsAdversarialBudgetsRejectBeforePayload(t *testing.T) {
	// Header menyatakan tensor besar tetapi payload sengaja kosong. Budget
	// dimensi harus menolak sebelum elemen dihitung atau payload dialokasikan.
	oversized := buildSafetensorsBytes(`{"w":{"dtype":"F32","shape":[1024],"data_offsets":[0,4096]}}`, nil)
	limits := DefaultSafetensorsLimits()
	limits.MaxDimension = 1023
	_, err := ParseSafetensors(oversized, limits)
	var limitErr *ResourceLimitError
	if !errors.As(err, &limitErr) || limitErr.Limit != "safetensors_dimension" {
		t.Fatalf("dimension budget error = %v, want ResourceLimitError safetensors_dimension", err)
	}

	value := mustTensor(t, make([]float32, 1024), 1024)
	defer value.Close()
	if _, err := MarshalSafetensors([]SafetensorsWriteEntry{{Name: "w", Tensor: value}}, nil, limits); !IsResourceLimit(err) {
		t.Fatalf("dimension write budget error = %v, want ResourceLimitError", err)
	}

	metadata := buildSafetensorsBytes(`{"__metadata__":{"k":"`+strings.Repeat("v", 64)+`"}}`, nil)
	limits = DefaultSafetensorsLimits()
	limits.MaxMetadataBytes = 16
	_, err = ParseSafetensors(metadata, limits)
	if !errors.As(err, &limitErr) || limitErr.Limit != "safetensors_metadata_bytes" {
		t.Fatalf("metadata budget error = %v, want ResourceLimitError safetensors_metadata_bytes", err)
	}
	if _, err := MarshalSafetensors(nil, map[string]string{"k": strings.Repeat("v", 64)}, limits); !IsResourceLimit(err) {
		t.Fatalf("metadata write budget error = %v, want ResourceLimitError", err)
	}
}

func TestArtifactManifestParserDepthBudget(t *testing.T) {
	deep := []byte(strings.Repeat("[", 64) + strings.Repeat("]", 64))
	limits := DefaultArtifactContractLimits()
	limits.MaxParserDepth = 8
	if _, err := ParseArtifactManifest(deep, limits); !IsResourceLimit(err) {
		t.Fatalf("manifest depth error = %v, want ResourceLimitError", err)
	}
	if _, err := ParseCanonicalTensorManifest(deep, limits); !IsResourceLimit(err) {
		t.Fatalf("tensor manifest depth error = %v, want ResourceLimitError", err)
	}
	if _, err := ParseArtifactManifest(deep, DefaultArtifactContractLimits()); !IsResourceLimit(err) {
		t.Fatalf("default manifest depth error = %v, want ResourceLimitError", err)
	}
}

func TestCanonicalTensorManifestRejectsDimensionAndElementBudgets(t *testing.T) {
	limits := DefaultArtifactContractLimits()
	limits.MaxDimension = 1
	if err := artifactTestTensorManifest().Validate(limits); !IsResourceLimit(err) {
		t.Fatalf("dimension budget error = %v, want ResourceLimitError", err)
	}
	limits = DefaultArtifactContractLimits()
	limits.MaxElements = 3
	if err := artifactTestTensorManifest().Validate(limits); !IsResourceLimit(err) {
		t.Fatalf("element budget error = %v, want ResourceLimitError", err)
	}
}

func TestArtifactDiagnosticRedaction(t *testing.T) {
	limits := DefaultArtifactContractLimits()
	for _, message := range []string{
		"open /etc/passwd for reading",
		`open C:\models\secret.safetensors`,
		"fetch https://user:password@example.invalid/model",
	} {
		diag := ArtifactDiagnostic{Code: ArtifactDiagnosticMalformed, Message: message}
		if err := diag.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("diagnostic %q Validate error = %v, want ErrInvalidArgument", message, err)
		}
	}

	injected := newArtifactDiagnosticError(
		ArtifactDiagnosticMalformed,
		ArtifactFormatGGUF,
		0,
		"failed to read %s",
		"https://user:password@example.invalid/model",
	)
	if err := injected.Diagnostic.Validate(); err != nil {
		t.Fatalf("redacted diagnostic must validate: %v", err)
	}
	if strings.ContainsAny(injected.Error(), `/\`) || strings.Contains(injected.Error(), "://") {
		t.Fatalf("redacted diagnostic leaked a path or URL: %q", injected.Error())
	}

	dir := t.TempDir()
	path := filepath.Join(dir, "truncated.safetensors")
	writeArtifactAdapterSafetensors(t, path)
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(path, info.Size()-1); err != nil {
		t.Fatal(err)
	}
	registry, err := NewDefaultArtifactAdapterRegistry()
	if err != nil {
		t.Fatal(err)
	}
	_, err = InspectArtifact(context.Background(), registry, ArtifactLocator{Path: path}, limits)
	var diagErr *ArtifactDiagnosticError
	if !errors.As(err, &diagErr) {
		t.Fatalf("inspection error = %v, want ArtifactDiagnosticError", err)
	}
	if err := diagErr.Diagnostic.Validate(); err != nil {
		t.Fatalf("adapter diagnostic must validate: %v", err)
	}
	rendered := diagErr.Error()
	if strings.Contains(rendered, dir) || strings.Contains(rendered, filepath.Base(path)) {
		t.Fatalf("adapter diagnostic leaked a local path: %q", rendered)
	}
}

func TestArtifactRemoteLocatorAndTrustBoundary(t *testing.T) {
	limits := DefaultArtifactContractLimits()
	registry, err := NewDefaultArtifactAdapterRegistry()
	if err != nil {
		t.Fatal(err)
	}
	for _, path := range []string{
		"https://example.invalid/model.safetensors",
		"s3://bucket/model.safetensors",
		"file:///tmp/model.safetensors",
	} {
		if _, err := OpenArtifact(context.Background(), registry, ArtifactLocator{Path: path}, limits); !errors.Is(err, errs.ErrUnsupportedOperation) {
			t.Fatalf("remote locator %q error = %v, want ErrUnsupportedOperation", path, err)
		}
	}
	if err := (ArtifactLocator{Path: "https://example.invalid/model"}).Validate(); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("remote locator Validate error = %v, want ErrUnsupportedOperation", err)
	}
}

func TestDefaultArtifactAdapterDeclaresHonestBudgets(t *testing.T) {
	adapter, err := NewDefaultSafetensorsArtifactAdapter()
	if err != nil {
		t.Fatal(err)
	}
	if adapter.Capabilities().Decompresses {
		t.Fatal("safetensors adapter must not claim decompression")
	}
	if adapter.Limits().MaxDecompressedBytes != 0 {
		t.Fatalf("safetensors adapter decompression budget = %d, want 0", adapter.Limits().MaxDecompressedBytes)
	}
	fileLimits := DefaultSafetensorsLimits()
	limits := adapter.Limits()
	// MaxTotalBytes adalah budget TOTAL kontrak lintas berkas/shard
	// dan sah melebihi batas per-berkas parser (regresi D1-2);
	// dimensi lain tetap tidak boleh melebihi parser.
	if limits.MaxTensors > fileLimits.MaxTensors || limits.MaxRank > fileLimits.MaxShapeRank ||
		limits.MaxDimension > fileLimits.MaxDimension || limits.MaxElements > fileLimits.MaxElements {
		t.Fatalf("adapter limits %+v exceed parser limits %+v", limits, fileLimits)
	}
	if want := DefaultArtifactContractLimits().MaxTotalBytes; limits.MaxTotalBytes != want {
		t.Fatalf("adapter MaxTotalBytes = %d, want contract total %d", limits.MaxTotalBytes, want)
	}
}
