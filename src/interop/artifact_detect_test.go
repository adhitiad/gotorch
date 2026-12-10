package interop

import (
	"encoding/binary"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func artifactTestGGUFHeader(version uint32) []byte {
	header := make([]byte, 16)
	copy(header, []byte("GGUF"))
	binary.LittleEndian.PutUint32(header[4:8], version)
	return header
}

func artifactTestNativeHeader(version uint32) []byte {
	header := make([]byte, 48)
	copy(header, nativeMagic[:])
	binary.LittleEndian.PutUint32(header[nativeMagicBytes:nativeMagicBytes+4], version)
	return header
}

func artifactTestSafetensorsHeader() []byte {
	headerJSON := []byte(`{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}`)
	out := make([]byte, 8, 8+len(headerJSON)+8)
	binary.LittleEndian.PutUint64(out, uint64(len(headerJSON)))
	out = append(out, headerJSON...)
	out = append(out, make([]byte, 8)...)
	return out
}

func TestDetectArtifactHeader(t *testing.T) {
	limits := DefaultArtifactContractLimits()
	tests := []struct {
		name         string
		header       []byte
		override     ArtifactFormatID
		wantFormat   ArtifactFormatID
		wantKind     ArtifactKind
		wantVersion  int64
		wantEvidence ArtifactDetectionEvidence
		wantCode     ArtifactDiagnosticCode
	}{
		{name: "gguf v3", header: artifactTestGGUFHeader(3), wantFormat: ArtifactFormatGGUF, wantKind: ArtifactKindStorage, wantVersion: 3, wantEvidence: ArtifactEvidenceContent},
		{name: "gguf v2", header: artifactTestGGUFHeader(2), wantFormat: ArtifactFormatGGUF, wantKind: ArtifactKindStorage, wantVersion: 2, wantEvidence: ArtifactEvidenceContent},
		{name: "gguf unsupported version", header: artifactTestGGUFHeader(4), wantFormat: ArtifactFormatGGUF, wantKind: ArtifactKindStorage, wantVersion: 4, wantEvidence: ArtifactEvidenceContent, wantCode: ArtifactDiagnosticUnsupportedVersion},
		{name: "gguf truncated", header: []byte("GGUF"), wantFormat: ArtifactFormatGGUF, wantKind: ArtifactKindStorage, wantEvidence: ArtifactEvidenceContent, wantCode: ArtifactDiagnosticMalformed},
		{name: "native v1", header: artifactTestNativeHeader(1), wantFormat: ArtifactFormatNative, wantKind: ArtifactKindStorage, wantVersion: 1, wantEvidence: ArtifactEvidenceContent},
		{name: "native unsupported version", header: artifactTestNativeHeader(2), wantFormat: ArtifactFormatNative, wantKind: ArtifactKindStorage, wantVersion: 2, wantEvidence: ArtifactEvidenceContent, wantCode: ArtifactDiagnosticUnsupportedVersion},
		{name: "safetensors", header: artifactTestSafetensorsHeader(), wantFormat: ArtifactFormatSafetensors, wantKind: ArtifactKindStorage, wantVersion: 1, wantEvidence: ArtifactEvidenceContent},
		{name: "zip checkpoint ambiguous", header: []byte{'P', 'K', 3, 4, 1, 2, 3, 4}, wantKind: ArtifactKindCheckpoint, wantEvidence: ArtifactEvidenceContent, wantCode: ArtifactDiagnosticAmbiguousFormat},
		{name: "unknown content", header: []byte("hello artifact world"), wantEvidence: ArtifactEvidenceContent, wantCode: ArtifactDiagnosticUnsupportedFormat},
		{name: "empty", header: nil, wantEvidence: ArtifactEvidenceContent, wantCode: ArtifactDiagnosticMalformed},
		{name: "override conflicts with gguf", header: artifactTestGGUFHeader(3), override: ArtifactFormatSafetensors, wantFormat: ArtifactFormatGGUF, wantKind: ArtifactKindStorage, wantVersion: 3, wantEvidence: ArtifactEvidenceContent, wantCode: ArtifactDiagnosticAmbiguousFormat},
		{name: "override agrees with gguf", header: artifactTestGGUFHeader(3), override: ArtifactFormatGGUF, wantFormat: ArtifactFormatGGUF, wantKind: ArtifactKindStorage, wantVersion: 3, wantEvidence: ArtifactEvidenceContent},
		{name: "onnx override only", header: []byte("hello artifact world"), override: ArtifactFormatONNX, wantFormat: ArtifactFormatONNX, wantKind: ArtifactKindGraph, wantEvidence: ArtifactEvidenceOverride},
		{name: "safetensors override only", header: []byte("hello artifact world"), override: ArtifactFormatSafetensors, wantFormat: ArtifactFormatSafetensors, wantKind: ArtifactKindStorage, wantEvidence: ArtifactEvidenceOverride},
		{name: "zip with override still ambiguous", header: []byte{'P', 'K', 3, 4, 1}, override: ArtifactFormatONNX, wantKind: ArtifactKindCheckpoint, wantEvidence: ArtifactEvidenceContent, wantCode: ArtifactDiagnosticAmbiguousFormat},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			det, err := DetectArtifactHeaderWithOverride(tc.header, tc.override, limits)
			if tc.wantCode == "" && err != nil {
				t.Fatalf("detect: %v", err)
			}
			if tc.wantCode != "" {
				var diagErr *ArtifactDiagnosticError
				if !errors.As(err, &diagErr) {
					t.Fatalf("error = %T %v, want ArtifactDiagnosticError", err, err)
				}
				if diagErr.Diagnostic.Code != tc.wantCode {
					t.Fatalf("diagnostic code = %q, want %q", diagErr.Diagnostic.Code, tc.wantCode)
				}
				if det.Diagnostic == nil || det.Diagnostic.Code != tc.wantCode {
					t.Fatalf("detection diagnostic = %+v, want code %q", det.Diagnostic, tc.wantCode)
				}
			}
			if det.Format != tc.wantFormat || det.Kind != tc.wantKind || det.Version != tc.wantVersion || det.Evidence != tc.wantEvidence {
				t.Fatalf("detection = %+v, want format=%q kind=%q version=%d evidence=%q", det, tc.wantFormat, tc.wantKind, tc.wantVersion, tc.wantEvidence)
			}
		})
	}

	if _, err := DetectArtifactHeaderWithOverride([]byte("x"), "yaml", limits); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("invalid override error = %v, want ErrInvalidArgument", err)
	}
	if _, err := DetectArtifactHeader(artifactTestGGUFHeader(3), ArtifactContractLimits{}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("invalid limits error = %v, want ErrInvalidArgument", err)
	}
}

func TestDetectArtifactFileIgnoresExtension(t *testing.T) {
	limits := DefaultArtifactContractLimits()
	dir := t.TempDir()

	ggufPath := filepath.Join(dir, "model.safetensors")
	if err := os.WriteFile(ggufPath, artifactTestGGUFHeader(3), 0o600); err != nil {
		t.Fatal(err)
	}
	det, err := DetectArtifactFile(ggufPath, "", limits)
	if err != nil {
		t.Fatalf("detect gguf-spoofed file: %v", err)
	}
	if det.Format != ArtifactFormatGGUF || det.Version != 3 || det.Size == 0 {
		t.Fatalf("spoofed safetensors name detection = %+v, want gguf v3 with size", det)
	}

	stPath := filepath.Join(dir, "weights.gguf")
	if err := os.WriteFile(stPath, artifactTestSafetensorsHeader(), 0o600); err != nil {
		t.Fatal(err)
	}
	det, err = DetectArtifactFile(stPath, "", limits)
	if err != nil {
		t.Fatalf("detect safetensors-spoofed file: %v", err)
	}
	if det.Format != ArtifactFormatSafetensors || det.Version != 1 {
		t.Fatalf("spoofed gguf name detection = %+v, want safetensors v1", det)
	}

	emptyPath := filepath.Join(dir, "empty.bin")
	if err := os.WriteFile(emptyPath, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := DetectArtifactFile(emptyPath, "", limits); err == nil {
		t.Fatal("empty artifact file must fail detection")
	} else {
		var diagErr *ArtifactDiagnosticError
		if !errors.As(err, &diagErr) || diagErr.Diagnostic.Code != ArtifactDiagnosticMalformed {
			t.Fatalf("empty file error = %v, want malformed diagnostic", err)
		}
	}
}

func TestArtifactFormatVersionRanges(t *testing.T) {
	for format, want := range map[ArtifactFormatID]ArtifactVersionRange{
		ArtifactFormatSafetensors: {Min: 1, Max: 1},
		ArtifactFormatNative:      {Min: 1, Max: 1},
		ArtifactFormatGGUF:        {Min: 2, Max: 3},
		ArtifactFormatONNX:        {Min: MinONNXIRVersion, Max: MaxONNXIRVersion},
	} {
		got, ok := ArtifactFormatVersionRange(format)
		if !ok || got != want || !got.Contains(want.Min) || !got.Contains(want.Max) || got.Contains(want.Max+1) {
			t.Fatalf("format %s range = %+v ok=%v, want %+v", format, got, ok, want)
		}
	}
	if _, ok := ArtifactFormatVersionRange("yaml"); ok {
		t.Fatal("unknown format must not have a version range")
	}
	if err := (ArtifactVersionRange{Min: 3, Max: 2}).Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("reversed range error = %v, want ErrInvalidArgument", err)
	}
}
