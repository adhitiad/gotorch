package interop

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"io"
	"os"

	"github.com/adhitiad/gotorch/src/errs"
)

// DetectArtifactHeader mengidentifikasi format artefak dari awalan konten
// (content-first). Nama berkas dan ekstensi tidak pernah dipakai. Fungsi
// ini hanya membaca struktur awalan yang tervalidasi (magic GGUF/native
// atau header JSON SafeTensors) dan tidak memuat payload.
//
// ONNX tidak memiliki magic, sehingga tanpa override eksplisit fungsi ini
// mengembalikan diagnostik unsupported untuk konten yang tidak dikenal.
// Dengan override, hasil ditandai sebagai EvidenceOverride: penetapan itu
// adalah deklarasi pemanggil yang masih harus dibuktikan parse penuh oleh
// adapter, bukan bukti konten.
func DetectArtifactHeader(header []byte, limits ArtifactContractLimits) (ArtifactDetection, error) {
	return DetectArtifactHeaderWithOverride(header, "", limits)
}

// DetectArtifactHeaderWithOverride sama dengan DetectArtifactHeader dengan
// format yang dideklarasikan pemanggil. Override yang bertentangan dengan
// bukti konten yang kuat (magic GGUF/native atau header SafeTensors yang
// valid) adalah error ambigu, bukan kemenangan override; konten checkpoint
// arsip zip juga selalu ambigu karena konversi tepercaya adalah jalur
// terpisah dan deserialisasi pickle arbitrer dilarang di core.
func DetectArtifactHeaderWithOverride(header []byte, override ArtifactFormatID, limits ArtifactContractLimits) (ArtifactDetection, error) {
	if err := limits.Validate(); err != nil {
		return ArtifactDetection{}, err
	}
	if override != "" {
		if err := override.Validate(); err != nil {
			return ArtifactDetection{}, err
		}
	}
	if len(header) == 0 {
		det := ArtifactDetection{Evidence: ArtifactEvidenceContent}
		det.Diagnostic = &ArtifactDiagnostic{Code: ArtifactDiagnosticMalformed, Message: "artifact header is empty"}
		return det, &ArtifactDiagnosticError{Diagnostic: *det.Diagnostic}
	}

	strong, found, strongErr := detectStrongArtifactHeader(header, limits)
	isZip := len(header) >= 4 && header[0] == 'P' && header[1] == 'K' && header[2] == 3 && header[3] == 4

	if override != "" {
		if isZip {
			det := ambiguousCheckpointDetection()
			return det, &ArtifactDiagnosticError{Diagnostic: *det.Diagnostic}
		}
		if found && strong.Format != override {
			det := strong.Clone()
			diag := ArtifactDiagnostic{
				Code:    ArtifactDiagnosticAmbiguousFormat,
				Message: fmt.Sprintf("content identifies %s but override declares %s", strong.Format, override),
				Format:  strong.Format,
				Version: strong.Version,
			}
			det.Diagnostic = &diag
			return det, &ArtifactDiagnosticError{Diagnostic: diag}
		}
		if found {
			return strong, strongErr
		}
		kind, _ := override.Kind()
		return ArtifactDetection{Kind: kind, Format: override, Evidence: ArtifactEvidenceOverride}, nil
	}

	if found {
		return strong, strongErr
	}
	if isZip {
		det := ambiguousCheckpointDetection()
		return det, &ArtifactDiagnosticError{Diagnostic: *det.Diagnostic}
	}
	det := ArtifactDetection{Evidence: ArtifactEvidenceContent}
	diag := ArtifactDiagnostic{Code: ArtifactDiagnosticUnsupportedFormat, Message: "artifact content does not match any known container header"}
	det.Diagnostic = &diag
	return det, &ArtifactDiagnosticError{Diagnostic: diag}
}

func ambiguousCheckpointDetection() ArtifactDetection {
	det := ArtifactDetection{Kind: ArtifactKindCheckpoint, Evidence: ArtifactEvidenceContent}
	det.Diagnostic = &ArtifactDiagnostic{
		Code:    ArtifactDiagnosticAmbiguousFormat,
		Message: "zip-based checkpoint containers are ambiguous and require an explicit trusted conversion workflow; arbitrary pickle deserialization is not supported",
	}
	return det
}

// DetectArtifactFile membuka berkas lokal, membaca awalan terbatas, lalu
// menjalankan deteksi konten yang sama. Ekstensi berkas diabaikan
// sepenuhnya; berkas bernama .safetensors yang isinya GGUF terdeteksi
// sebagai GGUF. Ukuran berkas dicatat pada hasil deteksi.
func DetectArtifactFile(path string, override ArtifactFormatID, limits ArtifactContractLimits) (ArtifactDetection, error) {
	if path == "" {
		return ArtifactDetection{}, fmt.Errorf("%w: artifact path is required", errs.ErrInvalidArgument)
	}
	if err := limits.Validate(); err != nil {
		return ArtifactDetection{}, err
	}
	// Stat dulu dan tolak non-regular sebelum Open: membuka FIFO tanpa
	// penulis akan menggantung selamanya dan tidak dapat dibatalkan ctx.
	preInfo, err := os.Stat(path)
	if err != nil {
		return ArtifactDetection{}, artifactStatError("stat artifact", err)
	}
	if preInfo.IsDir() {
		return ArtifactDetection{}, fmt.Errorf("%w: artifact path is a directory", errs.ErrInvalidArgument)
	}
	if !preInfo.Mode().IsRegular() {
		return ArtifactDetection{}, fmt.Errorf("%w: artifact path is not a regular file", errs.ErrInvalidArgument)
	}
	file, err := os.Open(path)
	if err != nil {
		return ArtifactDetection{}, artifactStatError("open artifact", err)
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil {
		return ArtifactDetection{}, artifactStatError("stat artifact", err)
	}
	want := limits.MaxHeaderBytes + 8
	if info.Size() < want {
		want = info.Size()
	}
	header := make([]byte, want)
	if _, err := io.ReadFull(file, header); err != nil {
		return ArtifactDetection{}, fmt.Errorf("read artifact header: %w", err)
	}
	det, derr := DetectArtifactHeaderWithOverride(header, override, limits)
	det.Size = info.Size()
	return det, derr
}

// detectStrongArtifactHeader mengenali format dari bukti konten kuat.
// Hasil kedua adalah false bila tidak ada awalan yang cocok; hasil ketiga
// adalah diagnostik untuk format yang dikenali tetapi versinya di luar
// rentang yang diterima parser saat ini.
func detectStrongArtifactHeader(header []byte, limits ArtifactContractLimits) (ArtifactDetection, bool, error) {
	if len(header) >= 4 && bytes.Equal(header[:4], []byte("GGUF")) {
		det := ArtifactDetection{Kind: ArtifactKindStorage, Format: ArtifactFormatGGUF, Evidence: ArtifactEvidenceContent}
		if len(header) < 8 {
			diag := ArtifactDiagnostic{Code: ArtifactDiagnosticMalformed, Message: "GGUF header is truncated before its version", Format: ArtifactFormatGGUF}
			det.Diagnostic = &diag
			return det, true, &ArtifactDiagnosticError{Diagnostic: diag}
		}
		det.Version = int64(binary.LittleEndian.Uint32(header[4:8]))
		ggufRange := ArtifactVersionRange{Min: 2, Max: 3}
		if !ggufRange.Contains(det.Version) {
			diag := ArtifactDiagnostic{Code: ArtifactDiagnosticUnsupportedVersion, Message: fmt.Sprintf("GGUF version %d is not supported, want 2..3", det.Version), Format: ArtifactFormatGGUF, Version: det.Version}
			det.Diagnostic = &diag
			return det, true, &ArtifactDiagnosticError{Diagnostic: diag}
		}
		return det, true, nil
	}
	if len(header) >= nativeMagicBytes && bytes.Equal(header[:nativeMagicBytes], nativeMagic[:]) {
		det := ArtifactDetection{Kind: ArtifactKindStorage, Format: ArtifactFormatNative, Evidence: ArtifactEvidenceContent}
		if len(header) < nativeMagicBytes+4 {
			diag := ArtifactDiagnostic{Code: ArtifactDiagnosticMalformed, Message: "native container header is truncated before its version", Format: ArtifactFormatNative}
			det.Diagnostic = &diag
			return det, true, &ArtifactDiagnosticError{Diagnostic: diag}
		}
		det.Version = int64(binary.LittleEndian.Uint32(header[nativeMagicBytes : nativeMagicBytes+4]))
		if det.Version != int64(nativeVersion) {
			diag := ArtifactDiagnostic{Code: ArtifactDiagnosticUnsupportedVersion, Message: fmt.Sprintf("native container version %d is not supported, want %d", det.Version, nativeVersion), Format: ArtifactFormatNative, Version: det.Version}
			det.Diagnostic = &diag
			return det, true, &ArtifactDiagnosticError{Diagnostic: diag}
		}
		return det, true, nil
	}
	if det, ok := detectSafetensorsHeader(header, limits); ok {
		return det, true, nil
	}
	return ArtifactDetection{}, false, nil
}

func detectSafetensorsHeader(header []byte, limits ArtifactContractLimits) (ArtifactDetection, bool) {
	if len(header) < 8 {
		return ArtifactDetection{}, false
	}
	headerLen := binary.LittleEndian.Uint64(header[:8])
	if headerLen < 2 || headerLen > uint64(len(header)-8) {
		return ArtifactDetection{}, false
	}
	maxTensors := limits.MaxTensors
	if maxTensors <= 0 {
		maxTensors = DefaultSafetensorsLimits().MaxTensors
	}
	headerLimits := SafetensorsLimits{
		MaxFileBytes:     limits.MaxHeaderBytes + 8,
		MaxHeaderBytes:   limits.MaxHeaderBytes,
		MaxTensors:       maxTensors,
		MaxShapeRank:     limits.MaxRank,
		MaxDimension:     limits.MaxDimension,
		MaxElements:      limits.MaxElements,
		MaxStringBytes:   limits.MaxStringBytes,
		MaxMetadataBytes: limits.MaxMetadataBytes,
	}
	if int64(headerLen) > limits.MaxHeaderBytes {
		// Header yang dinyatakan lebih besar dari batas deteksi tidak
		// pernah dibaca lebih jauh; ini bukan bukti SafeTensors yang sah
		// untuk kontrak ini.
		return ArtifactDetection{}, false
	}
	if _, _, err := decodeSafetensorsHeader(header[8:8+headerLen], headerLimits); err != nil {
		return ArtifactDetection{}, false
	}
	return ArtifactDetection{Kind: ArtifactKindStorage, Format: ArtifactFormatSafetensors, Version: 1, Evidence: ArtifactEvidenceContent}, true
}
