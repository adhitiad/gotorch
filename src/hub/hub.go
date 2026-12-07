// Package hub mendefinisikan kontrak provider-neutral opsional untuk distribusi artifact model.
// Core package ini hanya berisi kontrak, validasi, verifikasi checksum, cache terikat
// dan orkestrasi fetch; transport maupun fitur vendor-spesifik disediakan aplikasi
// lewat adapter Source/AuthAdapter. Package ini tidak mengeksekusi artifact.
package hub

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// RevisionID identifies an immutable artifact revision. Mutable refs like
// "latest" are not accepted by this contract.
type RevisionID string

func (r RevisionID) Validate() error {
	if r == "" || len(r) > 128 {
		return errs.ErrInvalidArgument
	}
	// Mutable refs are rejected by contract; callers must pin an immutable revision.
	if r == "latest" || r == "LATEST" {
		return errs.ErrInvalidArgument
	}
	for i := 0; i < len(r); i++ {
		c := r[i]
		if !((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.') {
			return errs.ErrInvalidArgument
		}
	}
	return nil
}

// ArtifactRef is a provider-neutral reference to a model artifact revision.
type ArtifactRef struct {
	Provider string
	Model    string
	Revision RevisionID
}

func (r ArtifactRef) Validate() error {
	if r.Provider == "" || r.Model == "" {
		return errs.ErrInvalidArgument
	}
	return r.Revision.Validate()
}

// Checksum adalah digest SHA-256 huruf kecil (64 hex) yang mengidentifikasi isi
// artifact. Checksum membuktikan integritas saja; ia bukan autentikasi, bukti
// provenance, atau tanda tangan. Representasi kanoniknya adalah hex tanpa prefix.
type Checksum string

// ParseChecksum menerima "<64 hex>" atau "sha256:<64 hex>" dan mengembalikan
// bentuk kanonik huruf kecil tanpa prefix.
func ParseChecksum(value string) (Checksum, error) {
	trimmed := strings.ToLower(strings.TrimSpace(value))
	trimmed = strings.TrimPrefix(trimmed, "sha256:")
	if len(trimmed) != sha256.Size*2 {
		return "", fmt.Errorf("%w: checksum must be %d hex characters", errs.ErrInvalidArgument, sha256.Size*2)
	}
	if _, err := hex.DecodeString(trimmed); err != nil {
		return "", fmt.Errorf("%w: checksum is not hexadecimal", errs.ErrInvalidArgument)
	}
	return Checksum(trimmed), nil
}

// Validate memeriksa bentuk kanonik checksum.
func (c Checksum) Validate() error {
	if c == "" {
		return nil
	}
	_, err := ParseChecksum(string(c))
	return err
}

// Matches melaporkan apakah data memiliki digest checksum ini.
func (c Checksum) Matches(data []byte) bool {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:]) == string(c)
}

// String mengembalikan checksum dalam bentuk "sha256:<hex>".
func (c Checksum) String() string {
	if c == "" {
		return ""
	}
	return "sha256:" + string(c)
}

// FetchRequest requests one immutable revision.
type FetchRequest struct {
	Ref      ArtifactRef
	MaxBytes int64
	// ExpectedChecksum adalah digest wajib artifact. Bila kosong, source
	// harus menyatakan digest; fetch tanpa digest apa pun ditolak.
	ExpectedChecksum Checksum
	// CacheDir adalah direktori cache disk; wajib untuk Fetcher.
	CacheDir string
}

// FetchResult describes a verified local artifact.
type FetchResult struct {
	Ref      ArtifactRef
	Path     string
	Checksum string
	Bytes    int64
	// Resumed melaporkan bahwa unduhan dilanjutkan dari data parsial.
	Resumed bool
	// License adalah tampilan lisensi dari model card bila dinyatakan.
	License string
}

// Client is an optional provider-neutral hub client interface.
// Implementations must require pinned revisions and verify checksums before
// reporting success. Implementations must not execute artifact contents.
type Client interface {
	Fetch(ctx context.Context, req FetchRequest) (FetchResult, error)
}

// TokenProvider supplies auth material explicitly. Tokens must not be logged.
type TokenProvider interface {
	Token(ctx context.Context) (string, error)
}

// ProgressSink receives bounded progress updates.
type ProgressSink func(downloaded, total int64)
