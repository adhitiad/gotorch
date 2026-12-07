// Package hub mendefinisikan kontrak provider-neutral opsional untuk distribusi artifact model.
// Package ini tidak memuat implementasi network/provider dan tidak mengeksekusi artifact.
package hub

import (
	"context"
	"io"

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

// FetchRequest requests one immutable revision.
type FetchRequest struct {
	Ref      ArtifactRef
	MaxBytes int64
}

// FetchResult describes a verified local artifact.
type FetchResult struct {
	Ref      ArtifactRef
	Path     string
	Checksum string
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

var _ = io.Discard
