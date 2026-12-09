package observability

import (
	"context"
	"errors"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/memory"
)

// ErrorCategory adalah kategori kegagalan stabil untuk field log/metrik.
// Himpunan ini tertutup: kategori baru hanya ditambah, nilai yang ada
// tidak pernah diganti artinya. Kategori tidak pernah diturunkan dari
// teks error, melainkan dari errors.Is terhadap sentinel penyebab.
type ErrorCategory string

const (
	ErrorCategoryNone              ErrorCategory = "none"
	ErrorCategoryInvalidArgument   ErrorCategory = "invalid_argument"
	ErrorCategoryInvalidState      ErrorCategory = "invalid_state"
	ErrorCategoryUnsupported       ErrorCategory = "unsupported"
	ErrorCategoryNotFound          ErrorCategory = "not_found"
	ErrorCategoryUnauthorized      ErrorCategory = "unauthorized"
	ErrorCategoryConflict          ErrorCategory = "conflict"
	ErrorCategoryResourceExhausted ErrorCategory = "resource_exhausted"
	ErrorCategoryCancelled         ErrorCategory = "cancelled"
	ErrorCategoryDeadlineExceeded  ErrorCategory = "deadline_exceeded"
	ErrorCategoryUnavailable       ErrorCategory = "unavailable"
	ErrorCategoryInternal          ErrorCategory = "internal"
)

// Valid melaporkan kategori termasuk himpunan tertutup di atas.
func (c ErrorCategory) Valid() bool {
	switch c {
	case ErrorCategoryNone, ErrorCategoryInvalidArgument, ErrorCategoryInvalidState,
		ErrorCategoryUnsupported, ErrorCategoryNotFound, ErrorCategoryUnauthorized,
		ErrorCategoryConflict, ErrorCategoryResourceExhausted, ErrorCategoryCancelled,
		ErrorCategoryDeadlineExceeded, ErrorCategoryUnavailable, ErrorCategoryInternal:
		return true
	default:
		return false
	}
}

// String mengembalikan nilai kategori; kategori yang tidak dikenal
// dilaporkan sebagai "unknown" agar tidak ada teks bebas yang lolos ke log.
func (c ErrorCategory) String() string {
	if c.Valid() {
		return string(c)
	}
	return "unknown"
}

// Classify memetakan error ke kategori stabil melalui errors.Is, dengan
// presedensi tetap: cancelled, deadline_exceeded, resource_exhausted,
// unsupported, invalid_state, not_found, conflict, invalid_argument,
// lalu internal untuk ErrInternal dan semua error tak terklasifikasi.
//
// Classify hanya mengenal sentinel inti (paket errs, context, dan memory)
// agar paket ini bebas dari dependensi balik ke gateway/workflow/
// distributed. Sentinel khas paket pemilik (misalnya unauthorized pada
// gateway atau ditolak policy pada workflow) dipetakan oleh adapter di
// paket pemilik ke himpunan kategori yang sama saat instrumentasi
// T21.2/T21.3; teks error tidak pernah diparsing untuk klasifikasi.
func Classify(err error) ErrorCategory {
	if err == nil {
		return ErrorCategoryNone
	}
	switch {
	case isAny(err, context.Canceled):
		return ErrorCategoryCancelled
	case isAny(err, context.DeadlineExceeded):
		return ErrorCategoryDeadlineExceeded
	case isAny(err, memory.ErrMemoryLimit, memory.ErrArenaFull, errs.ErrResourceExhausted):
		return ErrorCategoryResourceExhausted
	case isAny(err,
		errs.ErrUnsupportedOperation, errs.ErrUnsupportedBackend,
		errs.ErrUnsupportedArchitecture, errs.ErrUnsupportedQuantization,
		errs.ErrUnsupportedTokenizer, errs.ErrUnsupportedDType,
		errs.ErrUnsupportedPlatform, errs.ErrUnsupportedSerializationVersion):
		return ErrorCategoryUnsupported
	case isAny(err,
		errs.ErrInvalidState, errs.ErrStorageReleased,
		memory.ErrPoolClosed, memory.ErrArenaClosed, memory.ErrWorkspaceClosed):
		return ErrorCategoryInvalidState
	case isAny(err, errs.ErrNodeNotFound, errs.ErrValueNotFound, memory.ErrWorkspaceMissing):
		return ErrorCategoryNotFound
	case isAny(err,
		errs.ErrOperationAlreadyRegistered, errs.ErrDuplicateNodeID,
		errs.ErrDuplicateValueID, memory.ErrWorkspaceDuplicate):
		return ErrorCategoryConflict
	case isAny(err,
		errs.ErrInvalidArgument, errs.ErrInvalidShape, errs.ErrShapeOverflow,
		errs.ErrInvalidLayout, errs.ErrOutOfBounds, errs.ErrInvalidSerialization,
		errs.ErrInvalidGraph, errs.ErrGraphCycle, errs.ErrOverlappingWrite,
		errs.ErrInvalidDistributedID, errs.ErrGradientShapeMismatch):
		return ErrorCategoryInvalidArgument
	default:
		return ErrorCategoryInternal
	}
}

func isAny(err error, targets ...error) bool {
	for _, target := range targets {
		if errors.Is(err, target) {
			return true
		}
	}
	return false
}
