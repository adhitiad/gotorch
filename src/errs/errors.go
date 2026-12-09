// Package errs defines stable sentinel errors shared by GoTorch contracts.
package errs

import "errors"

var (
	ErrInvalidArgument      = errors.New("gotorch: invalid argument")
	ErrInvalidShape         = errors.New("gotorch: invalid shape")
	ErrShapeOverflow        = errors.New("gotorch: shape or storage size overflow")
	ErrUnsupportedDType     = errors.New("gotorch: unsupported dtype")
	ErrInvalidLayout        = errors.New("gotorch: invalid layout")
	ErrOutOfBounds          = errors.New("gotorch: storage range out of bounds")
	ErrStorageReleased      = errors.New("gotorch: storage handle released")
	ErrInvalidState         = errors.New("gotorch: invalid lifecycle state")
	ErrInvalidDistributedID = errors.New("gotorch: invalid distributed identity")
	// ErrUnauthenticated dikembalikan bila operasi terproteksi dipanggil
	// tanpa principal terautentikasi yang valid (termasuk yang kedaluwarsa).
	ErrUnauthenticated = errors.New("gotorch: unauthenticated")
	// ErrUnauthorized dikembalikan bila principal terautentikasi tidak
	// diizinkan oleh policy untuk operasi pada resource tertentu.
	ErrUnauthorized = errors.New("gotorch: unauthorized")
	// ErrTenantMismatch dikembalikan bila tenant principal tidak sama
	// dengan tenant resource owner pada operasi yang terikat tenant.
	ErrTenantMismatch                  = errors.New("gotorch: tenant mismatch")
	ErrUnsupportedOperation            = errors.New("gotorch: unsupported operation")
	ErrUnsupportedBackend              = errors.New("gotorch: unsupported backend")
	ErrOverlappingWrite                = errors.New("gotorch: bulk write to overlapping tensor view")
	ErrInvalidSerialization            = errors.New("gotorch: invalid tensor serialization")
	ErrUnsupportedSerializationVersion = errors.New("gotorch: unsupported tensor serialization version")
	ErrNoGradient                      = errors.New("gotorch: gradient is not available")
	ErrNonFiniteGradient               = errors.New("gotorch: non-finite gradient")
	ErrEarlyStopping                   = errors.New("gotorch: early stopping")
	ErrGradientShapeMismatch           = errors.New("gotorch: gradient shape or dtype mismatch")
	ErrOperationAlreadyRegistered      = errors.New("gotorch: autograd operation already registered")
	ErrGraphCycle                      = errors.New("gotorch: graph contains a cycle")
	ErrNodeNotFound                    = errors.New("gotorch: graph node not found")
	ErrValueNotFound                   = errors.New("gotorch: graph value not found")
	ErrDuplicateNodeID                 = errors.New("gotorch: duplicate graph node ID")
	ErrDuplicateValueID                = errors.New("gotorch: duplicate graph value ID")
	ErrInvalidGraph                    = errors.New("gotorch: invalid graph")
	ErrUnsupportedPlatform             = errors.New("gotorch: unsupported compute platform")
	ErrCPUFeaturesUnavailable          = errors.New("gotorch: CPU feature snapshot unavailable")

	// ErrResourceExhausted dikembalikan saat alokasi atau sumber daya melebihi batas yang ditetapkan
	// (melampaui batas memori, antrian, atau payload). Complement ErrMemoryLimit di paket memory.
	ErrResourceExhausted = errors.New("gotorch: resource exhausted")

	// ErrInternal mencerminkan kegagalan internal framework yang bukan disebabkan input pengguna yang tidak valid.
	ErrInternal = errors.New("gotorch: internal failure")

	// ErrUnsupportedArchitecture dikembalikan bila arsitektur model tidak termasuk
	// subset yang didukung runtime TASK_14 (format tidak implies arsitektur dieksekusi).
	ErrUnsupportedArchitecture = errors.New("gotorch: unsupported model architecture")
	// ErrUnsupportedQuantization dikembalikan bila tipe kuantisasi tensor tidak terdaftar
	// atau tidak dapat dieksekusi oleh subset awal.
	ErrUnsupportedQuantization = errors.New("gotorch: unsupported quantization type")
	// ErrUnsupportedTokenizer dikembalikan bila aset/algoritme tokenizer tidak dapat
	// diikat pada revisi model.
	ErrUnsupportedTokenizer = errors.New("gotorch: unsupported tokenizer")
	// ErrMissingWeights dikembalikan bila bobot parameter yang diperlukan tidak ada
	// dalam artefak yang dimuat.
	ErrMissingWeights = errors.New("gotorch: missing model weights")
	// ErrIncompatibleTokenizer dikembalikan bila kosakata tokenizer tidak cocok
	// dengan ukuran embedding model.
	ErrIncompatibleTokenizer = errors.New("gotorch: incompatible tokenizer")
)
