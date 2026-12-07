package hub

import (
	"context"
	"errors"
	"io"
)

// Source adalah adapter provider yang menyajikan satu revisi artifact
// terpin. Perilaku vendor-spesifik (URL, tanda tangan, header khusus) milik
// paket adapter aplikasi, bukan paket core ini.
type Source interface {
	// Open mengembalikan isi artifact mulai tepat pada offset byte yang
	// diminta (untuk melanjutkan unduhan) beserta metadata sumber. Adapter
	// harus menghormati offset; bila sumber tidak dapat melanjutkan, adapter
	// harus gagal dengan error non-transient, bukan diam-diam mengirim dari awal.
	Open(ctx context.Context, ref ArtifactRef, offset int64, auth AuthMaterial) (io.ReadCloser, SourceInfo, error)
}

// SourceInfo mendeskripsikan artifact yang sedang dibuka.
type SourceInfo struct {
	// TotalBytes adalah ukuran lengkap artifact; 0 berarti tidak diketahui.
	// Bila diketahui, Fetcher memeriksanya terhadap batas sebelum menulis.
	TotalBytes int64
	// Checksum adalah digest yang dinyatakan provider; opsional. Fetcher tetap
	// memverifikasi byte yang diunduh terhadap digest ini.
	Checksum Checksum
	// ModelCard adalah metadata JSON model card opsional yang dibatasi
	// ModelCardLimits saat diurai.
	ModelCard []byte
}

// TransientError menandai kegagalan sumber yang mungkin berhasil bila
// diulang (misalnya koneksi terputus). Fetcher hanya mengulang error ini.
type TransientError struct {
	Err error
}

// Error mengembalikan pesan kesalahan terbungkus.
func (e *TransientError) Error() string {
	if e == nil || e.Err == nil {
		return "hub: transient source failure"
	}
	return "hub: transient source failure: " + e.Err.Error()
}

// Unwrap memungkinkan errors.Is/As terhadap penyebab asli.
func (e *TransientError) Unwrap() error {
	if e == nil {
		return nil
	}
	return e.Err
}

// IsTransient melaporkan apakah err (atau rantai bungkusnya) menandai
// kegagalan sementara, kecuali konteks sudah dibatalkan.
func IsTransient(err error) bool {
	if err == nil || errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return false
	}
	var transient *TransientError
	return errors.As(err, &transient)
}

// NewTransientError membungkus penyebab menjadi kegagalan sementara.
func NewTransientError(err error) error {
	if err == nil {
		return nil
	}
	return &TransientError{Err: err}
}
