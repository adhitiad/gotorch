package registry

import (
	"context"
	"io"
)

// ArtifactStore adalah kontrak typed untuk penyimpanan blob artefak.
// Implementasi harus membatasi baca/tulis dan menghormati pembatalan context.
type ArtifactStore interface {
	// Put menyimpan blob dan mengembalikan alamat konten SHA-256.
	// Implementasi harus membaca secara terbatas dan menolak blob melebihi batas.
	Put(ctx context.Context, r io.Reader) (ContentAddress, int64, error)
	// Open membuka blob terverifikasi untuk dibaca. Caller wajib menutup reader.
	Open(ctx context.Context, addr ContentAddress) (io.ReadCloser, error)
	// Verify memverifikasi digest dan batas ukuran blob.
	Verify(ctx context.Context, addr ContentAddress) error
	// Has melaporkan apakah blob ada.
	Has(ctx context.Context, addr ContentAddress) (bool, error)
}

// ModelRegistry adalah kontrak typed untuk metadata model lokal/remote.
// Implementasi harus memvalidasi input, membatasi ukuran, dan menghormati context.
type ModelRegistry interface {
	// Lookup mengembalikan entry berdasarkan nama model.
	Lookup(ctx context.Context, name string) (Entry, bool, error)
	// Resolve mengembalikan entry berdasarkan nama, alias, atau name@revision.
	Resolve(ctx context.Context, ref string) (Entry, bool, error)
	// List mengembalikan semua entry dalam urutan deterministik.
	List(ctx context.Context) ([]Entry, error)
	// Publish mempublikasikan entry yang sudah tervalidasi secara atomik.
	Publish(ctx context.Context, entry Entry) error
}
