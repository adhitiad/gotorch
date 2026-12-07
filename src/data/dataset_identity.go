package data

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
)

// RandomAccessDataset adalah Dataset akses acak berhingga: Len diketahui
// dan stabil, At membaca sampel berdasarkan indeks. Ini juga kontrak
// map-style (indeks -> sampel); keduanya adalah metode yang sama persis
// sehingga tidak perlu tipe terpisah selain nama.
type RandomAccessDataset interface {
	Dataset
}

// MapDataset adalah nama kontrak map-style untuk dataset akses acak
// berindeks. Alias dari RandomAccessDataset: tidak ada perbedaan metode.
type MapDataset = RandomAccessDataset

// StreamingDataset adalah dataset sekuensial maju-saja tanpa akses acak.
// Panjangnya tidak harus diketahui di muka (lihat KnownLength).
type StreamingDataset interface {
	Source
}

// ShardAwareDataset adalah Dataset yang dapat dibuka per shard. Setiap
// shard adalah Dataset penuh atas subset data; gabungan semua shard
// menentukan data yang terlihat lewat Dataset induk sesuai kontrak
// komposisinya.
type ShardAwareDataset interface {
	Dataset
	NumShards() int
	OpenShard(ctx context.Context, shard int) (Dataset, error)
}

// KnownLength diimplementasikan sumber streaming yang mengetahui sisa
// panjangnya. Nilai yang dikembalikan adalah jumlah sampel yang masih
// dapat dibaca dari posisi saat ini, bukan total historis.
type KnownLength interface {
	KnownLength() (int64, bool)
}

// SourceLength melaporkan sisa panjang yang diketahui sumber, bila sumber
// mengimplementasikan KnownLength. Sumber tanpa panjang diketahui
// mengembalikan (0, false).
func SourceLength(source Source) (int64, bool) {
	if isNil(source) {
		return 0, false
	}
	if known, ok := source.(KnownLength); ok {
		return known.KnownLength()
	}
	return 0, false
}

// DatasetIdentity adalah metadata identitas/versi deterministik sebuah
// dataset. Nama dan versi sama-sama wajib non-kosong agar valid.
type DatasetIdentity struct {
	Name    string
	Version string
}

// Valid melaporkan apakah identitas memiliki nama dan versi non-kosong.
func (id DatasetIdentity) Valid() bool {
	return id.Name != "" && id.Version != ""
}

func (id DatasetIdentity) String() string {
	return fmt.Sprintf("%s@%s", id.Name, id.Version)
}

// IdentifiedDataset diimplementasikan dataset yang membawa identitas
// stabilnya sendiri.
type IdentifiedDataset interface {
	DatasetIdentity() DatasetIdentity
}

// DatasetIdentityOf mengembalikan identitas dataset: dari
// IdentifiedDataset bila tersedia dan valid, selain itu fallback
// deterministik berbasis tipe konkret dengan versi "unversioned".
// Fallback itu lemah: komposisi dari anak tanpa identitas hanya
// membedakan tipe anak, bukan isinya — identitas sekuat metadata yang
// dideklarasikan dataset anak.
func DatasetIdentityOf(dataset Dataset) DatasetIdentity {
	if identified, ok := dataset.(IdentifiedDataset); ok {
		if id := identified.DatasetIdentity(); id.Valid() {
			return id
		}
	}
	return DatasetIdentity{Name: fmt.Sprintf("%T", dataset), Version: "unversioned"}
}

// deriveIdentityVersion menghitung versi turunan deterministik dari
// bagian-bagian identitas induk (hash hex penuh agar komposisi berbeda
// hampir pasti berbeda versi).
func deriveIdentityVersion(parts ...string) string {
	hash := sha256.New()
	for _, part := range parts {
		_, _ = fmt.Fprintf(hash, "%d:%s\x1f", len(part), part)
	}
	return hex.EncodeToString(hash.Sum(nil))
}
