package storage

import "sync/atomic"

// StorageStats adalah snapshot observability storage/mapping. Counter ini
// hanya mencakup handle mmap dan file-backed storage (OpenFileReadOnly,
// OpenReadOnly, MmapReadOnly*); handle HeapAllocator/Pool/Arena tidak
// dihitung karena bukan mapping OS maupun file handle.
type StorageStats struct {
	OpenMappings       int64 `json:"open_mappings"`
	MappedBytes        int64 `json:"mapped_bytes"`
	OutstandingHandles int64 `json:"outstanding_handles"`
}

var globalStorageStats struct {
	openMappings       atomic.Int64
	mappedBytes        atomic.Int64
	outstandingHandles atomic.Int64
}

// Stats mengembalikan snapshot global storage/mapping.
func Stats() StorageStats {
	return StorageStats{
		OpenMappings:       globalStorageStats.openMappings.Load(),
		MappedBytes:        globalStorageStats.mappedBytes.Load(),
		OutstandingHandles: globalStorageStats.outstandingHandles.Load(),
	}
}

func statsMappingOpened(bytes int64) {
	globalStorageStats.openMappings.Add(1)
	if bytes > 0 {
		globalStorageStats.mappedBytes.Add(bytes)
	}
}
func statsMappingClosed(bytes int64) {
	globalStorageStats.openMappings.Add(-1)
	if bytes > 0 {
		globalStorageStats.mappedBytes.Add(-bytes)
	}
}
func statsHandleOpened() { globalStorageStats.outstandingHandles.Add(1) }
func statsHandleClosed() { globalStorageStats.outstandingHandles.Add(-1) }
