package observability

import (
	"fmt"
	"runtime"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// Nama komponen profil memori pada himpunan tertutup.
const (
	MemoryComponentHeap          = "heap"
	MemoryComponentResidentSet   = "resident_set"
	MemoryComponentMappedVirtual = "mapped_virtual"
	MemoryComponentVirtualSize   = "virtual_size"
	MemoryComponentKVCache       = "kv_cache"
	MemoryComponentWorkspace     = "workspace"
)

// MemoryCollectionOverhead adalah kode pengungkapan biaya pengumpulan:
// setiap profil titik memanggil runtime.ReadMemStats (yang berhenti
// sebentar seluruh goroutine) dan membaca statistik proses OS. Sampler
// harus dipilih dengan interval eksplisit oleh pemanggil; tidak ada
// pengumpulan di latar belakang tanpa diminta.
const MemoryCollectionOverhead = "readmemstats_point_sample"

// MemoryProvenance menyatakan asal sebuah pengukuran memori. Nilai
// unavailable selalu berpasangan dengan byte nol — tidak pernah tebakan.
type MemoryProvenance string

const (
	MemoryMeasured    MemoryProvenance = "measured"
	MemoryEstimated   MemoryProvenance = "estimated"
	MemoryUnavailable MemoryProvenance = "unavailable"
)

func (p MemoryProvenance) Valid() bool {
	switch p {
	case MemoryMeasured, MemoryEstimated, MemoryUnavailable:
		return true
	default:
		return false
	}
}

func (p MemoryProvenance) String() string {
	if p.Valid() {
		return string(p)
	}
	return "unknown"
}

// MemoryComponent adalah satu pengukuran/provenans dalam profil.
// resident_set dan mapped_virtual adalah pengukuran berbeda yang
// sengaja tidak pernah dijumlahkan atau saling menggantikan (halaman
// termedap adalah bagian dari RSS, bukan tambahan di atasnya).
type MemoryComponent struct {
	Name       string           `json:"name"`
	Bytes      int64            `json:"bytes"`
	Provenance MemoryProvenance `json:"provenance"`
}

// MemoryProfile adalah potret memori titik-waktu yang terkorelasi dari
// heap Go, resident set proses, mapping virtual storage, ukuran
// virtual proses, KV-cache, dan workspace — masing-masing dengan
// provenans eksplisit.
type MemoryProfile struct {
	CollectedAt time.Time         `json:"collected_at"`
	Basis       string            `json:"basis"`
	Overhead    string            `json:"overhead"`
	Components  []MemoryComponent `json:"components"`
}

func validMemoryComponentName(name string) bool {
	switch name {
	case MemoryComponentHeap, MemoryComponentResidentSet,
		MemoryComponentMappedVirtual, MemoryComponentVirtualSize,
		MemoryComponentKVCache, MemoryComponentWorkspace:
		return true
	default:
		return false
	}
}

// Component mengembalikan komponen bernama dari profil, bila ada.
func (p MemoryProfile) Component(name string) (MemoryComponent, bool) {
	for _, c := range p.Components {
		if c.Name == name {
			return c, true
		}
	}
	return MemoryComponent{}, false
}

// Validate memeriksa profil konsisten: provenans dikenal per komponen,
// byte negatif ditolak, unavailable harus nol, dan nama tertutup unik.
func (p MemoryProfile) Validate() error {
	if p.CollectedAt.IsZero() {
		return fmt.Errorf("%w: memory profile time is required", errs.ErrInvalidArgument)
	}
	if len(p.Components) == 0 {
		return fmt.Errorf("%w: memory profile requires at least one component", errs.ErrInvalidArgument)
	}
	seen := make(map[string]struct{}, len(p.Components))
	for _, c := range p.Components {
		if !validMemoryComponentName(c.Name) {
			return fmt.Errorf("%w: unknown memory component", errs.ErrInvalidArgument)
		}
		if !c.Provenance.Valid() {
			return fmt.Errorf("%w: unknown memory provenance", errs.ErrInvalidArgument)
		}
		if c.Bytes < 0 {
			return fmt.Errorf("%w: memory component bytes must not be negative", errs.ErrInvalidArgument)
		}
		if c.Provenance == MemoryUnavailable && c.Bytes != 0 {
			return fmt.Errorf("%w: unavailable memory component must report zero bytes", errs.ErrInvalidArgument)
		}
		if _, dup := seen[c.Name]; dup {
			return fmt.Errorf("%w: duplicate memory component", errs.ErrInvalidArgument)
		}
		seen[c.Name] = struct{}{}
	}
	return nil
}

// MemoryInputs adalah masukan eksplisit pemilik untuk komponen yang
// tidak dapat dikumpulkan proses sendiri (KV-cache, workspace) dan
// override pengukuran proses bila pemilik memiliki pengukuran yang
// lebih baik. Pointer nil berarti kolektor mengukur sendiri.
type MemoryInputs struct {
	HeapBytes        *int64
	ResidentSetBytes *int64
	VirtualSizeBytes *int64
	MappedBytes      *int64
	KVCacheBytes     int64
	// KVCacheProvenance kosong berarti tidak tersedia.
	KVCacheProvenance MemoryProvenance
	WorkspaceBytes    int64
	// WorkspaceProvenance kosong berarti tidak tersedia.
	WorkspaceProvenance MemoryProvenance
	CollectedAt         time.Time
}

func ownerComponent(name string, bytes int64, provenance MemoryProvenance) (MemoryComponent, error) {
	if bytes < 0 {
		return MemoryComponent{}, fmt.Errorf("%w: %s bytes must not be negative", errs.ErrInvalidArgument, name)
	}
	if provenance == "" {
		provenance = MemoryUnavailable
	}
	if !provenance.Valid() {
		return MemoryComponent{}, fmt.Errorf("%w: unknown %s provenance", errs.ErrInvalidArgument, name)
	}
	if provenance == MemoryUnavailable {
		if bytes != 0 {
			return MemoryComponent{}, fmt.Errorf("%w: unavailable %s must report zero bytes", errs.ErrInvalidArgument, name)
		}
		return MemoryComponent{Name: name, Bytes: 0, Provenance: MemoryUnavailable}, nil
	}
	return MemoryComponent{Name: name, Bytes: bytes, Provenance: provenance}, nil
}

func measuredComponent(name string, bytes int64, ok bool) MemoryComponent {
	if !ok || bytes < 0 {
		return MemoryComponent{Name: name, Bytes: 0, Provenance: MemoryUnavailable}
	}
	return MemoryComponent{Name: name, Bytes: bytes, Provenance: MemoryMeasured}
}

// CollectMemoryProfile mengumpulkan potret memori titik-waktu. Heap
// selalu terukur dari runtime; RSS dan ukuran virtual tersedia di
// Linux, RSS tersedia di Windows (psapi), sisanya dinyatakan unavailable
// secara eksplisit. Mapped bytes adalah counter storage proses
// (virtual termedap), dan dengan sengaja dilaporkan sebagai komponen
// terpisah dari resident set.
func CollectMemoryProfile(in MemoryInputs) (MemoryProfile, error) {
	heap := in.HeapBytes
	if heap == nil {
		var ms runtime.MemStats
		runtime.ReadMemStats(&ms)
		v := int64(ms.HeapAlloc)
		heap = &v
	}
	if *heap < 0 {
		return MemoryProfile{}, fmt.Errorf("%w: heap bytes must not be negative", errs.ErrInvalidArgument)
	}
	if in.ResidentSetBytes != nil && *in.ResidentSetBytes < 0 {
		return MemoryProfile{}, fmt.Errorf("%w: resident set bytes must not be negative", errs.ErrInvalidArgument)
	}
	if in.VirtualSizeBytes != nil && *in.VirtualSizeBytes < 0 {
		return MemoryProfile{}, fmt.Errorf("%w: virtual size bytes must not be negative", errs.ErrInvalidArgument)
	}
	platRSS, platVirtual, platRSSOK, platVirtualOK := collectProcessMemory()
	if in.ResidentSetBytes != nil {
		platRSS, platRSSOK = *in.ResidentSetBytes, true
	}
	if in.VirtualSizeBytes != nil {
		platVirtual, platVirtualOK = *in.VirtualSizeBytes, true
	}
	mapped := in.MappedBytes
	if mapped == nil {
		v := CollectMappings().MappedBytes
		mapped = &v
	}
	if *mapped < 0 {
		return MemoryProfile{}, fmt.Errorf("%w: mapped bytes must not be negative", errs.ErrInvalidArgument)
	}
	kv, err := ownerComponent(MemoryComponentKVCache, in.KVCacheBytes, in.KVCacheProvenance)
	if err != nil {
		return MemoryProfile{}, err
	}
	workspace, err := ownerComponent(MemoryComponentWorkspace, in.WorkspaceBytes, in.WorkspaceProvenance)
	if err != nil {
		return MemoryProfile{}, err
	}
	collected := in.CollectedAt
	if collected.IsZero() {
		collected = time.Now().UTC()
	}
	profile := MemoryProfile{
		CollectedAt: collected,
		Basis:       "point_sample",
		Overhead:    MemoryCollectionOverhead,
		Components: []MemoryComponent{
			{Name: MemoryComponentHeap, Bytes: *heap, Provenance: MemoryMeasured},
			measuredComponent(MemoryComponentResidentSet, platRSS, platRSSOK),
			{Name: MemoryComponentMappedVirtual, Bytes: *mapped, Provenance: MemoryMeasured},
			measuredComponent(MemoryComponentVirtualSize, platVirtual, platVirtualOK),
			kv,
			workspace,
		},
	}
	if err := profile.Validate(); err != nil {
		return MemoryProfile{}, err
	}
	return profile, nil
}
