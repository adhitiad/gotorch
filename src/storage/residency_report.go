package storage

// ResidencyReportSnapshot memisahkan angka TERUKUR dari ESTIMASI/accounting
// untuk satu snapshot residency (T49.11 R2). Kelompok measured hanya berisi
// apa yang benar-benar dapat diukur platform ini; kelompok estimated adalah
// accounting internal yang BUKAN RSS. Kedua kelompok tidak pernah dirata-rata
// atau dicampur.
type ResidencyReportSnapshot struct {
	// Measured (best-effort per platform).
	ResidentBytes     int64 `json:"resident_bytes"`
	ResidentAvailable bool  `json:"resident_available"`

	// Estimated/accounting (bukan pengukuran RSS).
	MappedBytes        int64            `json:"mapped_bytes_estimated"`
	OpenMappings       int64            `json:"open_mappings"`
	OutstandingHandles int64            `json:"outstanding_handles"`
	Residencies        []ResidencyStats `json:"residencies,omitempty"`
}

// SnapshotResidency membangun satu laporan: RSS terukur (bila platform
// mendukung) dipisahkan dari accounting storage/residency. Residency yang
// diberikan disalin statistiknya; nil dilewati.
func SnapshotResidency(residencies ...*Residency) ResidencyReportSnapshot {
	stats := Stats()
	report := ResidencyReportSnapshot{
		MappedBytes:        stats.MappedBytes,
		OpenMappings:       stats.OpenMappings,
		OutstandingHandles: stats.OutstandingHandles,
	}
	if resident, err := ResidentBytes(); err == nil {
		report.ResidentBytes = resident
		report.ResidentAvailable = true
	}
	for _, residency := range residencies {
		if residency == nil {
			continue
		}
		report.Residencies = append(report.Residencies, residency.Stats())
	}
	return report
}
