package storage

import (
	"context"
	"os"
	"path/filepath"
	"testing"
)

// TestSnapshotResidencySeparatesMeasuredAndEstimated memastikan laporan
// memisahkan kelompok terukur (RSS) dari accounting (mapped bytes/handle)
// dan melacak residency yang diberikan tanpa mencampur keduanya.
func TestSnapshotResidencySeparatesMeasuredAndEstimated(t *testing.T) {
	path := filepath.Join(t.TempDir(), "weights.bin")
	const size = 4096
	if err := os.WriteFile(path, make([]byte, size), 0o600); err != nil {
		t.Fatal(err)
	}
	baseline := Stats()
	residency, err := OpenResidency(context.Background(), path, true)
	if err != nil {
		t.Fatalf("OpenResidency: %v", err)
	}
	defer func() {
		if err := residency.Close(); err != nil {
			t.Fatalf("Residency.Close: %v", err)
		}
	}()
	report := SnapshotResidency(residency)

	// Kelompok estimated: accounting storage harus melihat mapping baru.
	if report.MappedBytes < baseline.MappedBytes {
		t.Fatalf("mapped bytes %d < baseline %d", report.MappedBytes, baseline.MappedBytes)
	}
	if report.OutstandingHandles <= baseline.OutstandingHandles {
		t.Fatalf("handles %d not above baseline %d", report.OutstandingHandles, baseline.OutstandingHandles)
	}
	if len(report.Residencies) != 1 || report.Residencies[0].Size != size {
		t.Fatalf("residencies = %+v, want one entry of %d bytes", report.Residencies, size)
	}
	// Kelompok measured: bila platform tidak mendukung, angka RSS harus nol
	// dan ditandai tidak tersedia (bukan diisi dengan estimasi).
	if !report.ResidentAvailable && report.ResidentBytes != 0 {
		t.Fatalf("resident bytes %d reported while unavailable", report.ResidentBytes)
	}
	if report.ResidentAvailable && report.ResidentBytes <= 0 {
		t.Fatalf("resident available but bytes = %d", report.ResidentBytes)
	}
}
