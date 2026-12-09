package observability_test

import (
	"testing"

	"github.com/adhitiad/gotorch/src/inspect"
	"github.com/adhitiad/gotorch/src/observability"
)

// TestNewCorrelationIDMatchesInspectContract memastikan correlation ID
// yang dihasilkan paket observability diterima validator inspect yang
// sudah menjadi kontrak log terstruktur yang berlaku.
func TestNewCorrelationIDMatchesInspectContract(t *testing.T) {
	id, err := observability.NewCorrelationID()
	if err != nil {
		t.Fatalf("NewCorrelationID: %v", err)
	}
	if len(id) != 32 {
		t.Fatalf("panjang=%d want 32 hex", len(id))
	}
	if err := inspect.ValidateCorrelationID(id); err != nil {
		t.Fatalf("inspect menolak correlation ID observability: %v", err)
	}
	second, err := observability.NewCorrelationID()
	if err != nil {
		t.Fatalf("NewCorrelationID kedua: %v", err)
	}
	if second == id {
		t.Fatal("correlation ID harus acak per pembuatan")
	}
}
