package audit_test

import (
	"bytes"
	"context"
	"encoding/json"
	"testing"

	"github.com/adhitiad/gotorch/src/audit"
)

// FuzzAuditRecordJSON memastikan record arbitrary yang lolos
// validasi selalu dapat di-append, diverifikasi rantainya, dan
// diekspor tanpa panic.
func FuzzAuditRecordJSON(f *testing.F) {
	seed, err := json.Marshal(sampleRecord("seed-1"))
	if err != nil {
		f.Fatalf("marshal seed: %v", err)
	}
	f.Add(seed)
	f.Add([]byte(`{"event_id":"x","category":"quota","action":"quota:exceeded","outcome":"denied"}`))
	f.Add([]byte(`not json`))
	f.Add([]byte(`{}`))

	f.Fuzz(func(t *testing.T, data []byte) {
		var rec audit.Record
		if err := json.Unmarshal(data, &rec); err != nil {
			return
		}
		if err := rec.Validate(); err != nil {
			return
		}
		store, err := audit.NewStore(audit.Config{MaxEvents: 4})
		if err != nil {
			t.Fatalf("NewStore: %v", err)
		}
		ctx := context.Background()
		if _, _, err := store.Append(ctx, rec); err != nil {
			t.Fatalf("record valid harus dapat di-append: %v", err)
		}
		if err := store.Verify(ctx); err != nil {
			t.Fatalf("rantai hasil append harus terverifikasi: %v", err)
		}
		var buf bytes.Buffer
		if err := store.Export(ctx, &buf); err != nil {
			t.Fatalf("Export: %v", err)
		}
	})
}
