package metering_test

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/adhitiad/gotorch/src/metering"
)

// FuzzEventJSON memastikan JSON event arbitrary tidak pernah
// membuat Collector panic dan event yang lolos validasi selalu
// dapat dicatat dan diagregasi.
func FuzzEventJSON(f *testing.F) {
	seed, err := json.Marshal(validEvent())
	if err != nil {
		f.Fatalf("marshal seed: %v", err)
	}
	f.Add(seed)
	f.Add([]byte(`{"schema_version":1,"event_id":"x","tenant_id":"t","kind":"input_tokens","value":1,"unit":"tokens","provenance":"measured","source":"s","interval_start":"2026-01-01T00:00:00Z","interval_end":"2026-01-01T00:00:01Z","occurred_at":"2026-01-01T00:00:01Z"}`))
	f.Add([]byte(`not json`))
	f.Add([]byte(`{}`))

	f.Fuzz(func(t *testing.T, data []byte) {
		var ev metering.Event
		if err := json.Unmarshal(data, &ev); err != nil {
			return
		}
		if err := ev.Validate(); err != nil {
			return
		}
		collector, err := metering.NewCollector(metering.Config{})
		if err != nil {
			t.Fatalf("NewCollector: %v", err)
		}
		if _, err := collector.Record(context.Background(), ev); err != nil {
			t.Fatalf("event valid harus dapat dicatat: %v", err)
		}
		_ = collector.Aggregates()
		_ = collector.Events()
	})
}
