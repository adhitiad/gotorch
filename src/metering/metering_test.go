package metering_test

import (
	"fmt"
	"os"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/identity"
	"github.com/adhitiad/gotorch/src/machine"
	"github.com/adhitiad/gotorch/src/metering"
)

func TestMain(m *testing.M) {
	if err := machine.Check(); err != nil {
		fmt.Fprintln(os.Stderr, "machine check failed:", err)
		os.Exit(1)
	}
	os.Exit(m.Run())
}

var baseTime = time.Unix(3600, 0).UTC()

func validEvent() metering.Event {
	return metering.Event{
		SchemaVersion: metering.CurrentSchemaVersion,
		EventID:       "evt-1",
		TenantID:      "tenant-a",
		Kind:          metering.KindInputTokens,
		Value:         100,
		Unit:          metering.UnitTokens,
		Provenance:    metering.ProvenanceMeasured,
		Source:        "gateway.router",
		IntervalStart: baseTime,
		IntervalEnd:   baseTime.Add(time.Second),
		OccurredAt:    baseTime.Add(time.Second),
	}
}

func TestKindUnits(t *testing.T) {
	for _, kind := range metering.AllKinds() {
		unit, ok := kind.Unit()
		if !ok || unit == "" {
			t.Fatalf("kind %q tanpa unit", kind)
		}
		if err := kind.Validate(); err != nil {
			t.Fatalf("kind %q tidak valid: %v", kind, err)
		}
	}
	if _, ok := metering.Kind("bogus").Unit(); ok {
		t.Fatal("kind bogus tidak boleh punya unit")
	}
}

func TestEventValidate(t *testing.T) {
	if err := validEvent().Validate(); err != nil {
		t.Fatalf("event valid ditolak: %v", err)
	}
	cases := map[string]func(*metering.Event){
		"schema versi lain":   func(e *metering.Event) { e.SchemaVersion = 2 },
		"schema nol":          func(e *metering.Event) { e.SchemaVersion = 0 },
		"event ID kosong":     func(e *metering.Event) { e.EventID = "" },
		"tenant kosong":       func(e *metering.Event) { e.TenantID = "" },
		"kind tidak dikenal":  func(e *metering.Event) { e.Kind = "nope" },
		"unit tidak cocok":    func(e *metering.Event) { e.Unit = metering.UnitBytes },
		"value negatif":       func(e *metering.Event) { e.Value = -1 },
		"provenance tidak k":  func(e *metering.Event) { e.Provenance = "exact-ish" },
		"source huruf besar":  func(e *metering.Event) { e.Source = "Gateway.Router" },
		"source berisi spasi": func(e *metering.Event) { e.Source = "gateway router" },
		"interval terbalik": func(e *metering.Event) {
			e.IntervalStart, e.IntervalEnd = e.IntervalEnd, e.IntervalStart
		},
		"occurred kosong":     func(e *metering.Event) { e.OccurredAt = time.Time{} },
		"atribut kontrol":     func(e *metering.Event) { e.Attributes = map[string]string{"x": "a\x00b"} },
		"principal tak valid": func(e *metering.Event) { e.PrincipalID = " p" },
	}
	for name, mutate := range cases {
		t.Run(name, func(t *testing.T) {
			ev := validEvent()
			mutate(&ev)
			if err := ev.Validate(); err == nil {
				t.Fatal("event cacat harus ditolak")
			}
		})
	}
}

func TestEventCloneDeepCopiesAttributes(t *testing.T) {
	ev := validEvent()
	ev.Attributes = map[string]string{"model": "m1"}
	clone := ev.Clone()
	clone.Attributes["model"] = "m2"
	if ev.Attributes["model"] != "m1" {
		t.Fatal("Clone harus memakai salinan atribut")
	}
	if identity.TenantID("tenant-a") == "" {
		t.Fatal("sanity")
	}
}
