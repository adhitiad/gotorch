package metering_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"sync"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/metering"
)

func mustCollector(t *testing.T, cfg metering.Config) *metering.Collector {
	t.Helper()
	c, err := metering.NewCollector(cfg)
	if err != nil {
		t.Fatalf("NewCollector: %v", err)
	}
	return c
}

func record(t *testing.T, c *metering.Collector, ev metering.Event) metering.RecordResult {
	t.Helper()
	res, err := c.Record(context.Background(), ev)
	if err != nil {
		t.Fatalf("Record %s: %v", ev.EventID, err)
	}
	return res
}

func findAggregate(c *metering.Collector, kind metering.Kind, prov metering.Provenance) *metering.Aggregate {
	for _, agg := range c.Aggregates() {
		agg := agg
		if agg.Kind == kind && agg.Provenance == prov {
			return &agg
		}
	}
	return nil
}

func TestRecordAggregatesSeparateProvenance(t *testing.T) {
	c := mustCollector(t, metering.Config{})
	measured := validEvent()
	record(t, c, measured)

	estimated := validEvent()
	estimated.EventID = "evt-2"
	estimated.Provenance = metering.ProvenanceEstimated
	estimated.Value = 50
	record(t, c, estimated)

	out := validEvent()
	out.EventID = "evt-3"
	out.Kind = metering.KindOutputTokens
	out.Value = 30
	record(t, c, out)

	if agg := findAggregate(c, metering.KindInputTokens, metering.ProvenanceMeasured); agg == nil || agg.Total != 100 || agg.Count != 1 {
		t.Fatalf("agregat measured salah: %+v", agg)
	}
	if agg := findAggregate(c, metering.KindInputTokens, metering.ProvenanceEstimated); agg == nil || agg.Total != 50 {
		t.Fatalf("agregat estimated tidak boleh tercampur measured: %+v", agg)
	}
	if agg := findAggregate(c, metering.KindOutputTokens, metering.ProvenanceMeasured); agg == nil || agg.Total != 30 {
		t.Fatalf("agregat output salah: %+v", agg)
	}
	if agg := findAggregate(c, metering.KindInputTokens, metering.ProvenanceMeasured); agg.Unit != metering.UnitTokens {
		t.Fatalf("unit agregat salah: %+v", agg)
	}
}

func TestDuplicateReplayDoesNotDoubleCount(t *testing.T) {
	c := mustCollector(t, metering.Config{})
	ev := validEvent()
	record(t, c, ev)
	res := record(t, c, ev)
	if !res.Duplicate {
		t.Fatal("replay identik harus Duplicate=true")
	}
	agg := findAggregate(c, metering.KindInputTokens, metering.ProvenanceMeasured)
	if agg.Total != 100 || agg.Count != 1 {
		t.Fatalf("replay tidak boleh menghitung ulang: %+v", agg)
	}
	stats := c.Stats()
	if stats.Recorded != 1 || stats.Duplicates != 1 {
		t.Fatalf("stats salah: %+v", stats)
	}
}

func TestConflictingReplayRejected(t *testing.T) {
	c := mustCollector(t, metering.Config{})
	record(t, c, validEvent())
	conflict := validEvent()
	conflict.Value = 999
	_, err := c.Record(context.Background(), conflict)
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("err=%v, ingin ErrInvalidArgument untuk konflik ID", err)
	}
	if agg := findAggregate(c, metering.KindInputTokens, metering.ProvenanceMeasured); agg.Total != 100 {
		t.Fatalf("konflik tidak boleh mengubah total: %+v", agg)
	}
	if c.Stats().Conflicts != 1 {
		t.Fatalf("conflicts harus 1: %+v", c.Stats())
	}
}

func TestBucketSeparation(t *testing.T) {
	c := mustCollector(t, metering.Config{Bucket: time.Hour})
	first := validEvent()
	record(t, c, first)
	second := validEvent()
	second.EventID = "evt-next-hour"
	second.IntervalStart = baseTime.Add(time.Hour)
	second.IntervalEnd = second.IntervalStart.Add(time.Second)
	second.OccurredAt = second.IntervalEnd
	record(t, c, second)

	var buckets int
	for _, agg := range c.Aggregates() {
		if agg.Kind == metering.KindInputTokens {
			buckets++
			if agg.Total != 100 {
				t.Fatalf("tiap bucket harus 100: %+v", agg)
			}
		}
	}
	if buckets != 2 {
		t.Fatalf("harus ada 2 bucket berbeda, dapat %d", buckets)
	}
}

func TestBoundedEventRetention(t *testing.T) {
	c := mustCollector(t, metering.Config{MaxTrackedEvents: 2})
	for i, id := range []string{"e1", "e2", "e3"} {
		ev := validEvent()
		ev.EventID = id
		ev.Value = int64(i + 1)
		record(t, c, ev)
	}
	if c.Stats().TrackedEvents != 2 {
		t.Fatalf("retensi harus terbatas 2: %+v", c.Stats())
	}
	// e1 sudah digusur dari dedup; replay tetap masuk agregat
	// (batas retensi didokumentasikan), tetapi event terbaru tetap dedup.
	replay := validEvent()
	replay.Value = 1
	res := record(t, c, replay)
	if res.Duplicate {
		t.Fatal("event yang sudah digusur tidak boleh lagi terdeteksi duplikat")
	}
	agg := findAggregate(c, metering.KindInputTokens, metering.ProvenanceMeasured)
	if agg.Total != 1+2+3+1 {
		t.Fatalf("total sesudah replay event tergusur salah: %+v", agg)
	}
}

func TestBoundedAggregatesEvictOldest(t *testing.T) {
	c := mustCollector(t, metering.Config{Bucket: time.Hour, MaxAggregates: 2})
	for i := 0; i < 3; i++ {
		ev := validEvent()
		ev.EventID = "b" + string(rune('1'+i))
		ev.IntervalStart = baseTime.Add(time.Duration(i) * time.Hour)
		ev.IntervalEnd = ev.IntervalStart.Add(time.Second)
		ev.OccurredAt = ev.IntervalEnd
		record(t, c, ev)
	}
	stats := c.Stats()
	if stats.Aggregates != 2 || stats.EvictedAggregates != 1 {
		t.Fatalf("agregat harus terbatas dengan 1 penggusuran: %+v", stats)
	}
}

func TestCancelledContextRecordsNothing(t *testing.T) {
	c := mustCollector(t, metering.Config{})
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := c.Record(ctx, validEvent()); !errors.Is(err, context.Canceled) {
		t.Fatalf("err=%v, ingin context.Canceled", err)
	}
	if c.Stats().Recorded != 0 {
		t.Fatal("tidak boleh ada record dari konteks batal")
	}
}

func TestExportJSONLines(t *testing.T) {
	c := mustCollector(t, metering.Config{})
	record(t, c, validEvent())

	var buf bytes.Buffer
	exporter, err := metering.NewJSONLinesExporter(&buf)
	if err != nil {
		t.Fatalf("NewJSONLinesExporter: %v", err)
	}
	if err := c.Export(context.Background(), exporter); err != nil {
		t.Fatalf("Export: %v", err)
	}
	var decoded metering.Event
	if err := json.Unmarshal(bytes.TrimSpace(buf.Bytes()), &decoded); err != nil {
		t.Fatalf("output bukan JSON event valid: %v", err)
	}
	if decoded.EventID != "evt-1" || decoded.Value != 100 || decoded.TenantID != "tenant-a" {
		t.Fatalf("event hasil ekspor salah: %+v", decoded)
	}

	var aggBuf bytes.Buffer
	if err := c.WriteAggregatesJSONL(context.Background(), &aggBuf); err != nil {
		t.Fatalf("WriteAggregatesJSONL: %v", err)
	}
	var agg metering.Aggregate
	if err := json.Unmarshal(bytes.TrimSpace(aggBuf.Bytes()), &agg); err != nil {
		t.Fatalf("output bukan JSON agregat valid: %v", err)
	}
	if agg.Total != 100 || agg.Provenance != metering.ProvenanceMeasured {
		t.Fatalf("agregat ekspor salah: %+v", agg)
	}
}

func TestConcurrentDuplicateDeliveryCountsOnce(t *testing.T) {
	c := mustCollector(t, metering.Config{})
	ev := validEvent()
	var wg sync.WaitGroup
	for i := 0; i < 16; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, _ = c.Record(context.Background(), ev)
		}()
	}
	wg.Wait()
	agg := findAggregate(c, metering.KindInputTokens, metering.ProvenanceMeasured)
	if agg == nil || agg.Total != 100 || agg.Count != 1 {
		t.Fatalf("pengiriman konkuren event sama harus terhitung sekali: %+v", agg)
	}
	stats := c.Stats()
	if stats.Recorded != 1 || stats.Duplicates != 15 {
		t.Fatalf("stats konkuren salah: %+v", stats)
	}
}

func TestForgetTenantOffboarding(t *testing.T) {
	c := mustCollector(t, metering.Config{})
	record(t, c, validEvent())
	other := validEvent()
	other.EventID = "evt-b"
	other.TenantID = "tenant-b"
	record(t, c, other)

	eventsRemoved, aggregatesRemoved := c.ForgetTenant("tenant-a")
	if eventsRemoved != 1 || aggregatesRemoved != 1 {
		t.Fatalf("removed events=%d aggregates=%d, ingin 1/1", eventsRemoved, aggregatesRemoved)
	}
	for _, agg := range c.Aggregates() {
		if agg.TenantID == "tenant-a" {
			t.Fatalf("agregat tenant-a harus hilang: %+v", agg)
		}
	}
	for _, ev := range c.Events() {
		if ev.TenantID == "tenant-a" {
			t.Fatalf("event tenant-a harus hilang: %+v", ev)
		}
	}
	if got := c.Stats().TrackedEvents; got != 1 {
		t.Fatalf("tracked sesudah lupa harus 1 (tenant-b), dapat %d", got)
	}
}
