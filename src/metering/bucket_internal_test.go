package metering

import (
	"testing"
	"time"
)

func TestBucketStartHandlesTimesOutsideUnixNanoRange(t *testing.T) {
	base := time.Date(1600, time.March, 3, 4, 30, 0, 0, time.UTC)
	start := bucketStart(base, time.Hour)
	want := time.Date(1600, time.March, 3, 4, 0, 0, 0, time.UTC)
	if !start.Equal(want) {
		t.Fatalf("bucketStart=%s, ingin %s", start, want)
	}
	if start.Location() != time.UTC {
		t.Fatalf("lokasi bucket=%s, ingin UTC", start.Location())
	}
}
