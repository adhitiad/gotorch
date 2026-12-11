# `metering` package

> Status: `Experimental` · Import: `github.com/adhitiad/gotorch/src/metering`

## Summary

The metering package records versioned usage events for tokens, model time, requests, storage, and selected resource measurements. Every event carries its provenance (measured, estimated, or derived), its source, and its measurement interval. The collector deduplicates deliveries idempotently and maintains bounded aggregates separated by provenance.

## Usage

```go
package main

import (
	"context"
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/metering"
)

func main() {
	collector, err := metering.NewCollector(metering.Config{})
	if err != nil {
		panic(err)
	}
	start := time.Unix(3600, 0).UTC()
	_, err = collector.Record(context.Background(), metering.Event{
		SchemaVersion: metering.CurrentSchemaVersion,
		EventID:       "evt-1",
		TenantID:      "tenant-a",
		Kind:          metering.KindInputTokens,
		Value:         100,
		Unit:          metering.UnitTokens,
		Provenance:    metering.ProvenanceMeasured,
		Source:        "gateway.router",
		IntervalStart: start,
		IntervalEnd:   start.Add(time.Second),
		OccurredAt:    start.Add(time.Second),
	})
	if err != nil {
		panic(err)
	}
	fmt.Println(collector.Aggregates()[0].Total) // 100
}
```

## Contracts

- Schema versions other than the current one are rejected. Each kind has one fixed unit; mismatched units and negative values are rejected.
- Delivery is idempotent per (tenant, event ID): an identical replay is reported as a duplicate and never counted twice, while the same ID with different content is rejected as a conflict.
- Aggregates are keyed by tenant, kind, provenance, source, model, and time bucket, so measured, estimated, and derived values never merge into one total.
- Retained events and aggregates are bounded. Eviction is FIFO and counted in `Stats`; producers that need a wider deduplication window must export or retain IDs longer.
- Export uses application-owned destinations only: an `Exporter` interface, a JSON Lines exporter to an `io.Writer`, and direct JSONL writing of aggregates. No payment processor or billing vendor is involved.

## Limitations

- Experimental: gateway, inference, and quota producers are not wired yet; this package provides the event contract, collector, and exporters.
- State is in-memory and bounded. Durable storage and delivery guarantees across processes belong to the application through its exporter.

## See also

- [`identity` package](identity.md) · [`quota` package](quota.md) · [`observability` package](observability.md)
