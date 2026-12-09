package metering

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

// Exporter menerima snapshot event yang dipertahankan collector
// untuk diteruskan aplikasi ke tujuan pilihannya (file append,
// antrean internal, atau sistem metering eksternal). Paket ini
// tidak mengenal payment processor atau vendor billing mana pun.
type Exporter interface {
	Export(ctx context.Context, events []Event) error
}

// ExporterFunc menyesuaikan fungsi biasa menjadi Exporter.
type ExporterFunc func(ctx context.Context, events []Event) error

// Export memanggil fungsi; fungsi nil menghasilkan error.
func (f ExporterFunc) Export(ctx context.Context, events []Event) error {
	if f == nil {
		return fmt.Errorf("%w: metering exporter function is required", errs.ErrInvalidArgument)
	}
	return f(ctx, events)
}

// NopExporter membuang semua event.
type NopExporter struct{}

// Export selalu berhasil tanpa melakukan apa pun.
func (NopExporter) Export(context.Context, []Event) error { return nil }

// JSONLinesExporter menulis event sebagai JSON Lines ke writer
// milik aplikasi. Writer tidak ditutup oleh exporter.
type JSONLinesExporter struct {
	mu sync.Mutex
	w  io.Writer
}

// NewJSONLinesExporter membuat exporter ke writer non-nil.
func NewJSONLinesExporter(w io.Writer) (*JSONLinesExporter, error) {
	if w == nil {
		return nil, fmt.Errorf("%w: metering export writer is required", errs.ErrInvalidArgument)
	}
	return &JSONLinesExporter{w: w}, nil
}

// Export menulis satu event per baris JSON secara berurutan.
func (e *JSONLinesExporter) Export(ctx context.Context, events []Event) error {
	if ctx == nil {
		return fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return fmt.Errorf("usage export: %w", err)
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	encoder := json.NewEncoder(e.w)
	for i := range events {
		if err := ctx.Err(); err != nil {
			return fmt.Errorf("usage export: %w", err)
		}
		if err := encoder.Encode(events[i]); err != nil {
			return fmt.Errorf("usage export encode: %w", err)
		}
	}
	return nil
}

// Export mengirim snapshot event yang dipertahankan collector ke
// exporter. Snapshot adalah salinan; exporter bebas menyimpannya.
func (c *Collector) Export(ctx context.Context, exporter Exporter) error {
	if ctx == nil {
		return fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if exporter == nil {
		return fmt.Errorf("%w: metering exporter is required", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return fmt.Errorf("usage export: %w", err)
	}
	return exporter.Export(ctx, c.Events())
}

// WriteAggregatesJSONL menulis agregat aktif sebagai JSON Lines
// dalam urutan deterministik yang sama dengan Aggregates.
func (c *Collector) WriteAggregatesJSONL(ctx context.Context, w io.Writer) error {
	if ctx == nil {
		return fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if w == nil {
		return fmt.Errorf("%w: metering export writer is required", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return fmt.Errorf("usage export: %w", err)
	}
	encoder := json.NewEncoder(w)
	for _, agg := range c.Aggregates() {
		if err := ctx.Err(); err != nil {
			return fmt.Errorf("usage export: %w", err)
		}
		if err := encoder.Encode(agg); err != nil {
			return fmt.Errorf("usage aggregate encode: %w", err)
		}
	}
	return nil
}
