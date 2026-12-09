package observability

import (
	"context"
	"fmt"
	"io"
	"math"
	"slices"
	"sort"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/adhitiad/gotorch/src/errs"
)

// Exporter menerima snapshot metrik dari registry. Exporter bersifat
// opsional dan sepenuhnya milik aplikasi: core tidak pernah membuka
// jaringan, membaca environment, atau mewajibkan collector apa pun.
// Implementasi harus aman dipanggil konkuren bila exporter yang sama
// dipakai bersama, dan harus menghormati cancellation konteks.
type Exporter interface {
	Export(ctx context.Context, snap Snapshot) error
}

// ExporterFunc mengadaptasi fungsi menjadi Exporter.
type ExporterFunc func(ctx context.Context, snap Snapshot) error

// Export mengimplementasikan Exporter.
func (f ExporterFunc) Export(ctx context.Context, snap Snapshot) error {
	if f == nil {
		return nil
	}
	return f(ctx, snap)
}

// NopExporter membuang semua snapshot; berguna sebagai nilai eksplisit
// "tanpa exporter" pada komposisi aplikasi.
type NopExporter struct{}

// Export mengimplementasikan Exporter dengan no-op.
func (NopExporter) Export(context.Context, Snapshot) error { return nil }

// PrometheusExporter menulis snapshot sebagai teks eksposisi Prometheus
// ke Writer milik aplikasi. Writer adalah tujuan lokal yang dipilih
// pemanggil (file, buffer, atau transport di lapisan aplikasi); paket
// ini sendiri tidak melakukan I/O jaringan.
type PrometheusExporter struct {
	Writer io.Writer
}

// Export mengimplementasikan Exporter.
func (e PrometheusExporter) Export(ctx context.Context, snap Snapshot) error {
	if e.Writer == nil {
		return fmt.Errorf("%w: nil prometheus exporter writer", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	return WritePrometheusText(e.Writer, snap)
}

// WritePrometheusText menulis snapshot dalam format teks eksposisi
// Prometheus secara deterministik: HELP/TYPE sekali per keluarga metrik,
// label terurut nama, bucket histogram kumulatif termasuk +Inf, lalu
// _sum dan _count. Snapshot tidak valid ditolak sebelum penulisan apa
// pun ke w untuk series yang bersangkutan; kekosongan menghasilkan
// output kosong.
func WritePrometheusText(w io.Writer, snap Snapshot) error {
	if w == nil {
		return fmt.Errorf("%w: nil metrics writer", errs.ErrInvalidArgument)
	}
	if err := validateSnapshotForExport(snap); err != nil {
		return err
	}
	var b strings.Builder
	emittedHelp := make(map[string]struct{})
	for _, ms := range snap.Metrics {
		if _, done := emittedHelp[ms.Name]; !done {
			b.WriteString("# HELP ")
			b.WriteString(ms.Name)
			b.WriteByte(' ')
			b.WriteString(escapeHelp(ms.Description))
			b.WriteByte('\n')
			b.WriteString("# TYPE ")
			b.WriteString(ms.Name)
			b.WriteByte(' ')
			b.WriteString(string(ms.Kind))
			b.WriteByte('\n')
			emittedHelp[ms.Name] = struct{}{}
		}
		labels := formatLabels(ms.Labels, "")
		switch ms.Kind {
		case MetricKindHistogram:
			var cumulative uint64
			for i, bound := range ms.BucketBounds {
				cumulative += ms.BucketCounts[i]
				b.WriteString(ms.Name)
				b.WriteString("_bucket")
				b.WriteString(formatLabels(ms.Labels, strconv.FormatFloat(bound, 'g', -1, 64)))
				b.WriteByte(' ')
				b.WriteString(strconv.FormatUint(cumulative, 10))
				b.WriteByte('\n')
			}
			cumulative += ms.BucketCounts[len(ms.BucketBounds)]
			b.WriteString(ms.Name)
			b.WriteString("_bucket")
			b.WriteString(formatLabels(ms.Labels, "+Inf"))
			b.WriteByte(' ')
			b.WriteString(strconv.FormatUint(cumulative, 10))
			b.WriteByte('\n')
			b.WriteString(ms.Name)
			b.WriteString("_sum")
			b.WriteString(labels)
			b.WriteByte(' ')
			b.WriteString(strconv.FormatFloat(ms.Sum, 'g', -1, 64))
			b.WriteByte('\n')
			b.WriteString(ms.Name)
			b.WriteString("_count")
			b.WriteString(labels)
			b.WriteByte(' ')
			b.WriteString(strconv.FormatUint(ms.Count, 10))
			b.WriteByte('\n')
		default:
			b.WriteString(ms.Name)
			b.WriteString(labels)
			b.WriteByte(' ')
			b.WriteString(strconv.FormatFloat(ms.Value, 'g', -1, 64))
			b.WriteByte('\n')
		}
	}
	_, err := io.WriteString(w, b.String())
	return err
}

func validateSnapshotForExport(snap Snapshot) error {
	families := make(map[string]MetricSnapshot)
	for _, ms := range snap.Metrics {
		if !validPromName(ms.Name) || !ms.Kind.Valid() {
			return fmt.Errorf("%w: invalid metric snapshot series", errs.ErrInvalidArgument)
		}
		if first, seen := families[ms.Name]; seen {
			if first.Kind != ms.Kind {
				return fmt.Errorf("%w: metric family has inconsistent kinds", errs.ErrInvalidArgument)
			}
			if ms.Kind == MetricKindHistogram && !slices.Equal(first.BucketBounds, ms.BucketBounds) {
				return fmt.Errorf("%w: histogram family has inconsistent bucket bounds", errs.ErrInvalidArgument)
			}
		} else {
			families[ms.Name] = ms
		}
		for name, value := range ms.Labels {
			if !validPromName(name) || !utf8ValidLabelValue(value) {
				return fmt.Errorf("%w: invalid metric snapshot label", errs.ErrInvalidArgument)
			}
		}
		if hasUnescapedControl(ms.Description) {
			return fmt.Errorf("%w: invalid metric snapshot description", errs.ErrInvalidArgument)
		}
		if math.IsNaN(ms.Value) || math.IsInf(ms.Value, 0) || math.IsNaN(ms.Sum) || math.IsInf(ms.Sum, 0) {
			return fmt.Errorf("%w: invalid metric snapshot value", errs.ErrInvalidArgument)
		}
		if ms.Kind == MetricKindHistogram {
			if len(ms.BucketCounts) != len(ms.BucketBounds)+1 {
				return fmt.Errorf("%w: invalid histogram bucket counts", errs.ErrInvalidArgument)
			}
			for i, bound := range ms.BucketBounds {
				if math.IsNaN(bound) || math.IsInf(bound, 0) || bound < 0 {
					return fmt.Errorf("%w: invalid histogram bucket bound", errs.ErrInvalidArgument)
				}
				if i > 0 && bound <= ms.BucketBounds[i-1] {
					return fmt.Errorf("%w: histogram bucket bounds must strictly increase", errs.ErrInvalidArgument)
				}
			}
		}
	}
	return nil
}

func validPromName(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if !(c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' || c == '_' || c == ':') {
			return false
		}
	}
	return true
}

func utf8ValidLabelValue(s string) bool {
	// Newline dan quote dapat di-escape format teks; kontrol lain tidak.
	if !utf8.ValidString(s) {
		return false
	}
	for _, r := range s {
		if r < 0x20 && r != '\n' {
			return false
		}
		if r == 0x7f {
			return false
		}
	}
	return true
}

func hasUnescapedControl(s string) bool {
	for _, r := range s {
		if (r < 0x20 && r != '\n') || r == 0x7f {
			return true
		}
	}
	return false
}

// formatLabels merender {k="v",...} terurut nama. le kosong berarti
// tanpa label le khusus; le terisi menambah label le untuk bucket.
func formatLabels(labels map[string]string, le string) string {
	if len(labels) == 0 && le == "" {
		return ""
	}
	names := make([]string, 0, len(labels)+1)
	for name := range labels {
		names = append(names, name)
	}
	sort.Strings(names)
	var b strings.Builder
	b.WriteByte('{')
	first := true
	writePair := func(name, value string) {
		if !first {
			b.WriteString(",")
		}
		first = false
		b.WriteString(name)
		b.WriteString("=\"")
		b.WriteString(escapeLabelValue(value))
		b.WriteByte('"')
	}
	for _, name := range names {
		if le != "" && name == "le" {
			continue
		}
		writePair(name, labels[name])
	}
	if le != "" {
		writePair("le", le)
	}
	b.WriteByte('}')
	return b.String()
}

var (
	helpEscaper  = strings.NewReplacer("\\", "\\\\", "\n", "\\n")
	labelEscaper = strings.NewReplacer("\\", "\\\\", "\"", "\\\"", "\n", "\\n")
)

func escapeHelp(s string) string       { return helpEscaper.Replace(s) }
func escapeLabelValue(s string) string { return labelEscaper.Replace(s) }
