package observability

import (
	"context"
	"fmt"
	"io"
	"runtime"
	"runtime/pprof"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// MaxCPUProfileSeconds adalah batas atas durasi satu profil CPU yang
// boleh ditangkap melalui API ini. Profil adalah operasi mahal: hanya
// boleh dipanggil dari permukaan yang terautentikasi dan opt-in.
const MaxCPUProfileSeconds = 30

// ProfileKind adalah jenis profil runtime yang didukung.
type ProfileKind string

const (
	ProfileKindCPU       ProfileKind = "cpu"
	ProfileKindHeap      ProfileKind = "heap"
	ProfileKindGoroutine ProfileKind = "goroutine"
)

func (k ProfileKind) Valid() bool {
	switch k {
	case ProfileKindCPU, ProfileKindHeap, ProfileKindGoroutine:
		return true
	default:
		return false
	}
}

func (k ProfileKind) String() string {
	if k.Valid() {
		return string(k)
	}
	return "unknown"
}

// CaptureProfile menulis satu profil runtime ke w. CPU profile berjalan
// selama cpuSeconds detik (1..MaxCPUProfileSeconds) atau sampai ctx
// selesai; heap profile memicu GC lalu menulis heap; goroutine profile
// menulis stack seluruh goroutine (debug=1). ctx nil atau w nil ditolak.
// CPU profile selalu dihentikan sebelum fungsi kembali, termasuk saat
// ctx batal di tengah jalan.
func CaptureProfile(ctx context.Context, kind ProfileKind, cpuSeconds int, w io.Writer) error {
	if ctx == nil {
		return fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if w == nil {
		return fmt.Errorf("%w: nil profile writer", errs.ErrInvalidArgument)
	}
	if !kind.Valid() {
		return fmt.Errorf("%w: unknown profile kind", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	switch kind {
	case ProfileKindCPU:
		if cpuSeconds < 1 || cpuSeconds > MaxCPUProfileSeconds {
			return fmt.Errorf("%w: cpu profile seconds must be between 1 and %d", errs.ErrInvalidArgument, MaxCPUProfileSeconds)
		}
		if err := pprof.StartCPUProfile(w); err != nil {
			return fmt.Errorf("start cpu profile: %w", err)
		}
		defer pprof.StopCPUProfile()
		timer := time.NewTimer(time.Duration(cpuSeconds) * time.Second)
		defer timer.Stop()
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-timer.C:
			return nil
		}
	case ProfileKindHeap:
		runtime.GC()
		if err := pprof.WriteHeapProfile(w); err != nil {
			return fmt.Errorf("write heap profile: %w", err)
		}
		return nil
	default: // ProfileKindGoroutine
		profile := pprof.Lookup("goroutine")
		if profile == nil {
			return fmt.Errorf("%w: goroutine profile unavailable", errs.ErrUnsupportedOperation)
		}
		if err := profile.WriteTo(w, 1); err != nil {
			return fmt.Errorf("write goroutine profile: %w", err)
		}
		return nil
	}
}
