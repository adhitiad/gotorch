package inference

import (
	"bytes"
	"context"
	"io"
	"os"
	"runtime"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/interop"
)

// TestT18BoundedModelLifecycleLeak memastikan loop load/close model GGUF
// (bounded, bukan soak durasi panjang) tidak menumbuhkan goroutine secara
// jelas. Ini mencakup jalur loader/request lifecycle; bukan bukti FD/mapping
// soak jangka panjang.
func TestT18BoundedModelLifecycleLeak(t *testing.T) {
	data := buildT18GGUFWithTokenizer(t)
	tmpFile := writeTempGGUF(t, data)

	reader := io.NewSectionReader(bytes.NewReader(data), 0, int64(len(data)))
	file, err := interop.ParseGGUF(reader, interop.DefaultGGUFLimits())
	if err != nil {
		t.Fatalf("ParseGGUF: %v", err)
	}
	art := artifactFromGGUFFile(t, file)
	if err := file.Close(); err != nil {
		t.Fatalf("Close GGUF file: %v", err)
	}

	// Warm up.
	for i := 0; i < 3; i++ {
		m, err := LoadGGUFModelReadOnly(context.Background(), art.Clone(), tmpFile, interop.DefaultGGUFLimits(), LoadOptions{DType: "F32"}, true)
		if err != nil {
			t.Fatalf("warm load: %v", err)
		}
		if err := m.Close(context.Background()); err != nil {
			t.Fatalf("warm close: %v", err)
		}
	}

	runtime.GC()
	time.Sleep(50 * time.Millisecond)
	before := runtime.NumGoroutine()

	for i := 0; i < 20; i++ {
		m, err := LoadGGUFModelReadOnly(context.Background(), art.Clone(), tmpFile, interop.DefaultGGUFLimits(), LoadOptions{DType: "F32"}, i%2 == 0)
		if err != nil {
			t.Fatalf("load %d: %v", i, err)
		}
		if err := m.Close(context.Background()); err != nil {
			t.Fatalf("close %d: %v", i, err)
		}
	}

	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		runtime.GC()
		time.Sleep(20 * time.Millisecond)
		after := runtime.NumGoroutine()
		if after <= before+5 {
			return
		}
	}
	t.Fatalf("possible goroutine leak: before=%d after=%d", before, runtime.NumGoroutine())
}

// TestT18ModelLifecycleSoakOptIn menjalankan loop load/close lebih lama untuk
// observasi kebocoran goroutine/mapping/handle (P22-006/P22-007).
// Opt-in: set GOTORCH_SOAK_DURATION (mis. 30s, 2m). Tanpa env var, tes di-skip.
func TestT18ModelLifecycleSoakOptIn(t *testing.T) {
	durStr := os.Getenv("GOTORCH_SOAK_DURATION")
	if durStr == "" {
		t.Skip("opt-in: set GOTORCH_SOAK_DURATION (e.g. 30s, 2m)")
	}
	dur, err := time.ParseDuration(durStr)
	if err != nil || dur <= 0 {
		t.Fatalf("invalid GOTORCH_SOAK_DURATION %q: %v", durStr, err)
	}

	data := buildT18GGUFWithTokenizer(t)
	tmpFile := writeTempGGUF(t, data)
	reader := io.NewSectionReader(bytes.NewReader(data), 0, int64(len(data)))
	file, err := interop.ParseGGUF(reader, interop.DefaultGGUFLimits())
	if err != nil {
		t.Fatalf("ParseGGUF: %v", err)
	}
	art := artifactFromGGUFFile(t, file)
	if err := file.Close(); err != nil {
		t.Fatalf("Close GGUF file: %v", err)
	}

	runtime.GC()
	time.Sleep(50 * time.Millisecond)
	before := runtime.NumGoroutine()
	deadline := time.Now().Add(dur)
	iters := 0
	for time.Now().Before(deadline) {
		m, err := LoadGGUFModelReadOnly(context.Background(), art.Clone(), tmpFile, interop.DefaultGGUFLimits(), LoadOptions{DType: "F32"}, iters%2 == 0)
		if err != nil {
			t.Fatalf("load iter %d: %v", iters, err)
		}
		if err := m.Close(context.Background()); err != nil {
			t.Fatalf("close iter %d: %v", iters, err)
		}
		iters++
		if iters%50 == 0 {
			runtime.GC()
			after := runtime.NumGoroutine()
			if after > before+20 {
				t.Fatalf("possible goroutine leak after %d iters: before=%d after=%d", iters, before, after)
			}
		}
	}
	runtime.GC()
	time.Sleep(100 * time.Millisecond)
	after := runtime.NumGoroutine()
	t.Logf("soak ok: duration=%s iters=%d goroutines_before=%d goroutines_after=%d", dur, iters, before, after)
	if after > before+20 {
		t.Fatalf("possible goroutine leak: before=%d after=%d iters=%d", before, after, iters)
	}
}
