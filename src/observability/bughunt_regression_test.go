package observability_test

import (
	"context"
	"sync"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/observability"
)

// Close kedua/konkuren harus menghormati ctx-nya sendiri, bukan
// terblokir mengikuti Close pertama yang ctx-nya tidak habis.
func TestBughuntAsyncSinkConcurrentCloseHonoursContext(t *testing.T) {
	release := make(chan struct{})
	defer close(release)
	entered := make(chan struct{})
	var once sync.Once
	sink, err := observability.NewAsyncSink(
		observability.LogSinkFunc(func(observability.LogRecord) error {
			once.Do(func() { close(entered) })
			<-release
			return nil
		}),
		observability.AsyncSinkConfig{Capacity: 4},
	)
	if err != nil {
		t.Fatal(err)
	}
	record := observability.LogRecord{Time: time.Now(), Level: observability.LevelInfo, Message: "bughunt"}
	if err := sink.Emit(record); err != nil {
		t.Fatal(err)
	}
	// Pastikan worker benar-benar berada di dalam Emit sink berikut.
	select {
	case <-entered:
	case <-time.After(2 * time.Second):
		t.Fatal("worker tidak pernah masuk Emit")
	}

	firstDone := make(chan error, 1)
	go func() { firstDone <- sink.Close(context.Background()) }()
	// Beri waktu Close pertama masuk ke Once.
	time.Sleep(100 * time.Millisecond)

	secondCtx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel()
	secondDone := make(chan error, 1)
	go func() { secondDone <- sink.Close(secondCtx) }()
	select {
	case <-secondDone:
		// Diharapkan: kembali dengan error ctx-nya sendiri.
	case <-time.After(2 * time.Second):
		t.Fatal("Close kedua tidak kembali sesudah ctx-nya habis")
	}
}
