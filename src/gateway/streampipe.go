package gateway

import (
	"context"
	"sync"
)

// streamPipe adalah buffer terbatas antara produser (executor worker)
// dan relay (penulis SSE). Emit produser memblokir bila buffer penuh —
// itulah backpressure-nya: worker tidak dapat berlari lebih jauh dari
// konsumen yang lambat melebihi kapasitas buffer. Satu delta yang lebih
// besar dari kapasitas byte tetap lewat sendirian saat buffer kosong
// agar produser tidak deadlock pada delta tunggal raksasa; batas byte
// respons total tetap ditegakkan lapisan HTTP/router.
type streamPipe struct {
	mu       sync.Mutex
	notify   chan struct{}
	queue    []string
	bytes    int64
	maxItems int
	maxBytes int64
	closed   bool
}

func newStreamPipe(maxItems int, maxBytes int64) *streamPipe {
	if maxItems < 1 {
		maxItems = 1
	}
	return &streamPipe{
		notify:   make(chan struct{}),
		maxItems: maxItems,
		maxBytes: maxBytes,
	}
}

func (p *streamPipe) signalLocked() {
	close(p.notify)
	p.notify = make(chan struct{})
}

// emit mengantrikan satu delta, memblokir saat buffer penuh sampai ada
// ruang atau ctx batal.
func (p *streamPipe) emit(ctx context.Context, delta string) error {
	for {
		p.mu.Lock()
		full := len(p.queue) >= p.maxItems ||
			(p.maxBytes > 0 && len(p.queue) > 0 && p.bytes+int64(len(delta)) > p.maxBytes)
		if !full {
			p.queue = append(p.queue, delta)
			p.bytes += int64(len(delta))
			p.signalLocked()
			p.mu.Unlock()
			return nil
		}
		ch := p.notify
		p.mu.Unlock()
		select {
		case <-ch:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
}

// recv mengambil satu delta; ok=false berarti produser selesai dan
// buffer kosong, atau ctx batal.
func (p *streamPipe) recv(ctx context.Context) (string, bool) {
	for {
		p.mu.Lock()
		if len(p.queue) > 0 {
			delta := p.queue[0]
			p.queue[0] = ""
			p.queue = p.queue[1:]
			p.bytes -= int64(len(delta))
			p.signalLocked()
			p.mu.Unlock()
			return delta, true
		}
		if p.closed {
			p.mu.Unlock()
			return "", false
		}
		ch := p.notify
		p.mu.Unlock()
		select {
		case <-ch:
		case <-ctx.Done():
			return "", false
		}
	}
}

func (p *streamPipe) close() {
	p.mu.Lock()
	p.closed = true
	p.signalLocked()
	p.mu.Unlock()
}
