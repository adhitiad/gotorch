package polyglot_test

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/adapterproto"
)

func BenchmarkConformanceEchoLarge(b *testing.B) {
	worker := startConformanceWorker(b)
	client := conformanceClient(b, worker, "tensor.echo")
	payload := adapterproto.TensorPayload{
		Meta: adapterproto.TensorMeta{Shape: []int64{262144}, DType: "float32"},
		Data: make([]byte, 262144*4),
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := client.Call(context.Background(), "", "tensor.echo", []adapterproto.TensorPayload{payload}); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkConformanceHandshake(b *testing.B) {
	worker := startConformanceWorker(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		client := conformanceClient(b, worker, "tensor.echo")
		if err := client.Connect(context.Background()); err != nil {
			b.Fatal(err)
		}
		if err := client.Close(context.Background()); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkConformanceConcurrentEcho(b *testing.B) {
	worker := startConformanceWorker(b, func(opts *adapterproto.ServerOptions) {
		opts.Limits.MaxConcurrentCalls = 64
	})
	client := conformanceClient(b, worker, "tensor.echo", func(opts *adapterproto.ClientOptions) {
		opts.Limits.MaxPendingCalls = 256
	})
	payload := adapterproto.TensorPayload{
		Meta: adapterproto.TensorMeta{Shape: []int64{3}, DType: "float32"},
		Data: make([]byte, 12),
	}
	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		for pb.Next() {
			if _, err := client.Call(context.Background(), "", "tensor.echo", []adapterproto.TensorPayload{payload}); err != nil {
				b.Error(err)
				return
			}
		}
	})
}
