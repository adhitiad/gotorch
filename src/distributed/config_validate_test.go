package distributed

import (
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestGradientSyncConfigValidate(t *testing.T) {
	cases := []struct {
		name    string
		config  GradientSyncConfig
		wantErr bool
	}{
		{name: "zero value", config: GradientSyncConfig{}},
		{name: "positive post scale", config: GradientSyncConfig{PostScale: 0.5}},
		{name: "averaging", config: GradientSyncConfig{Averaging: true}},
		{name: "negative post scale", config: GradientSyncConfig{PostScale: -1}, wantErr: true},
		{name: "nan post scale", config: GradientSyncConfig{PostScale: math.NaN()}, wantErr: true},
		{name: "inf post scale", config: GradientSyncConfig{PostScale: math.Inf(1)}, wantErr: true},
	}
	for _, testCase := range cases {
		t.Run(testCase.name, func(t *testing.T) {
			err := testCase.config.Validate()
			if testCase.wantErr {
				if !errors.Is(err, errs.ErrInvalidArgument) {
					t.Fatalf("Validate() = %v, want ErrInvalidArgument", err)
				}
				return
			}
			if err != nil {
				t.Fatalf("Validate() = %v, want nil", err)
			}
		})
	}
}

func TestNetworkCollectiveConfigValidateDefaultsLimits(t *testing.T) {
	workers := []WorkerID{"w0", "w1"}
	cfg := NetworkCollectiveConfig{
		Self:      "w0",
		Rank:      0,
		WorldSize: 2,
		Workers:   workers,
		RunID:     "validate-default-limits",
		Epoch:     1,
		Transport: newLoopHub(workers, 1).transport("w0"),
	}
	if err := cfg.Validate(); err != nil {
		t.Fatalf("Validate() dengan Limits nol harus memakai default: %v", err)
	}
}

func TestNetworkCollectiveConfigValidateRejects(t *testing.T) {
	workers := []WorkerID{"w0", "w1"}
	valid := func() NetworkCollectiveConfig {
		return NetworkCollectiveConfig{
			Self:      "w0",
			Rank:      0,
			WorldSize: 2,
			Workers:   workers,
			RunID:     "validate-rejects",
			Epoch:     1,
			Limits:    DefaultResourceLimits(),
			Transport: newLoopHub(workers, 1).transport("w0"),
		}
	}
	cases := []struct {
		name   string
		mutate func(*NetworkCollectiveConfig)
	}{
		{name: "nil transport", mutate: func(c *NetworkCollectiveConfig) { c.Transport = nil }},
		{name: "empty run", mutate: func(c *NetworkCollectiveConfig) { c.RunID = "" }},
		{name: "zero world", mutate: func(c *NetworkCollectiveConfig) { c.WorldSize = 0 }},
		{name: "rank outside world", mutate: func(c *NetworkCollectiveConfig) { c.Rank = 2 }},
		{name: "worker count", mutate: func(c *NetworkCollectiveConfig) { c.Workers = workers[:1] }},
		{name: "self mismatch", mutate: func(c *NetworkCollectiveConfig) { c.Self = "w1" }},
		{name: "world limit", mutate: func(c *NetworkCollectiveConfig) { c.Limits.MaxWorldSize = 1 }},
	}
	for _, testCase := range cases {
		t.Run(testCase.name, func(t *testing.T) {
			cfg := valid()
			testCase.mutate(&cfg)
			if err := cfg.Validate(); !errors.Is(err, errs.ErrInvalidDistributedID) && !errors.Is(err, errs.ErrInvalidArgument) {
				t.Fatalf("Validate() = %v, want invalid argument atau invalid distributed ID", err)
			}
		})
	}
}

func TestTCPTransportConfigValidate(t *testing.T) {
	valid := TCPTransportConfig{Self: "w0", Listen: "127.0.0.1:0", AllowInsecure: true}
	if err := valid.Validate(); err != nil {
		t.Fatalf("Validate() konfigurasi valid: %v", err)
	}
	if err := (TCPTransportConfig{Self: "w0", Listen: "127.0.0.1:0"}).Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("plaintext tanpa AllowInsecure harus ditolak, got %v", err)
	}
	cases := []struct {
		name   string
		config TCPTransportConfig
	}{
		{name: "empty self", config: TCPTransportConfig{Listen: "127.0.0.1:0", AllowInsecure: true}},
		{name: "empty listen", config: TCPTransportConfig{Self: "w0", AllowInsecure: true}},
		{name: "negative inbound", config: TCPTransportConfig{Self: "w0", Listen: "127.0.0.1:0", AllowInsecure: true, MaxInboundConnections: -1}},
		{name: "invalid retry jitter", config: TCPTransportConfig{Self: "w0", Listen: "127.0.0.1:0", AllowInsecure: true, Retry: RetryPolicy{Jitter: 2}}},
		{name: "empty peer id", config: TCPTransportConfig{Self: "w0", Listen: "127.0.0.1:0", AllowInsecure: true, Peers: map[WorkerID]string{"": "127.0.0.1:1"}}},
	}
	for _, testCase := range cases {
		t.Run(testCase.name, func(t *testing.T) {
			if err := testCase.config.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
				t.Fatalf("Validate() = %v, want ErrInvalidArgument", err)
			}
		})
	}
}
