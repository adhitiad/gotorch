package fleet_test

import (
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/fleet"
)

func TestBootstrapConfigParse(t *testing.T) {
	config := validBootstrapConfig()
	config.EnrollmentEndpoint = "https://controller.example/enroll"
	raw, err := json.Marshal(config)
	if err != nil {
		t.Fatal(err)
	}
	parsed, err := fleet.ParseBootstrapConfig(raw)
	if err != nil {
		t.Fatal(err)
	}
	if parsed != config {
		t.Fatalf("roundtrip berubah: %+v vs %+v", parsed, config)
	}
	if _, err := fleet.ParseBootstrapConfig([]byte(`{"schema_version":1,"unknown":true}`)); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("field tak dikenal: err = %v", err)
	}
	trailing := append(append([]byte{}, raw...), []byte(` {}`)...)
	if _, err := fleet.ParseBootstrapConfig(trailing); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("data sisa: err = %v", err)
	}
	oversize := []byte(strings.Repeat("x", 9000))
	if _, err := fleet.ParseBootstrapConfig(oversize); !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("oversize: err = %v", err)
	}
	bad := config
	bad.EnrollmentEndpoint = "https://user:pass@controller.example/enroll"
	if err := bad.Validate(); err == nil {
		t.Fatal("endpoint dengan kredensial tertanam harus ditolak")
	}
	bad = config
	bad.TrustDomain = "PROD.Example"
	if err := bad.Validate(); err == nil {
		t.Fatal("trust domain uppercase harus ditolak")
	}
}

func FuzzParseBootstrapConfig(f *testing.F) {
	seed, err := json.Marshal(validBootstrapConfig())
	if err != nil {
		f.Fatal(err)
	}
	f.Add(seed)
	f.Add([]byte(`{}`))
	f.Fuzz(func(t *testing.T, data []byte) {
		config, err := fleet.ParseBootstrapConfig(data)
		if err != nil {
			return
		}
		if err := config.Validate(); err != nil {
			t.Fatalf("config hasil parse lolos tetapi tidak valid: %v", err)
		}
	})
}
