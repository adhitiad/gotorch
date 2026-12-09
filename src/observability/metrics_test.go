package observability

import (
	"errors"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestMetricDefinitionValidate(t *testing.T) {
	good := MetricDefinition{
		Name:        "gotorch_test_total",
		Kind:        MetricKindCounter,
		Description: "Test counter.",
		Unit:        "requests",
		Labels:      []LabelSpec{{Name: "outcome", Values: []string{"success", "error"}}},
	}
	if err := good.Validate(); err != nil {
		t.Fatalf("definisi valid ditolak: %v", err)
	}
	bads := map[string]MetricDefinition{
		"tanpa prefix":           {Name: "test_total", Kind: MetricKindCounter, Description: "x."},
		"jenis asing":            {Name: "gotorch_test_total", Kind: MetricKind("summary"), Description: "x."},
		"deskripsi kosong":       {Name: "gotorch_test_total", Kind: MetricKindCounter},
		"label tenant":           {Name: "gotorch_test_total", Kind: MetricKindCounter, Description: "x.", Labels: []LabelSpec{{Name: "tenant_id", Values: []string{"a"}}}},
		"label request":          {Name: "gotorch_test_total", Kind: MetricKindCounter, Description: "x.", Labels: []LabelSpec{{Name: "request_id", Values: []string{"a"}}}},
		"label prompt":           {Name: "gotorch_test_total", Kind: MetricKindCounter, Description: "x.", Labels: []LabelSpec{{Name: "prompt", Values: []string{"a"}}}},
		"label duplikat":         {Name: "gotorch_test_total", Kind: MetricKindCounter, Description: "x.", Labels: []LabelSpec{{Name: "outcome", Values: []string{"a"}}, {Name: "outcome", Values: []string{"b"}}}},
		"nilai spasi":            {Name: "gotorch_test_total", Kind: MetricKindCounter, Description: "x.", Labels: []LabelSpec{{Name: "outcome", Values: []string{"a b"}}}},
		"nilai slash":            {Name: "gotorch_test_total", Kind: MetricKindCounter, Description: "x.", Labels: []LabelSpec{{Name: "outcome", Values: []string{"a/b"}}}},
		"nilai duplikat":         {Name: "gotorch_test_total", Kind: MetricKindCounter, Description: "x.", Labels: []LabelSpec{{Name: "outcome", Values: []string{"a", "a"}}}},
		"label tanpa nilai":      {Name: "gotorch_test_total", Kind: MetricKindCounter, Description: "x.", Labels: []LabelSpec{{Name: "outcome"}}},
		"bucket di counter":      {Name: "gotorch_test_total", Kind: MetricKindCounter, Description: "x.", Buckets: []float64{1}},
		"histogram tanpa bucket": {Name: "gotorch_test_seconds", Kind: MetricKindHistogram, Description: "x."},
		"bucket tak naik":        {Name: "gotorch_test_seconds", Kind: MetricKindHistogram, Description: "x.", Buckets: []float64{1, 1}},
		"bucket negatif":         {Name: "gotorch_test_seconds", Kind: MetricKindHistogram, Description: "x.", Buckets: []float64{-1, 1}},
	}
	for name, def := range bads {
		if err := def.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("%s: err=%v want ErrInvalidArgument", name, err)
		}
	}
}

func TestDefaultDefinitionsCoverDomains(t *testing.T) {
	defs := DefaultDefinitions()
	if len(defs) == 0 {
		t.Fatal("katalog default kosong")
	}
	seen := make(map[string]struct{})
	kinds := map[MetricKind]bool{}
	for _, def := range defs {
		if err := def.Validate(); err != nil {
			t.Fatalf("definisi default %s tidak valid: %v", def.Name, err)
		}
		if _, dup := seen[def.Name]; dup {
			t.Fatalf("nama default duplikat: %s", def.Name)
		}
		seen[def.Name] = struct{}{}
		kinds[def.Kind] = true
	}
	for _, kind := range []MetricKind{MetricKindCounter, MetricKindGauge, MetricKindHistogram} {
		if !kinds[kind] {
			t.Fatalf("jenis %s tidak terwakili dalam katalog default", kind)
		}
	}
	for _, domain := range []string{
		"gotorch_model_load", "gotorch_queue_", "gotorch_prefill_",
		"gotorch_decode_", "gotorch_cache_", "gotorch_memory_",
		"gotorch_retrieval_", "gotorch_tool_", "gotorch_gateway_",
		"gotorch_worker_rpc_", "gotorch_workflow_",
	} {
		found := false
		for name := range seen {
			if strings.HasPrefix(name, domain) {
				found = true
				break
			}
		}
		if !found {
			t.Fatalf("domain metrik %s tidak ada dalam katalog default", domain)
		}
	}
	// Mutasi salinan tidak boleh mengubah panggilan berikutnya.
	if len(defs) > 0 && len(defs[0].Labels) > 0 {
		defs[0].Labels[0].Values[0] = "berubah"
		for _, def := range DefaultDefinitions() {
			if def.Name == defs[0].Name && def.Labels[0].Values[0] == "berubah" {
				t.Fatal("DefaultDefinitions harus mengembalikan salinan baru")
			}
		}
	}
}
