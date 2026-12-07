package hub

import (
	"errors"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestParseModelCardAcceptedSubset(t *testing.T) {
	card, err := ParseModelCard([]byte(`{
		"license": "Apache-2.0",
		"name": "demo",
		"description": "contoh\nmulti-baris",
		"architecture": "llama",
		"tags": ["text", "decoder"]
	}`), DefaultModelCardLimits())
	if err != nil {
		t.Fatalf("ParseModelCard: %v", err)
	}
	if card.License != "Apache-2.0" || card.Name != "demo" || card.Architecture != "llama" {
		t.Fatalf("card = %+v", card)
	}
	if len(card.Tags) != 2 || card.Tags[1] != "decoder" {
		t.Fatalf("tags = %v", card.Tags)
	}
	if got := card.LicenseDisplay(); got != "License: Apache-2.0" {
		t.Fatalf("license display = %q", got)
	}
	clone := card.Clone()
	clone.Tags[0] = "mutated"
	if card.Tags[0] == "mutated" {
		t.Fatal("Clone aliased tags")
	}
}

func TestModelCardLicenseDisplayUnspecified(t *testing.T) {
	card, err := ParseModelCard([]byte(`{"name":"demo"}`), DefaultModelCardLimits())
	if err != nil {
		t.Fatalf("ParseModelCard: %v", err)
	}
	if got := card.LicenseDisplay(); got != "License: unspecified (no license declared)" {
		t.Fatalf("license display = %q", got)
	}
	var nilCard *ModelCard
	if got := nilCard.LicenseDisplay(); !strings.Contains(got, "unspecified") {
		t.Fatalf("nil card display = %q", got)
	}
}

func TestParseModelCardRejectsUnsafeContent(t *testing.T) {
	limits := DefaultModelCardLimits()
	cases := []struct {
		name string
		data string
		want error
	}{
		{"unknown field", `{"weights":"x"}`, errs.ErrUnsupportedOperation},
		{"duplicate field", `{"license":"MIT","license":"BSD"}`, errs.ErrInvalidSerialization},
		{"trailing content", `{"license":"MIT"} {}`, errs.ErrInvalidSerialization},
		{"non-string", `{"license":5}`, errs.ErrInvalidSerialization},
		{"tags not array", `{"tags":"text"}`, errs.ErrInvalidSerialization},
		{"control char", "{\"name\":\"a\\u0001b\"}", errs.ErrInvalidSerialization},
		{"invalid license", `{"license":"MIT\u00e9"}`, errs.ErrInvalidArgument},
		{"not object", `[]`, errs.ErrInvalidSerialization},
		{"invalid utf8", "{\"name\":\"\xff\"}", errs.ErrInvalidSerialization},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := ParseModelCard([]byte(tc.data), limits); !errors.Is(err, tc.want) {
				t.Fatalf("error = %v, want %v", err, tc.want)
			}
		})
	}

	tiny := limits
	tiny.MaxBytes = 4
	if _, err := ParseModelCard([]byte(`{"license":"MIT"}`), tiny); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("byte limit error = %v", err)
	}
	tiny = limits
	tiny.MaxStringBytes = 2
	if _, err := ParseModelCard([]byte(`{"name":"long"}`), tiny); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("string limit error = %v", err)
	}
	tiny = limits
	tiny.MaxFields = 1
	if _, err := ParseModelCard([]byte(`{"name":"a","license":"MIT"}`), tiny); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("field limit error = %v", err)
	}
}
