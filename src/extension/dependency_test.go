package extension

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestResolveDependenciesOrderAndValidation(t *testing.T) {
	a := validDescriptor("a")
	b := validDescriptor("b")
	b.Dependencies = []Dependency{{Name: "a", Version: a.Version, License: "MIT"}}
	a.License = "MIT"
	b.License = "MIT"
	res, err := ResolveDependencies([]Descriptor{b, a})
	if err != nil {
		t.Fatalf("ResolveDependencies: %v", err)
	}
	if len(res.Order) != 2 || res.Order[0] != "a" || res.Order[1] != "b" {
		t.Fatalf("order=%v", res.Order)
	}

	missing := validDescriptor("c")
	missing.Dependencies = []Dependency{{Name: "missing", Version: "1.0.0"}}
	if _, err := ResolveDependencies([]Descriptor{missing}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("err=%v", err)
	}

	badVer := validDescriptor("b")
	badVer.Dependencies = []Dependency{{Name: "a", Version: "2.0.0"}}
	if _, err := ResolveDependencies([]Descriptor{a, badVer}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("err=%v", err)
	}

	c1 := validDescriptor("c1")
	c2 := validDescriptor("c2")
	c1.Dependencies = []Dependency{{Name: "c2", Version: c2.Version}}
	c2.Dependencies = []Dependency{{Name: "c1", Version: c1.Version}}
	if _, err := ResolveDependencies([]Descriptor{c1, c2}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("err=%v", err)
	}
}
