package peft

import (
	"errors"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
)

// TestAdapterLoadStateRejectsSubsetPayload mempin bug-hunt F2:
// payload yang hanya memuat parameter sebagian wrapper (tetapi
// flag merge=1 valid) harus ditolak sebelum mutasi apa pun —
// sebelumnya wrapper yang hilang mempertahankan nilai basi lalu
// ikut ter-merge ke bobot base-nya.
func TestAdapterLoadStateRejectsSubsetPayload(t *testing.T) {
	source, _, secondBase := newAdapterFixture(t)
	fillAdapterValues(t, source)

	full, err := nn.StateDictOf(source)
	if err != nil {
		t.Fatal(err)
	}
	defer full.Close()
	subset := nn.NewStateDict()
	defer subset.Close()
	firstWrapperName := source.Wrappers()[0].Name()
	for _, name := range full.Names() {
		if !strings.Contains(name, "."+firstWrapperName+".") {
			continue
		}
		value, err := full.Get(name)
		if err != nil {
			t.Fatal(err)
		}
		if err := subset.Put(name, value); err != nil {
			_ = value.Close()
			t.Fatal(err)
		}
		_ = value.Close()
	}
	if err := subset.Put(mergedStateKey, intTensor(t, nil, []int64{1})); err != nil {
		t.Fatal(err)
	}
	payload, err := subset.MarshalBinary()
	if err != nil {
		t.Fatal(err)
	}

	target, _, targetSecondBase := newAdapterFixture(t)
	fillAdapterValues(t, target)
	secondBefore := parameterValues(t, targetSecondBase.Weight)
	bBefore := parameterValues(t, target.Wrappers()[1].B)

	if err := target.LoadState(payload); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("LoadState subset: %v, want ErrInvalidArgument", err)
	}
	for _, wrapper := range target.Wrappers() {
		if wrapper.IsMerged() {
			t.Fatalf("wrapper %s termerge oleh payload subset yang ditolak", wrapper.Name())
		}
	}
	assertClose(t, "B wrapper kedua utuh", parameterValues(t, target.Wrappers()[1].B), bBefore, 0)
	assertClose(t, "bobot base kedua utuh", parameterValues(t, targetSecondBase.Weight), secondBefore, 0)
	_ = secondBase
}
