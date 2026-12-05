package tensor

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

func TestRepeatedConstructionViewRetainCloseCycles(t *testing.T) {
	for i := 0; i < 50; i++ {
		ten, err := NewTensor(dtype.Float32, 2, 3)
		if err != nil {
			t.Fatalf("NewTensor: %v", err)
		}
		view, err := ten.Reshape(3, 2)
		if err != nil {
			t.Fatalf("Reshape: %v", err)
		}
		retained, err := view.Retain()
		if err != nil {
			t.Fatalf("Retain: %v", err)
		}
		if err := ten.Close(); err != nil {
			t.Fatalf("Close ten: %v", err)
		}
		if err := view.Close(); err != nil {
			t.Fatalf("Close view: %v", err)
		}
		if err := retained.Close(); err != nil {
			t.Fatalf("Close retained: %v", err)
		}
	}
}
