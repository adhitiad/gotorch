package registry

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

// TestValidateSlugRejectsDotSegments mempin bug-hunt D10.
func TestValidateSlugRejectsDotSegments(t *testing.T) {
	for _, value := range []string{".", ".."} {
		if err := validateSlug(value, MaxRevisionBytes, "revision"); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("slug %q: %v, want ErrInvalidArgument", value, err)
		}
	}
	for _, value := range []string{"v1", "v1.2.3", "...", "a..b", ".hidden"} {
		if err := validateSlug(value, MaxRevisionBytes, "revision"); err != nil {
			t.Fatalf("slug sah %q ditolak: %v", value, err)
		}
	}
}
