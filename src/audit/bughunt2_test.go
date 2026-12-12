package audit

import (
	"testing"

	"github.com/adhitiad/gotorch/src/authz"
	"github.com/adhitiad/gotorch/src/identity"
)

// Regression sesi bug-hunt 2026-12-12 (domain kecil #16): recorder pada
// *Store nil harus no-op, bukan panic ke jalur keputusan.
func TestNilStoreRecordersNoPanic(t *testing.T) {
	var s *Store
	s.RecordDecision(identity.Principal{}, authz.Action("x:y"), authz.Resource{}, authz.Decision{})
	s.RecordQuotaExceeded(nil, "", "", 0, 0, false)
}
