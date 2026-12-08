package inference

import "testing"

func TestGroupCompatible(t *testing.T) {
	keyFn := func(m RequestMeta) CompatibilityKey {
		return CompatibilityKey{ModelRevision: m.ModelKey, Tenant: m.Tenant}
	}
	reqs := []*scheduledRequest{{meta: RequestMeta{ModelKey: "m1", Tenant: "t1"}}, {meta: RequestMeta{ModelKey: "m1", Tenant: "t1"}}, {meta: RequestMeta{ModelKey: "m1", Tenant: "t2"}}}
	groups := GroupCompatible(reqs, keyFn)
	if len(groups) != 2 {
		t.Fatalf("groups=%d", len(groups))
	}
	if len(groups[0].Requests) != 2 || len(groups[1].Requests) != 1 {
		t.Fatalf("sizes=%d,%d", len(groups[0].Requests), len(groups[1].Requests))
	}
	if CompatibleForBatch(groups[0].Key, groups[1].Key) {
		t.Fatal("different tenants must not be compatible")
	}
}
