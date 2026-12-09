package fleet_test

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/fleet"
)

// ExamplePlan menunjukkan alur T23.0: operator menyimpan desired state,
// worker melaporkan observed state yang drift, dan Plan menghasilkan
// aksi typed yang harus dijalankan executor lapisan atas.
func ExamplePlan() {
	ctx := context.Background()
	store, err := fleet.NewStore(fleet.StoreOptions{})
	if err != nil {
		panic(err)
	}
	desired := fleet.DesiredState{
		SchemaVersion: fleet.SchemaVersion,
		ClusterID:     "cluster-a",
		Generation:    1,
		Groups: []fleet.DesiredGroup{{
			GroupID:  "inference",
			Replicas: 2,
			Revision: fleet.Revision{BinaryVersion: "v1.2.3", ConfigRevision: "cfg-7"},
		}},
	}
	if _, err := store.PutDesired(ctx, desired); err != nil {
		panic(err)
	}
	drifted := fleet.ObservedState{
		SchemaVersion: fleet.SchemaVersion,
		ClusterID:     "cluster-a",
		GroupID:       "inference",
		InstanceID:    "worker-1",
		Generation:    1,
		Sequence:      1,
		Revision:      fleet.Revision{BinaryVersion: "v1.2.3", ConfigRevision: "cfg-6"},
		Lifecycle:     fleet.LifecycleActive,
	}
	if _, err := store.ReportObserved(ctx, drifted); err != nil {
		panic(err)
	}
	actions, err := fleet.Plan(desired, store.ListObserved("cluster-a"), fleet.DefaultReconcilePolicy("controller-1"))
	if err != nil {
		panic(err)
	}
	for _, action := range actions {
		fmt.Println(action.Kind)
	}
	// Output:
	// create_instance
	// update_instance
}
