package fleet_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/fleet"
	"github.com/adhitiad/gotorch/src/machine"
)

func TestMain(m *testing.M) {
	if err := machine.Check(); err != nil {
		fmt.Fprintln(os.Stderr, "machine check failed:", err)
		os.Exit(1)
	}
	// Mode anak kualifikasi proses-terpisah (T23.7): proses ini
	// menjadi server control-plane sungguhan di loopback.
	if os.Getenv("FLEET_QUAL_CHILD") == "1" {
		os.Exit(runQualificationChild())
	}
	os.Exit(m.Run())
}

func validRevision() fleet.Revision {
	return fleet.Revision{
		BinaryVersion:  "v1.2.3",
		ConfigRevision: "cfg-7",
		Models:         []fleet.ModelRef{{ModelID: "chat-model", Revision: "rev-a"}},
	}
}

func validDesired() fleet.DesiredState {
	return fleet.DesiredState{
		SchemaVersion: fleet.SchemaVersion,
		ClusterID:     "cluster-a",
		Generation:    3,
		Groups: []fleet.DesiredGroup{
			{GroupID: "inference", Replicas: 2, Revision: validRevision()},
		},
	}
}

func validObserved(instanceID string) fleet.ObservedState {
	return fleet.ObservedState{
		SchemaVersion: fleet.SchemaVersion,
		ClusterID:     "cluster-a",
		GroupID:       "inference",
		InstanceID:    instanceID,
		Generation:    3,
		Sequence:      1,
		Revision:      validRevision(),
		Lifecycle:     fleet.LifecycleActive,
	}
}

func TestValidStatesPass(t *testing.T) {
	if err := validDesired().Validate(); err != nil {
		t.Fatalf("desired valid ditolak: %v", err)
	}
	if err := validObserved("worker-1").Validate(); err != nil {
		t.Fatalf("observed valid ditolak: %v", err)
	}
}

func TestDesiredValidationRejectsBadStates(t *testing.T) {
	cases := map[string]func(*fleet.DesiredState){
		"schema":     func(d *fleet.DesiredState) { d.SchemaVersion = 99 },
		"cluster":    func(d *fleet.DesiredState) { d.ClusterID = "Bad Cluster!" },
		"generation": func(d *fleet.DesiredState) { d.Generation = 0 },
		"nogroups":   func(d *fleet.DesiredState) { d.Groups = nil },
		"dupgroup": func(d *fleet.DesiredState) {
			d.Groups = append(d.Groups, d.Groups[0])
		},
		"replicas": func(d *fleet.DesiredState) { d.Groups[0].Replicas = 257 },
		"revision": func(d *fleet.DesiredState) { d.Groups[0].Revision.BinaryVersion = "" },
		"dupmodel": func(d *fleet.DesiredState) {
			m := fleet.ModelRef{ModelID: "chat-model", Revision: "rev-b"}
			d.Groups[0].Revision.Models = append(d.Groups[0].Revision.Models, m)
		},
	}
	for name, mutate := range cases {
		t.Run(name, func(t *testing.T) {
			d := validDesired()
			mutate(&d)
			if err := d.Validate(); err == nil {
				t.Fatalf("desired mutasi %s lolos validasi", name)
			}
		})
	}
}

func TestObservedValidationRejectsBadStates(t *testing.T) {
	cases := map[string]func(*fleet.ObservedState){
		"schema":    func(o *fleet.ObservedState) { o.SchemaVersion = 0 },
		"instance":  func(o *fleet.ObservedState) { o.InstanceID = "" },
		"sequence":  func(o *fleet.ObservedState) { o.Sequence = 0 },
		"lifecycle": func(o *fleet.ObservedState) { o.Lifecycle = "sleeping" },
		"revision":  func(o *fleet.ObservedState) { o.Revision.ConfigRevision = "cfg 7" },
	}
	for name, mutate := range cases {
		t.Run(name, func(t *testing.T) {
			o := validObserved("worker-1")
			mutate(&o)
			if err := o.Validate(); !errors.Is(err, errs.ErrInvalidArgument) &&
				!errors.Is(err, errs.ErrUnsupportedSerializationVersion) {
				t.Fatalf("observed mutasi %s: error = %v, bukan invalid argument/version", name, err)
			}
		})
	}
}

func TestRevisionEqualityAndDigestNormalizeOrder(t *testing.T) {
	a := validRevision()
	a.Models = []fleet.ModelRef{
		{ModelID: "chat-model", Revision: "rev-a"},
		{ModelID: "embed-model", Revision: "rev-b"},
	}
	b := validRevision()
	b.Models = []fleet.ModelRef{
		{ModelID: "embed-model", Revision: "rev-b"},
		{ModelID: "chat-model", Revision: "rev-a"},
	}
	if !a.Equal(b) {
		t.Fatal("revisi dengan urutan model berbeda harus equal setelah normalisasi")
	}
	d1 := validDesired()
	d1.Groups[0].Revision = a
	d2 := validDesired()
	d2.Groups[0].Revision = b
	if d1.Digest() != d2.Digest() {
		t.Fatal("digest desired harus sama untuk isi yang sama")
	}
	c := b
	c.ConfigRevision = "cfg-8"
	if a.Equal(c) {
		t.Fatal("revisi dengan config berbeda tidak boleh equal")
	}
}

func TestLifecycleTransitions(t *testing.T) {
	allowed := [][2]fleet.LifecycleState{
		{fleet.LifecyclePending, fleet.LifecycleActive},
		{fleet.LifecycleActive, fleet.LifecycleDraining},
		{fleet.LifecycleActive, fleet.LifecycleQuarantined},
		{fleet.LifecycleDraining, fleet.LifecycleActive},
		{fleet.LifecycleDraining, fleet.LifecycleRetired},
		{fleet.LifecycleQuarantined, fleet.LifecyclePending},
		{fleet.LifecycleFailed, fleet.LifecyclePending},
		{fleet.LifecycleActive, fleet.LifecycleActive}, // replay idempoten
	}
	for _, tr := range allowed {
		if !fleet.CanTransition(tr[0], tr[1]) {
			t.Fatalf("transisi %q -> %q harus diizinkan", tr[0], tr[1])
		}
	}
	denied := [][2]fleet.LifecycleState{
		{fleet.LifecycleRetired, fleet.LifecycleActive},
		{fleet.LifecycleRetired, fleet.LifecyclePending},
		{fleet.LifecycleQuarantined, fleet.LifecycleActive},
		{fleet.LifecycleFailed, fleet.LifecycleActive},
		{fleet.LifecyclePending, fleet.LifecycleDraining},
		{fleet.LifecycleDraining, fleet.LifecycleQuarantined},
	}
	for _, tr := range denied {
		if fleet.CanTransition(tr[0], tr[1]) {
			t.Fatalf("transisi %q -> %q harus ditolak", tr[0], tr[1])
		}
	}
	if fleet.CanTransition("bogus", fleet.LifecycleActive) {
		t.Fatal("state tak dikenal tidak boleh bertransisi")
	}
}

func TestStoreDesiredFencing(t *testing.T) {
	ctx := context.Background()
	store, err := fleet.NewStore(fleet.StoreOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := store.Desired(); ok {
		t.Fatal("store baru tidak boleh punya desired")
	}
	desired := validDesired()
	if _, err := store.PutDesired(ctx, desired); err != nil {
		t.Fatal(err)
	}
	// Replay isi sama pada generation sama: idempoten.
	if _, err := store.PutDesired(ctx, desired); err != nil {
		t.Fatalf("put desired idempoten ditolak: %v", err)
	}
	// Generation sama isi berbeda: konflik.
	conflict := validDesired()
	conflict.Groups[0].Replicas = 3
	if _, err := store.PutDesired(ctx, conflict); !errors.Is(err, fleet.ErrGenerationConflict) {
		t.Fatalf("konflik generation: err = %v", err)
	}
	// Generation lebih kecil: basi.
	stale := validDesired()
	stale.Generation = 2
	if _, err := store.PutDesired(ctx, stale); !errors.Is(err, fleet.ErrStaleState) {
		t.Fatalf("generation basi: err = %v", err)
	}
	// Generation lebih besar: diterima menggantikan.
	next := validDesired()
	next.Generation = 4
	stored, err := store.PutDesired(ctx, next)
	if err != nil {
		t.Fatal(err)
	}
	if stored.Generation != 4 {
		t.Fatalf("generation tersimpan = %d, ingin 4", stored.Generation)
	}
	// Hasil adalah salinan: mutasi slice luar tidak mengubah store.
	stored.Groups[0].Replicas = 99
	again, _ := store.Desired()
	if again.Groups[0].Replicas == 99 {
		t.Fatal("mutasi salinan desired mengubah isi store")
	}
	//lint:ignore SA1012 nil context is the behavior under test (must be rejected)
	if _, err := store.PutDesired(nil, validDesired()); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("ctx nil: err = %v", err)
	}
}

func TestStoreObservedFencingAndTransitions(t *testing.T) {
	ctx := context.Background()
	store, err := fleet.NewStore(fleet.StoreOptions{MaxInstances: 2})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := store.PutDesired(ctx, validDesired()); err != nil {
		t.Fatal(err)
	}
	obs := validObserved("worker-1")
	if _, err := store.ReportObserved(ctx, obs); err != nil {
		t.Fatal(err)
	}
	// Replay sequence sama isi sama: idempoten.
	if _, err := store.ReportObserved(ctx, obs); err != nil {
		t.Fatalf("replay idempoten ditolak: %v", err)
	}
	// Sequence sama isi berbeda: konflik.
	different := obs
	different.Revision.ConfigRevision = "cfg-8"
	if _, err := store.ReportObserved(ctx, different); !errors.Is(err, fleet.ErrGenerationConflict) {
		t.Fatalf("konflik sequence: err = %v", err)
	}
	draining := obs
	draining.Sequence = 2
	draining.Lifecycle = fleet.LifecycleDraining
	if _, err := store.ReportObserved(ctx, draining); err != nil {
		t.Fatal(err)
	}
	oldSeq := obs // sequence 1 < tersimpan 2
	if _, err := store.ReportObserved(ctx, oldSeq); !errors.Is(err, fleet.ErrStaleState) {
		t.Fatalf("sequence basi: err = %v", err)
	}
	// Transisi terlarang: draining -> quarantined.
	bad := draining
	bad.Sequence = 3
	bad.Lifecycle = fleet.LifecycleQuarantined
	if _, err := store.ReportObserved(ctx, bad); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("transisi terlarang: err = %v", err)
	}
	// Cluster mismatch terhadap desired tersimpan.
	other := validObserved("worker-2")
	other.ClusterID = "cluster-b"
	if _, err := store.ReportObserved(ctx, other); !errors.Is(err, fleet.ErrClusterMismatch) {
		t.Fatalf("cluster mismatch: err = %v", err)
	}
	// Batas instance: worker-1 terisi, satu slot lagi, lalu penuh.
	second := validObserved("worker-2")
	if _, err := store.ReportObserved(ctx, second); err != nil {
		t.Fatal(err)
	}
	third := validObserved("worker-3")
	if _, err := store.ReportObserved(ctx, third); !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("batas instance: err = %v", err)
	}
	if got := store.ObservedCount(); got != 2 {
		t.Fatalf("ObservedCount = %d, ingin 2", got)
	}
	list := store.ListObserved("cluster-a")
	if len(list) != 2 || list[0].InstanceID != "worker-1" || list[1].InstanceID != "worker-2" {
		t.Fatalf("ListObserved tidak terurut/benar: %+v", list)
	}
}

// TestStoreConcurrentAccess menguji akses bersamaan yang terbatas dengan
// goroutine tetap: laporan instance berbeda dan put desired idempoten
// yang sama dari banyak goroutine.
func TestStoreConcurrentAccess(t *testing.T) {
	ctx := context.Background()
	store, err := fleet.NewStore(fleet.StoreOptions{})
	if err != nil {
		t.Fatal(err)
	}
	desired := validDesired()
	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			for i := 0; i < 25; i++ {
				if _, err := store.PutDesired(ctx, desired); err != nil {
					t.Errorf("PutDesired konkuren: %v", err)
					return
				}
				obs := validObserved(fmt.Sprintf("worker-%d", g))
				obs.Sequence = uint64(i + 1)
				if _, err := store.ReportObserved(ctx, obs); err != nil {
					t.Errorf("ReportObserved konkuren: %v", err)
					return
				}
			}
		}(g)
	}
	wg.Wait()
	if got := store.ObservedCount(); got != 8 {
		t.Fatalf("ObservedCount = %d, ingin 8", got)
	}
}

func FuzzObservedFromJSON(f *testing.F) {
	seed, err := json.Marshal(validObserved("worker-1"))
	if err != nil {
		f.Fatal(err)
	}
	f.Add(seed)
	f.Add([]byte(`{}`))
	f.Add([]byte(`not json`))
	f.Fuzz(func(t *testing.T, data []byte) {
		var obs fleet.ObservedState
		if err := json.Unmarshal(data, &obs); err != nil {
			return
		}
		_ = obs.Validate() // tidak boleh panic pada input tak tepercaya
		_ = obs.Digest()
	})
}

func TestStoreDesiredClusterFencing(t *testing.T) {
	ctx := context.Background()
	store, err := fleet.NewStore(fleet.StoreOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := store.PutDesired(ctx, validDesired()); err != nil {
		t.Fatal(err)
	}
	other := validDesired()
	other.ClusterID = "cluster-b"
	other.Generation = 4
	if _, err := store.PutDesired(ctx, other); !errors.Is(err, fleet.ErrClusterMismatch) {
		t.Fatalf("ganti cluster pada generation lebih baru harus ditolak: err = %v", err)
	}
	stored, _ := store.Desired()
	if stored.ClusterID != "cluster-a" || stored.Generation != 3 {
		t.Fatalf("desired tersimpan berubah oleh cluster asing: %+v", stored)
	}
}
