package observability

import (
	"errors"
	"fmt"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestCollectHealthDerivation(t *testing.T) {
	cases := []struct {
		name       string
		in         HealthInputs
		wantState  HealthState
		wantReason HealthReason
		wantReady  bool
	}{
		{
			name:       "sehat siap",
			in:         HealthInputs{Ready: true},
			wantState:  HealthStateHealthy,
			wantReason: HealthReasonOK,
			wantReady:  true,
		},
		{
			name:       "antrean jenuh degraded",
			in:         HealthInputs{Ready: true, Queues: []QueueSnapshot{{Name: "gateway", Depth: 10, Capacity: 10}}},
			wantState:  HealthStateDegraded,
			wantReason: HealthReasonQueueSaturated,
			wantReady:  true,
		},
		{
			name:       "worker sebagian degraded",
			in:         HealthInputs{Ready: true, Workers: WorkerCounts{Total: 2, Ready: 1, Loading: 1}},
			wantState:  HealthStateDegraded,
			wantReason: HealthReasonWorkerUnavailable,
			wantReady:  true,
		},
		{
			name:       "memori tertekan degraded",
			in:         HealthInputs{Ready: true, MemoryPressure: true},
			wantState:  HealthStateDegraded,
			wantReason: HealthReasonMemoryPressure,
			wantReady:  true,
		},
		{
			name:       "draining mengalahkan ready",
			in:         HealthInputs{Ready: true, Draining: true},
			wantState:  HealthStateDraining,
			wantReason: HealthReasonShuttingDown,
			wantReady:  false,
		},
		{
			name:       "tidak ada model",
			in:         HealthInputs{},
			wantState:  HealthStateNotReady,
			wantReason: HealthReasonNoModels,
			wantReady:  false,
		},
		{
			name:       "semua worker mati",
			in:         HealthInputs{Workers: WorkerCounts{Total: 2, Expired: 2}},
			wantState:  HealthStateNotReady,
			wantReason: HealthReasonWorkerUnavailable,
			wantReady:  false,
		},
		{
			name:       "proses mati",
			in:         HealthInputs{Liveness: LivenessDead, Ready: true},
			wantState:  HealthStateDead,
			wantReason: HealthReasonProcessDead,
			wantReady:  false,
		},
		{
			name:       "alasan eksplisit menang atas turunan degraded generik",
			in:         HealthInputs{Ready: true, Degraded: true, Reason: HealthReasonMemoryPressure},
			wantState:  HealthStateDegraded,
			wantReason: HealthReasonMemoryPressure,
			wantReady:  true,
		},
	}
	for _, tc := range cases {
		snap, err := CollectHealth(tc.in)
		if err != nil {
			t.Fatalf("%s: CollectHealth: %v", tc.name, err)
		}
		if snap.State != tc.wantState || snap.Reason != tc.wantReason || snap.Ready() != tc.wantReady {
			t.Fatalf("%s: state=%v reason=%v ready=%v want %v/%v/%v", tc.name, snap.State, snap.Reason, snap.Ready(), tc.wantState, tc.wantReason, tc.wantReady)
		}
		if err := snap.Validate(); err != nil {
			t.Fatalf("%s: snapshot tidak valid: %v", tc.name, err)
		}
		if snap.Goroutines <= 0 {
			t.Fatalf("%s: goroutines=%d want terisi dari runtime", tc.name, snap.Goroutines)
		}
	}
}

func TestCollectHealthTruncatesQueues(t *testing.T) {
	var queues []QueueSnapshot
	for i := 0; i < MaxHealthQueues+8; i++ {
		queues = append(queues, QueueSnapshot{Name: fmt.Sprintf("queue-%02d", i), Depth: int64(i)})
	}
	snap, err := CollectHealth(HealthInputs{Ready: true, Queues: queues})
	if err != nil {
		t.Fatal(err)
	}
	if len(snap.Queues) != MaxHealthQueues || snap.TruncatedQueues != 8 {
		t.Fatalf("queues=%d truncated=%d want %d/8", len(snap.Queues), snap.TruncatedQueues, MaxHealthQueues)
	}
	if snap.Queues[0].Name != "queue-00" || snap.Queues[MaxHealthQueues-1].Name != fmt.Sprintf("queue-%02d", MaxHealthQueues-1) {
		t.Fatalf("urutan antrean salah: %v", snap.Queues[:2])
	}
}

func TestCollectHealthRejectsBadInputs(t *testing.T) {
	cases := map[string]HealthInputs{
		"sesi negatif":       {Sessions: -1},
		"worker negatif":     {Workers: WorkerCounts{Total: -1}},
		"antrean duplikat":   {Queues: []QueueSnapshot{{Name: "gateway"}, {Name: "gateway"}}},
		"nama antrean buruk": {Queues: []QueueSnapshot{{Name: "bad name!"}}},
		"alasan asing":       {Reason: HealthReason("alasan-bejal")},
	}
	for name, in := range cases {
		if _, err := CollectHealth(in); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("%s: err=%v want ErrInvalidArgument", name, err)
		}
	}
}

func TestHealthPublicProjectionIsMinimal(t *testing.T) {
	cases := []struct {
		in         HealthInputs
		wantStatus string
		wantReady  bool
	}{
		{HealthInputs{Ready: true}, "ok", true},
		{HealthInputs{Ready: true, MemoryPressure: true}, "degraded", true},
		{HealthInputs{Ready: true, Draining: true}, "draining", false},
		{HealthInputs{Liveness: LivenessDead}, "dead", false},
		{HealthInputs{}, "not_ready", false},
	}
	for _, tc := range cases {
		snap, err := CollectHealth(tc.in)
		if err != nil {
			t.Fatal(err)
		}
		pub := snap.Public()
		if pub.Status != tc.wantStatus || pub.Ready != tc.wantReady {
			t.Fatalf("Public()=%+v want {%s %v} (state %v)", pub, tc.wantStatus, tc.wantReady, snap.State)
		}
	}
}

func TestRuntimeCollectorsConsistent(t *testing.T) {
	mappings := CollectMappings()
	if mappings.OpenMappings < 0 || mappings.MappedBytes < 0 || mappings.OutstandingHandles < 0 {
		t.Fatalf("mappings negatif: %+v", mappings)
	}
	fd := CollectFileDescriptors()
	if fd.Count < 0 || (!fd.Available && fd.Count != 0) {
		t.Fatalf("fd tidak konsisten: %+v", fd)
	}
}
