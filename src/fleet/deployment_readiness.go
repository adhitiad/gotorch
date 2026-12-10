package fleet

import (
	"context"
	"fmt"
	"sort"

	"github.com/adhitiad/gotorch/src/errs"
)

// DeploymentStatusView adalah tampilan status deployment aktif satu
// grup dari sudut laporan revisi berjalan worker.
type DeploymentStatusView struct {
	Record           DeploymentRecord `json:"record"`
	State            DeploymentState  `json:"state"`
	ExpectedReplicas uint32           `json:"expected_replicas"`
	MatchedInstances []string         `json:"matched_instances"`
	LaggingInstances []string         `json:"lagging_instances"`
}

// ReportWorkerRevision mencatat revisi eksak yang dilaporkan berjalan
// pada satu instance beserta desired generation yang diakuinya.
// Laporan menggerakkan status deployment aktif grup: deployment
// menjadi ready hanya bila instance yang cocok jumlahnya mencapai
// jumlah replica desired — update parsial tidak pernah ready.
//
// Laporan revisi disimpan walau belum ada deployment aktif untuk grup
// itu (view yang dikembalikan lalu kosong dan error
// ErrDeploymentNotFound); Apply berikutnya langsung dapat membaca
// laporan yang sudah ada. Fencing deployment memakai generation+revisi
// yang dilaporkan, bukan umur laporan.
func (s *DeploymentService) ReportWorkerRevision(ctx context.Context, clusterID, groupID, instanceID string, revision Revision, generation uint64) (DeploymentStatusView, error) {
	if err := checkContext(ctx); err != nil {
		return DeploymentStatusView{}, err
	}
	if !validID(clusterID) || !validID(groupID) || !validID(instanceID) {
		return DeploymentStatusView{}, fmt.Errorf("%w: invalid cluster, group, or instance id", errs.ErrInvalidArgument)
	}
	if err := revision.Validate(); err != nil {
		return DeploymentStatusView{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.observed[enrollmentKey(clusterID, groupID, instanceID)] = observedRevision{
		clusterID: clusterID, groupID: groupID, instanceID: instanceID,
		revision: revision.normalized(), generation: generation,
	}
	key := deploymentKey(clusterID, groupID)
	record, ok := s.current[key]
	if !ok {
		return DeploymentStatusView{}, fmt.Errorf("%w: cluster %q group %q", ErrDeploymentNotFound, clusterID, groupID)
	}
	return s.statusLocked(key, record), nil
}

// Status mengembalikan tampilan status deployment aktif satu grup.
// Memanggil Status dapat memasang latch KnownGood pada record aktif
// bila deployment telah ready (transisi satu arah yang disengaja dan
// teruji); tidak ada perubahan desired state.
func (s *DeploymentService) Status(ctx context.Context, clusterID, groupID string) (DeploymentStatusView, error) {
	if err := checkContext(ctx); err != nil {
		return DeploymentStatusView{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	key := deploymentKey(clusterID, groupID)
	record, ok := s.current[key]
	if !ok {
		return DeploymentStatusView{}, fmt.Errorf("%w: cluster %q group %q", ErrDeploymentNotFound, clusterID, groupID)
	}
	return s.statusLocked(key, record), nil
}

func (s *DeploymentService) statusLocked(key string, record *DeploymentRecord) DeploymentStatusView {
	// replicas hanya bermakna bila grup benar-benar ada di desired
	// state saat ini. Grup yang absen (dihapus generasi desired
	// berikutnya) tidak boleh disamakan dengan scale-to-zero eksplisit
	// (grup ada, Replicas=0): tanpa flag found, matched>=0 selalu
	// lulus dan deployment yang tak pernah tervalidasi ter-latch
	// KnownGood.
	var replicas uint32
	found := false
	if desired, ok := s.store.Desired(); ok {
		for _, group := range desired.Groups {
			if group.GroupID == record.GroupID && desired.ClusterID == record.ClusterID {
				replicas = group.Replicas
				found = true
				break
			}
		}
	}
	matched := make([]string, 0)
	lagging := make([]string, 0)
	for _, observed := range s.observed {
		if observed.clusterID != record.ClusterID || observed.groupID != record.GroupID {
			continue
		}
		if observed.generation >= record.Generation && observed.revision.Equal(record.Revision) {
			matched = append(matched, observed.instanceID)
		} else {
			lagging = append(lagging, observed.instanceID)
		}
	}
	sort.Strings(matched)
	sort.Strings(lagging)
	state := DeploymentPending
	if found && uint32(len(matched)) >= replicas {
		state = DeploymentReady
		record.KnownGood = true
	}
	return DeploymentStatusView{
		Record: cloneDeploymentRecord(record), State: state,
		ExpectedReplicas: replicas, MatchedInstances: matched, LaggingInstances: lagging,
	}
}

// History mengembalikan riwayat deployment satu grup secara kronologis
// (termasuk yang aktif), sebagai salinan. Grup tanpa riwayat
// menghasilkan slice kosong.
func (s *DeploymentService) History(clusterID, groupID string) []DeploymentRecord {
	s.mu.Lock()
	defer s.mu.Unlock()
	records := s.history[deploymentKey(clusterID, groupID)]
	out := make([]DeploymentRecord, 0, len(records))
	for _, record := range records {
		out = append(out, cloneDeploymentRecord(record))
	}
	return out
}
