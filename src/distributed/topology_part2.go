package distributed

import (
	"fmt"
	"os"

	"github.com/adhitiad/gotorch/src/errs"
)

// RankIdentityForRank mengembalikan identitas penempatan rank dalam
// topologi: node dan local rank pemilik rank global tersebut. Topologi
// diasumsikan tervalidasi dengan ValidateTopology; rank yang absen
// menghasilkan errs.ErrInvalidDistributedID.
func (t *Topology) RankIdentityForRank(rank uint32) (RankIdentity, error) {
	if t == nil {
		return RankIdentity{}, fmt.Errorf("%w: nil topology", errs.ErrInvalidArgument)
	}
	for _, node := range t.Nodes {
		for _, worker := range node.Workers {
			if worker.Rank == rank {
				return RankIdentity{
					Rank:           worker.Rank,
					LocalRank:      worker.LocalRank,
					NodeID:         node.NodeID,
					WorldSize:      t.WorldSize,
					NumNodes:       t.NumNodes,
					WorkersPerNode: t.WorkersPerNode,
				}, nil
			}
		}
	}
	return RankIdentity{}, fmt.Errorf("%w: rank %d not present in topology", errs.ErrInvalidDistributedID, rank)
}

// BuildTopologyFromConfig membangun Topology dari ProcessLaunchConfig.
func BuildTopologyFromConfig(config ProcessLaunchConfig) (*Topology, error) {
	if err := config.Validate(); err != nil {
		return nil, err
	}

	nodes := make([]Node, 0, config.NumNodes)
	rank := uint32(0)

	for nodeIdx := uint32(0); nodeIdx < config.NumNodes; nodeIdx++ {
		nodeID := fmt.Sprintf("node-%d", nodeIdx)
		node := Node{
			NodeID:   nodeID,
			Hostname: "",
			Workers:  make([]Worker, 0, config.WorkersPerNode),
		}

		for workerIdx := uint32(0); workerIdx < config.WorkersPerNode; workerIdx++ {
			worker := Worker{
				Rank:      rank,
				LocalRank: workerIdx,
				WorkerID:  WorkerID(fmt.Sprintf("%s-worker-%d", nodeID, rank)),
			}
			node.Workers = append(node.Workers, worker)
			rank++
		}
		nodes = append(nodes, node)
	}

	topology := &Topology{
		WorldSize:      config.WorldSize(),
		NumNodes:       config.NumNodes,
		WorkersPerNode: config.WorkersPerNode,
		Nodes:          nodes,
	}

	return topology, nil
}

// RankFromEnvironment membangun RankIdentity dari environment variables saat ini.
func RankFromEnvironment() (RankIdentity, error) {
	env := make(map[string]string)
	for _, key := range []string{"RANK", "WORLD_SIZE", "LOCAL_RANK", "NODE_ID", "HOSTNAME"} {
		if val, ok := os.LookupEnv(key); ok {
			env[key] = val
		}
	}
	return ParseEnvRankIdentity(env)
}

// IsDistributed melaporkan apakah world size lebih dari 1.
func (r RankIdentity) IsDistributed() bool {
	return r.WorldSize > 1
}

// IsMultiNode melaporkan apakah world terdiri dari lebih dari satu node.
func (r RankIdentity) IsMultiNode() bool {
	return r.NumNodes > 1
}

// NeighborRanks mengembalikan daftar rank tetangga (rank sebelumnya dan berikutnya).
func (r RankIdentity) NeighborRanks() []uint32 {
	var neighbors []uint32
	if r.Rank > 0 {
		neighbors = append(neighbors, r.Rank-1)
	}
	if r.Rank < r.WorldSize-1 {
		neighbors = append(neighbors, r.Rank+1)
	}
	return neighbors
}

// PeerRanks mengembalikan daftar semua rank lain dalam world.
func (r RankIdentity) PeerRanks() []uint32 {
	peers := make([]uint32, 0, r.WorldSize-1)
	for rank := uint32(0); rank < r.WorldSize; rank++ {
		if rank != r.Rank {
			peers = append(peers, rank)
		}
	}
	return peers
}

// NodeRanks mengembalikan daftar rank dalam node yang sama.
func (r RankIdentity) NodeRanks() []uint32 {
	ranks := make([]uint32, 0, r.WorkersPerNode)
	nodeStart := (r.Rank / r.WorkersPerNode) * r.WorkersPerNode
	for i := uint32(0); i < r.WorkersPerNode; i++ {
		rank := nodeStart + i
		if rank < r.WorldSize {
			ranks = append(ranks, rank)
		}
	}
	return ranks
}

// CrossNodeRanks mengembalikan daftar rank di node lain.
func (r RankIdentity) CrossNodeRanks() []uint32 {
	ranks := make([]uint32, 0, r.WorldSize-r.WorkersPerNode)
	for rank := uint32(0); rank < r.WorldSize; rank++ {
		if (rank / r.WorkersPerNode) != (r.Rank / r.WorkersPerNode) {
			ranks = append(ranks, rank)
		}
	}
	return ranks
}
