// Package distributed defines stable run and worker identity contracts.
// Transport, collectives, and worker orchestration are implemented in P10.
package distributed

import (
	"fmt"
	"os"
	"strconv"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// Topology adalah deskripsi eksekusi terdistribusi: node, rank, dan local rank.
type Topology struct {
	// WorldSize adalah jumlah total worker dalam world.
	WorldSize uint32
	// NumNodes adalah jumlah node fisik dalam world.
	NumNodes uint32
	// NodesPerNode adalah jumlah worker per node.
	WorkersPerNode uint32
	// Nodes adalah daftar node dalam world.
	Nodes []Node
}

// Node adalah satu node fisik dalam world terdistribusi.
type Node struct {
	// NodeID adalah ID unik node.
	NodeID string
	// Hostname adalah nama host node.
	Hostname string
	// Workers adalah daftar worker dalam node ini.
	Workers []Worker
}

// Worker adalah satu worker dalam satu node.
type Worker struct {
	// Rank adalah global rank worker (0..WorldSize-1).
	Rank uint32
	// LocalRank adalah rank worker dalam node (0..WorkersPerNode-1).
	LocalRank uint32
	// WorkerID adalah ID unik worker.
	WorkerID WorkerID
}

// RankIdentity adalah identitas lengkap satu worker: global rank, local rank,
// dan node ID.
type RankIdentity struct {
	// Rank adalah global rank worker.
	Rank uint32
	// LocalRank adalah rank worker dalam node.
	LocalRank uint32
	// NodeID adalah ID node tempat worker berada.
	NodeID string
	// WorldSize adalah jumlah total worker.
	WorldSize uint32
	// NumNodes adalah jumlah total node.
	NumNodes uint32
	// WorkersPerNode adalah jumlah worker per node.
	WorkersPerNode uint32
}

// String mengembalikan representasi string identitas rank.
func (r RankIdentity) String() string {
	return fmt.Sprintf("rank=%d local_rank=%d node=%s world=%d nodes=%d workers_per_node=%d",
		r.Rank, r.LocalRank, r.NodeID, r.WorldSize, r.NumNodes, r.WorkersPerNode)
}

// IsSameNode melaporkan apakah dua rank berada pada node yang sama.
func (r RankIdentity) IsSameNode(other RankIdentity) bool {
	return r.NodeID == other.NodeID
}

// IsLocalRank melaporkan apakah rank adalah local rank 0 (pawang node).
func (r RankIdentity) IsLocalRankZero() bool {
	return r.LocalRank == 0
}

// IsWorldRankZero melaporkan apakah rank adalah world rank 0 (pawang dunia).
func (r RankIdentity) IsWorldRankZero() bool {
	return r.Rank == 0
}

// ProcessLaunchConfig adalah konfigurasi launch proses terdistribusi.
type ProcessLaunchConfig struct {
	// NumNodes adalah jumlah node yang akan diluncurkan.
	NumNodes uint32
	// WorkersPerNode adalah jumlah worker per node.
	WorkersPerNode uint32
	// MasterAddr adalah alamat master node (rank 0).
	MasterAddr string
	// MasterPort adalah port master node.
	MasterPort int
	// MasterRank adalah rank master node (biasanya 0).
	MasterRank uint32
	// Backend adalah backend komunikasi (misalnya "tcp", "gloo", "nccl").
	Backend string
	// Environment adalah variabel environment yang akan diatur untuk setiap worker.
	Environment map[string]string
}

// DefaultProcessLaunchConfig mengembalikan konfigurasi default.
func DefaultProcessLaunchConfig() ProcessLaunchConfig {
	return ProcessLaunchConfig{
		NumNodes:       1,
		WorkersPerNode: 1,
		MasterAddr:     "127.0.0.1",
		MasterPort:     29500,
		MasterRank:     0,
		Backend:        "tcp",
		Environment:    make(map[string]string),
	}
}

// Validate memastikan konfigurasi launch valid.
func (c ProcessLaunchConfig) Validate() error {
	if c.NumNodes == 0 {
		return fmt.Errorf("%w: num nodes must be positive", errs.ErrInvalidArgument)
	}
	if c.WorkersPerNode == 0 {
		return fmt.Errorf("%w: workers per node must be positive", errs.ErrInvalidArgument)
	}
	if c.MasterPort <= 0 || c.MasterPort > 65535 {
		return fmt.Errorf("%w: master port must be between 1 and 65535, got %d", errs.ErrInvalidArgument, c.MasterPort)
	}
	if c.MasterRank >= c.NumNodes*c.WorkersPerNode {
		return fmt.Errorf("%w: master rank %d must be less than world size %d", errs.ErrInvalidArgument, c.MasterRank, c.NumNodes*c.WorkersPerNode)
	}
	if strings.TrimSpace(c.MasterAddr) == "" {
		return fmt.Errorf("%w: master address must not be empty", errs.ErrInvalidArgument)
	}
	if strings.TrimSpace(c.Backend) == "" {
		return fmt.Errorf("%w: backend must not be empty", errs.ErrInvalidArgument)
	}
	return nil
}

// WorldSize mengembalikan jumlah total worker berdasarkan konfigurasi.
func (c ProcessLaunchConfig) WorldSize() uint32 {
	return c.NumNodes * c.WorkersPerNode
}

// EnvironmentValidator memvalidasi environment variables untuk peluncuran proses terdistribusi.
type EnvironmentValidator struct{}

// NewEnvironmentValidator membuat validator environment baru.
func NewEnvironmentValidator() *EnvironmentValidator {
	return &EnvironmentValidator{}
}

// ValidateEnv memvalidasi environment variables yang diperlukan untuk peluncuran proses terdistribusi.
func (v *EnvironmentValidator) ValidateEnv(env map[string]string) error {
	required := []string{"RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT"}
	for _, key := range required {
		if _, ok := env[key]; !ok {
			return fmt.Errorf("%w: required environment variable %q is missing", errs.ErrInvalidArgument, key)
		}
	}

	rankStr, ok := env["RANK"]
	if !ok {
		return fmt.Errorf("%w: RANK environment variable is missing", errs.ErrInvalidArgument)
	}
	rank, err := strconv.ParseUint(rankStr, 10, 32)
	if err != nil {
		return fmt.Errorf("%w: RANK environment variable must be a valid uint32, got %q", errs.ErrInvalidArgument, rankStr)
	}

	worldSizeStr, ok := env["WORLD_SIZE"]
	if !ok {
		return fmt.Errorf("%w: WORLD_SIZE environment variable is missing", errs.ErrInvalidArgument)
	}
	worldSize, err := strconv.ParseUint(worldSizeStr, 10, 32)
	if err != nil {
		return fmt.Errorf("%w: WORLD_SIZE environment variable must be a valid uint32, got %q", errs.ErrInvalidArgument, worldSizeStr)
	}

	localRankStr, ok := env["LOCAL_RANK"]
	if !ok {
		return fmt.Errorf("%w: LOCAL_RANK environment variable is missing", errs.ErrInvalidArgument)
	}
	localRank, err := strconv.ParseUint(localRankStr, 10, 32)
	if err != nil {
		return fmt.Errorf("%w: LOCAL_RANK environment variable must be a valid uint32, got %q", errs.ErrInvalidArgument, localRankStr)
	}

	masterPortStr, ok := env["MASTER_PORT"]
	if !ok {
		return fmt.Errorf("%w: MASTER_PORT environment variable is missing", errs.ErrInvalidArgument)
	}
	masterPort, err := strconv.ParseUint(masterPortStr, 10, 32)
	if err != nil {
		return fmt.Errorf("%w: MASTER_PORT environment variable must be a valid uint32, got %q", errs.ErrInvalidArgument, masterPortStr)
	}
	if masterPort <= 0 || masterPort > 65535 {
		return fmt.Errorf("%w: MASTER_PORT must be between 1 and 65535, got %d", errs.ErrInvalidArgument, masterPort)
	}

	if rank >= uint64(worldSize) {
		return fmt.Errorf("%w: RANK %d must be less than WORLD_SIZE %d", errs.ErrInvalidArgument, rank, worldSize)
	}
	if localRank >= uint64(worldSize) {
		return fmt.Errorf("%w: LOCAL_RANK %d must be less than WORLD_SIZE %d", errs.ErrInvalidArgument, localRank, worldSize)
	}

	return nil
}

// ParseEnvRankIdentity menguraikan environment variables menjadi RankIdentity.
func ParseEnvRankIdentity(env map[string]string) (RankIdentity, error) {
	rankStr := env["RANK"]
	worldSizeStr := env["WORLD_SIZE"]
	localRankStr := env["LOCAL_RANK"]
	nodeID := env["NODE_ID"]

	if rankStr == "" || worldSizeStr == "" || localRankStr == "" {
		return RankIdentity{}, fmt.Errorf("%w: RANK, WORLD_SIZE, and LOCAL_RANK environment variables are required", errs.ErrInvalidArgument)
	}

	rank, err := strconv.ParseUint(rankStr, 10, 32)
	if err != nil {
		return RankIdentity{}, fmt.Errorf("%w: invalid RANK %q: %w", errs.ErrInvalidArgument, rankStr, err)
	}
	worldSize, err := strconv.ParseUint(worldSizeStr, 10, 32)
	if err != nil {
		return RankIdentity{}, fmt.Errorf("%w: invalid WORLD_SIZE %q: %w", errs.ErrInvalidArgument, worldSizeStr, err)
	}
	localRank, err := strconv.ParseUint(localRankStr, 10, 32)
	if err != nil {
		return RankIdentity{}, fmt.Errorf("%w: invalid LOCAL_RANK %q: %w", errs.ErrInvalidArgument, localRankStr, err)
	}

	if rank >= uint64(worldSize) {
		return RankIdentity{}, fmt.Errorf("%w: RANK %d must be less than WORLD_SIZE %d", errs.ErrInvalidArgument, rank, worldSize)
	}
	if localRank >= uint64(worldSize) {
		return RankIdentity{}, fmt.Errorf("%w: LOCAL_RANK %d must be less than WORLD_SIZE %d", errs.ErrInvalidArgument, localRank, worldSize)
	}

	workersPerNode := uint32(1)
	if nodeID != "" {
		// Hitung workers per node berdasarkan LOCAL_RANK yang sama
		workersPerNode = calculateWorkersPerNode(env)
	}

	return RankIdentity{
		Rank:           uint32(rank),
		LocalRank:      uint32(localRank),
		NodeID:         nodeID,
		WorldSize:      uint32(worldSize),
		NumNodes:       uint32(worldSize) / workersPerNode,
		WorkersPerNode: workersPerNode,
	}, nil
}

// calculateWorkersPerNode menghitung jumlah worker per node berdasarkan environment.
func calculateWorkersPerNode(env map[string]string) uint32 {
	localRankStr := env["LOCAL_RANK"]
	localRank, err := strconv.ParseUint(localRankStr, 10, 32)
	if err != nil {
		return 1
	}
	return uint32(localRank) + 1
}

// BuildTopologyFromEnv membangun Topology dari environment variables.
func BuildTopologyFromEnv(env map[string]string) (*Topology, error) {
	identity, err := ParseEnvRankIdentity(env)
	if err != nil {
		return nil, err
	}

	nodes := make([]Node, 0, identity.NumNodes)
	nodeMap := make(map[string]*Node)

	// Buat node untuk setiap NodeID yang unik
	for rank := uint32(0); rank < identity.WorldSize; rank++ {
		nodeID := identity.NodeID
		if rank == identity.Rank && nodeID == "" {
			nodeID = fmt.Sprintf("node-%d", rank/identity.WorkersPerNode)
		}

		node, ok := nodeMap[nodeID]
		if !ok {
			node = &Node{
				NodeID:   nodeID,
				Hostname: env["HOSTNAME"],
				Workers:  make([]Worker, 0, identity.WorkersPerNode),
			}
			nodeMap[nodeID] = node
			nodes = append(nodes, *node)
		}

		worker := Worker{
			Rank:      rank,
			LocalRank: uint32(rank) % identity.WorkersPerNode,
			WorkerID:  WorkerID(fmt.Sprintf("%s-worker-%d", nodeID, rank)),
		}
		node.Workers = append(node.Workers, worker)
	}

	return &Topology{
		WorldSize:      identity.WorldSize,
		NumNodes:       identity.NumNodes,
		WorkersPerNode: identity.WorkersPerNode,
		Nodes:          nodes,
	}, nil
}

// ValidateTopology memvalidasi topology.
func ValidateTopology(topology *Topology) error {
	if topology == nil {
		return fmt.Errorf("%w: topology is nil", errs.ErrInvalidArgument)
	}
	if topology.WorldSize == 0 {
		return fmt.Errorf("%w: world size must be positive", errs.ErrInvalidArgument)
	}
	if topology.NumNodes == 0 {
		return fmt.Errorf("%w: num nodes must be positive", errs.ErrInvalidArgument)
	}
	if topology.WorkersPerNode == 0 {
		return fmt.Errorf("%w: workers per node must be positive", errs.ErrInvalidArgument)
	}
	if topology.WorldSize != topology.NumNodes*topology.WorkersPerNode {
		return fmt.Errorf("%w: world size %d must equal num nodes %d * workers per node %d",
			errs.ErrInvalidArgument, topology.WorldSize, topology.NumNodes, topology.WorkersPerNode)
	}
	if len(topology.Nodes) != int(topology.NumNodes) {
		return fmt.Errorf("%w: nodes length %d must equal num nodes %d",
			errs.ErrInvalidArgument, len(topology.Nodes), topology.NumNodes)
	}

	rankSet := make(map[uint32]bool)
	localRankSet := make(map[string]map[uint32]bool)

	for _, node := range topology.Nodes {
		if node.NodeID == "" {
			return fmt.Errorf("%w: node ID must not be empty", errs.ErrInvalidArgument)
		}
		if localRankSet[node.NodeID] == nil {
			localRankSet[node.NodeID] = make(map[uint32]bool)
		}

		for _, worker := range node.Workers {
			if rankSet[worker.Rank] {
				return fmt.Errorf("%w: duplicate rank %d", errs.ErrInvalidArgument, worker.Rank)
			}
			rankSet[worker.Rank] = true

			if localRankSet[node.NodeID][worker.LocalRank] {
				return fmt.Errorf("%w: duplicate local rank %d in node %s", errs.ErrInvalidArgument, worker.LocalRank, node.NodeID)
			}
			localRankSet[node.NodeID][worker.LocalRank] = true
		}
	}

	// Pastikan semua rank 0..WorldSize-1 ada
	for rank := uint32(0); rank < topology.WorldSize; rank++ {
		if !rankSet[rank] {
			return fmt.Errorf("%w: rank %d is missing", errs.ErrInvalidArgument, rank)
		}
	}

	return nil
}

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
