package distributed

import (
	"errors"
	"os"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestRankIdentityString(t *testing.T) {
	id := RankIdentity{
		Rank:           3,
		LocalRank:      1,
		NodeID:         "node-1",
		WorldSize:      8,
		NumNodes:       2,
		WorkersPerNode: 4,
	}
	s := id.String()
	if s == "" {
		t.Fatal("String() should not be empty")
	}
}

func TestRankIdentityIsSameNode(t *testing.T) {
	id1 := RankIdentity{NodeID: "node-1"}
	id2 := RankIdentity{NodeID: "node-1"}
	id3 := RankIdentity{NodeID: "node-2"}

	if !id1.IsSameNode(id2) {
		t.Fatal("same node should return true")
	}
	if id1.IsSameNode(id3) {
		t.Fatal("different node should return false")
	}
}

func TestRankIdentityIsLocalRankZero(t *testing.T) {
	id := RankIdentity{LocalRank: 0}
	if !id.IsLocalRankZero() {
		t.Fatal("local rank 0 should be local rank zero")
	}

	id.LocalRank = 1
	if id.IsLocalRankZero() {
		t.Fatal("local rank 1 should not be local rank zero")
	}
}

func TestRankIdentityIsWorldRankZero(t *testing.T) {
	id := RankIdentity{Rank: 0}
	if !id.IsWorldRankZero() {
		t.Fatal("rank 0 should be world rank zero")
	}

	id.Rank = 1
	if id.IsWorldRankZero() {
		t.Fatal("rank 1 should not be world rank zero")
	}
}

func TestRankIdentityIsDistributed(t *testing.T) {
	id := RankIdentity{WorldSize: 1}
	if id.IsDistributed() {
		t.Fatal("world size 1 should not be distributed")
	}

	id.WorldSize = 2
	if !id.IsDistributed() {
		t.Fatal("world size 2 should be distributed")
	}
}

func TestRankIdentityIsMultiNode(t *testing.T) {
	id := RankIdentity{NumNodes: 1}
	if id.IsMultiNode() {
		t.Fatal("1 node should not be multi node")
	}

	id.NumNodes = 2
	if !id.IsMultiNode() {
		t.Fatal("2 nodes should be multi node")
	}
}

func TestRankIdentityNeighborRanks(t *testing.T) {
	id := RankIdentity{Rank: 0, WorldSize: 4}
	neighbors := id.NeighborRanks()
	if len(neighbors) != 1 || neighbors[0] != 1 {
		t.Fatalf("rank 0 neighbors = %v, want [1]", neighbors)
	}

	id = RankIdentity{Rank: 2, WorldSize: 4}
	neighbors = id.NeighborRanks()
	if len(neighbors) != 2 || neighbors[0] != 1 || neighbors[1] != 3 {
		t.Fatalf("rank 2 neighbors = %v, want [1 3]", neighbors)
	}

	id = RankIdentity{Rank: 3, WorldSize: 4}
	neighbors = id.NeighborRanks()
	if len(neighbors) != 1 || neighbors[0] != 2 {
		t.Fatalf("rank 3 neighbors = %v, want [2]", neighbors)
	}
}

func TestRankIdentityPeerRanks(t *testing.T) {
	id := RankIdentity{Rank: 0, WorldSize: 3}
	peers := id.PeerRanks()
	if len(peers) != 2 || peers[0] != 1 || peers[1] != 2 {
		t.Fatalf("rank 0 peers = %v, want [1 2]", peers)
	}

	id = RankIdentity{Rank: 1, WorldSize: 3}
	peers = id.PeerRanks()
	if len(peers) != 2 || peers[0] != 0 || peers[1] != 2 {
		t.Fatalf("rank 1 peers = %v, want [0 2]", peers)
	}
}

func TestRankIdentityNodeRanks(t *testing.T) {
	id := RankIdentity{Rank: 0, WorldSize: 8, WorkersPerNode: 4}
	ranks := id.NodeRanks()
	if len(ranks) != 4 || ranks[0] != 0 || ranks[1] != 1 || ranks[2] != 2 || ranks[3] != 3 {
		t.Fatalf("rank 0 node ranks = %v, want [0 1 2 3]", ranks)
	}

	id = RankIdentity{Rank: 5, WorldSize: 8, WorkersPerNode: 4}
	ranks = id.NodeRanks()
	if len(ranks) != 4 || ranks[0] != 4 || ranks[1] != 5 || ranks[2] != 6 || ranks[3] != 7 {
		t.Fatalf("rank 5 node ranks = %v, want [4 5 6 7]", ranks)
	}
}

func TestRankIdentityCrossNodeRanks(t *testing.T) {
	id := RankIdentity{Rank: 0, WorldSize: 8, WorkersPerNode: 4}
	ranks := id.CrossNodeRanks()
	if len(ranks) != 4 || ranks[0] != 4 || ranks[1] != 5 || ranks[2] != 6 || ranks[3] != 7 {
		t.Fatalf("rank 0 cross node ranks = %v, want [4 5 6 7]", ranks)
	}

	id = RankIdentity{Rank: 5, WorldSize: 8, WorkersPerNode: 4}
	ranks = id.CrossNodeRanks()
	if len(ranks) != 4 || ranks[0] != 0 || ranks[1] != 1 || ranks[2] != 2 || ranks[3] != 3 {
		t.Fatalf("rank 5 cross node ranks = %v, want [0 1 2 3]", ranks)
	}
}

func TestDefaultProcessLaunchConfig(t *testing.T) {
	c := DefaultProcessLaunchConfig()
	if c.NumNodes != 1 {
		t.Fatalf("default num nodes = %d, want 1", c.NumNodes)
	}
	if c.WorkersPerNode != 1 {
		t.Fatalf("default workers per node = %d, want 1", c.WorkersPerNode)
	}
	if c.MasterAddr != "127.0.0.1" {
		t.Fatalf("default master addr = %q, want 127.0.0.1", c.MasterAddr)
	}
	if c.MasterPort != 29500 {
		t.Fatalf("default master port = %d, want 29500", c.MasterPort)
	}
	if c.MasterRank != 0 {
		t.Fatalf("default master rank = %d, want 0", c.MasterRank)
	}
	if c.Backend != "tcp" {
		t.Fatalf("default backend = %q, want tcp", c.Backend)
	}
}

func TestProcessLaunchConfigValidate(t *testing.T) {
	// Valid config
	c := DefaultProcessLaunchConfig()
	if err := c.Validate(); err != nil {
		t.Fatalf("default config should be valid: %v", err)
	}

	// Zero num nodes
	c2 := DefaultProcessLaunchConfig()
	c2.NumNodes = 0
	err := c2.Validate()
	if err == nil {
		t.Fatal("zero num nodes should fail")
	}
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument, got %v", err)
	}

	// Zero workers per node
	c3 := DefaultProcessLaunchConfig()
	c3.WorkersPerNode = 0
	err = c3.Validate()
	if err == nil {
		t.Fatal("zero workers per node should fail")
	}

	// Invalid master port
	c4 := DefaultProcessLaunchConfig()
	c4.MasterPort = 0
	err = c4.Validate()
	if err == nil {
		t.Fatal("zero master port should fail")
	}

	c5 := DefaultProcessLaunchConfig()
	c5.MasterPort = 65536
	err = c5.Validate()
	if err == nil {
		t.Fatal("port 65536 should fail")
	}

	// Invalid master rank
	c6 := DefaultProcessLaunchConfig()
	c6.NumNodes = 1
	c6.WorkersPerNode = 1
	c6.MasterRank = 1
	err = c6.Validate()
	if err == nil {
		t.Fatal("master rank 1 with world size 1 should fail")
	}

	// Empty master addr
	c7 := DefaultProcessLaunchConfig()
	c7.MasterAddr = ""
	err = c7.Validate()
	if err == nil {
		t.Fatal("empty master addr should fail")
	}

	// Empty backend
	c8 := DefaultProcessLaunchConfig()
	c8.Backend = ""
	err = c8.Validate()
	if err == nil {
		t.Fatal("empty backend should fail")
	}
}

func TestProcessLaunchConfigWorldSize(t *testing.T) {
	c := DefaultProcessLaunchConfig()
	if c.WorldSize() != 1 {
		t.Fatalf("default world size = %d, want 1", c.WorldSize())
	}

	c.NumNodes = 2
	c.WorkersPerNode = 4
	if c.WorldSize() != 8 {
		t.Fatalf("world size = %d, want 8", c.WorldSize())
	}
}

func TestEnvironmentValidator(t *testing.T) {
	v := NewEnvironmentValidator()
	var err error

	// Valid env
	env := map[string]string{
		"RANK":        "0",
		"WORLD_SIZE":  "4",
		"LOCAL_RANK":  "0",
		"MASTER_ADDR": "127.0.0.1",
		"MASTER_PORT": "29500",
	}
	err = v.ValidateEnv(env)
	if err != nil {
		t.Fatalf("valid env should pass: %v", err)
	}

	// Missing RANK
	env2 := map[string]string{
		"WORLD_SIZE":  "4",
		"LOCAL_RANK":  "0",
		"MASTER_ADDR": "127.0.0.1",
		"MASTER_PORT": "29500",
	}
	err = v.ValidateEnv(env2)
	if err == nil {
		t.Fatal("missing RANK should fail")
	}
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument, got %v", err)
	}

	// Invalid RANK
	env3 := map[string]string{
		"RANK":        "abc",
		"WORLD_SIZE":  "4",
		"LOCAL_RANK":  "0",
		"MASTER_ADDR": "127.0.0.1",
		"MASTER_PORT": "29500",
	}
	err = v.ValidateEnv(env3)
	if err == nil {
		t.Fatal("invalid RANK should fail")
	}

	// Invalid WORLD_SIZE
	env4 := map[string]string{
		"RANK":        "0",
		"WORLD_SIZE":  "abc",
		"LOCAL_RANK":  "0",
		"MASTER_ADDR": "127.0.0.1",
		"MASTER_PORT": "29500",
	}
	err = v.ValidateEnv(env4)
	if err == nil {
		t.Fatal("invalid WORLD_SIZE should fail")
	}

	// Invalid MASTER_PORT
	env5 := map[string]string{
		"RANK":        "0",
		"WORLD_SIZE":  "4",
		"LOCAL_RANK":  "0",
		"MASTER_ADDR": "127.0.0.1",
		"MASTER_PORT": "abc",
	}
	err = v.ValidateEnv(env5)
	if err == nil {
		t.Fatal("invalid MASTER_PORT should fail")
	}

	// RANK >= WORLD_SIZE
	env6 := map[string]string{
		"RANK":        "5",
		"WORLD_SIZE":  "4",
		"LOCAL_RANK":  "0",
		"MASTER_ADDR": "127.0.0.1",
		"MASTER_PORT": "29500",
	}
	err = v.ValidateEnv(env6)
	if err == nil {
		t.Fatal("RANK >= WORLD_SIZE should fail")
	}
}

func TestParseEnvRankIdentity(t *testing.T) {
	env := map[string]string{
		"RANK":       "3",
		"WORLD_SIZE": "8",
		"LOCAL_RANK": "3",
		"NODE_ID":    "node-1",
	}
	id, err := ParseEnvRankIdentity(env)
	if err != nil {
		t.Fatalf("parse env: %v", err)
	}
	if id.Rank != 3 {
		t.Fatalf("rank = %d, want 3", id.Rank)
	}
	if id.LocalRank != 3 {
		t.Fatalf("local rank = %d, want 3", id.LocalRank)
	}
	if id.NodeID != "node-1" {
		t.Fatalf("node ID = %q, want node-1", id.NodeID)
	}
	if id.WorldSize != 8 {
		t.Fatalf("world size = %d, want 8", id.WorldSize)
	}

	// Missing RANK
	env2 := map[string]string{
		"WORLD_SIZE": "4",
		"LOCAL_RANK": "0",
	}
	if _, err := ParseEnvRankIdentity(env2); err == nil {
		t.Fatal("missing RANK should fail")
	}
}

func TestBuildTopologyFromConfig(t *testing.T) {
	config := DefaultProcessLaunchConfig()
	config.NumNodes = 2
	config.WorkersPerNode = 4

	topology, err := BuildTopologyFromConfig(config)
	if err != nil {
		t.Fatalf("build topology: %v", err)
	}
	if topology.WorldSize != 8 {
		t.Fatalf("world size = %d, want 8", topology.WorldSize)
	}
	if topology.NumNodes != 2 {
		t.Fatalf("num nodes = %d, want 2", topology.NumNodes)
	}
	if topology.WorkersPerNode != 4 {
		t.Fatalf("workers per node = %d, want 4", topology.WorkersPerNode)
	}
	if len(topology.Nodes) != 2 {
		t.Fatalf("nodes length = %d, want 2", len(topology.Nodes))
	}

	// Check node 0 has 4 workers
	if len(topology.Nodes[0].Workers) != 4 {
		t.Fatalf("node 0 workers = %d, want 4", len(topology.Nodes[0].Workers))
	}

	// Check rank 0 is in node 0
	if topology.Nodes[0].Workers[0].Rank != 0 {
		t.Fatalf("first worker rank = %d, want 0", topology.Nodes[0].Workers[0].Rank)
	}

	// Check rank 4 is in node 1
	if topology.Nodes[1].Workers[0].Rank != 4 {
		t.Fatalf("node 1 first worker rank = %d, want 4", topology.Nodes[1].Workers[0].Rank)
	}
}

func TestValidateTopology(t *testing.T) {
	var err error
	topology := &Topology{
		WorldSize:      4,
		NumNodes:       2,
		WorkersPerNode: 2,
		Nodes: []Node{
			{
				NodeID: "node-0",
				Workers: []Worker{
					{Rank: 0, LocalRank: 0, WorkerID: "node-0-worker-0"},
					{Rank: 1, LocalRank: 1, WorkerID: "node-0-worker-1"},
				},
			},
			{
				NodeID: "node-1",
				Workers: []Worker{
					{Rank: 2, LocalRank: 0, WorkerID: "node-1-worker-0"},
					{Rank: 3, LocalRank: 1, WorkerID: "node-1-worker-1"},
				},
			},
		},
	}
	if err := ValidateTopology(topology); err != nil {
		t.Fatalf("valid topology should pass: %v", err)
	}

	// Nil topology
	err = ValidateTopology(nil)
	if err == nil {
		t.Fatal("nil topology should fail")
	}
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument, got %v", err)
	}

	// Zero world size
	topology2 := &Topology{
		WorldSize:      0,
		NumNodes:       0,
		WorkersPerNode: 0,
		Nodes:          []Node{},
	}
	if err := ValidateTopology(topology2); err == nil {
		t.Fatal("zero world size should fail")
	}

	// World size mismatch
	topology3 := &Topology{
		WorldSize:      5,
		NumNodes:       2,
		WorkersPerNode: 2,
		Nodes: []Node{
			{
				NodeID: "node-0",
				Workers: []Worker{
					{Rank: 0, LocalRank: 0},
					{Rank: 1, LocalRank: 1},
				},
			},
			{
				NodeID: "node-1",
				Workers: []Worker{
					{Rank: 2, LocalRank: 0},
					{Rank: 3, LocalRank: 1},
				},
			},
		},
	}
	if err := ValidateTopology(topology3); err == nil {
		t.Fatal("world size mismatch should fail")
	}

	// Duplicate rank
	topology4 := &Topology{
		WorldSize:      4,
		NumNodes:       2,
		WorkersPerNode: 2,
		Nodes: []Node{
			{
				NodeID: "node-0",
				Workers: []Worker{
					{Rank: 0, LocalRank: 0},
					{Rank: 0, LocalRank: 1}, // duplicate rank
				},
			},
			{
				NodeID: "node-1",
				Workers: []Worker{
					{Rank: 2, LocalRank: 0},
					{Rank: 3, LocalRank: 1},
				},
			},
		},
	}
	if err := ValidateTopology(topology4); err == nil {
		t.Fatal("duplicate rank should fail")
	}

	// Missing rank
	topology5 := &Topology{
		WorldSize:      4,
		NumNodes:       2,
		WorkersPerNode: 2,
		Nodes: []Node{
			{
				NodeID: "node-0",
				Workers: []Worker{
					{Rank: 0, LocalRank: 0},
					{Rank: 1, LocalRank: 1},
				},
			},
			{
				NodeID: "node-1",
				Workers: []Worker{
					{Rank: 2, LocalRank: 0},
					// Missing rank 3
				},
			},
		},
	}
	if err := ValidateTopology(topology5); err == nil {
		t.Fatal("missing rank should fail")
	}
}

func TestRankFromEnvironment(t *testing.T) {
	// Set environment variables
	os.Setenv("RANK", "2")
	os.Setenv("WORLD_SIZE", "8")
	os.Setenv("LOCAL_RANK", "2")
	os.Setenv("NODE_ID", "node-1")
	defer func() {
		os.Unsetenv("RANK")
		os.Unsetenv("WORLD_SIZE")
		os.Unsetenv("LOCAL_RANK")
		os.Unsetenv("NODE_ID")
	}()

	id, err := RankFromEnvironment()
	if err != nil {
		t.Fatalf("rank from env: %v", err)
	}
	if id.Rank != 2 {
		t.Fatalf("rank = %d, want 2", id.Rank)
	}
	if id.WorldSize != 8 {
		t.Fatalf("world size = %d, want 8", id.WorldSize)
	}
	if id.LocalRank != 2 {
		t.Fatalf("local rank = %d, want 2", id.LocalRank)
	}
	if id.NodeID != "node-1" {
		t.Fatalf("node ID = %q, want node-1", id.NodeID)
	}
}
