// Package distributed defines stable run and worker identity contracts.
// Transport, collectives, and worker orchestration are implemented in P10.
package distributed

import (
	"fmt"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// RunID uniquely identifies one distributed training run.
type RunID string

// WorkerID uniquely identifies one worker within a run.
type WorkerID string

// WorldID identifies one distributed world (run + epoch combination).
type WorldID struct {
	RunID     RunID
	Epoch     uint64
	WorldSize uint32
}

// String returns a human-readable world ID.
func (w WorldID) String() string {
	return string(w.RunID) + "@" + fmt.Sprint(w.Epoch)
}

// MemberState is the lifecycle state of a worker member.
type MemberState uint8

const (
	// MemberStateInit is the initial state before registration.
	MemberStateInit MemberState = iota
	// MemberStateRegistering means the worker is registering with the coordinator.
	MemberStateRegistering
	// MemberStateRegistered means the worker is registered and waiting for activation.
	MemberStateRegistered
	// MemberStateReady means the worker is registered and waiting for the world to form.
	MemberStateReady
	// MemberStateActive means the world is formed and the worker participates in collectives.
	MemberStateActive
	// MemberStateShuttingDown means the worker is leaving the world gracefully.
	MemberStateShuttingDown
	// MemberStateTerminated means the worker has left the world.
	MemberStateTerminated
	// MemberStateLeft means the worker has gracefully left the world.
	MemberStateLeft
	// MemberStateFailed means the worker has crashed or timed out.
	MemberStateFailed
)

// String returns a human-readable member state.
func (s MemberState) String() string {
	switch s {
	case MemberStateInit:
		return "init"
	case MemberStateRegistering:
		return "registering"
	case MemberStateRegistered:
		return "registered"
	case MemberStateReady:
		return "ready"
	case MemberStateActive:
		return "active"
	case MemberStateShuttingDown:
		return "shutting_down"
	case MemberStateTerminated:
		return "terminated"
	case MemberStateLeft:
		return "left"
	case MemberStateFailed:
		return "failed"
	default:
		return fmt.Sprintf("member_state(%d)", s)
	}
}

// Member is one registered worker in a distributed world.
type Member struct {
	Identity
	State MemberState
	// JoinedAt is when the worker joined the current epoch.
	JoinedAt time.Time
	// LastSeen is the last time the worker was observed alive.
	LastSeen time.Time
}

// Membership tracks the set of workers in one world epoch.
type Membership struct {
	mu      sync.RWMutex
	worldID WorldID
	members map[WorkerID]*Member
	byRank  map[uint32]*Member
	version uint64
}

// NewMembership creates an empty membership for one world.
func NewMembership(worldID WorldID) *Membership {
	return &Membership{
		worldID: worldID,
		members: make(map[WorkerID]*Member),
		byRank:  make(map[uint32]*Member),
	}
}

// WorldID returns the world identifier.
func (m *Membership) WorldID() WorldID {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.worldID
}

// Version returns the current membership version (increments on every change).
func (m *Membership) Version() uint64 {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.version
}

// Len returns the number of members.
func (m *Membership) Len() int {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return len(m.members)
}

// Members returns a copy of all members sorted by rank.
func (m *Membership) Members() []*Member {
	m.mu.RLock()
	defer m.mu.RUnlock()
	result := make([]*Member, 0, len(m.members))
	for _, member := range m.members {
		memberCopy := *member
		result = append(result, &memberCopy)
	}
	// Sort by rank for deterministic output.
	for i := 0; i < len(result); i++ {
		for j := i + 1; j < len(result); j++ {
			if result[j].Rank < result[i].Rank {
				result[i], result[j] = result[j], result[i]
			}
		}
	}
	return result
}

// Member returns a copy of the member with the given worker ID, or nil if
// not found. The copy is safe for callers to read after the lock is released;
// mutating it does not change internal state.
func (m *Membership) Member(workerID WorkerID) *Member {
	m.mu.RLock()
	defer m.mu.RUnlock()
	member := m.members[workerID]
	if member == nil {
		return nil
	}
	memberCopy := *member
	return &memberCopy
}

// MemberByRank returns a copy of the member with the given rank, or nil if
// not found. See Member for copy semantics.
func (m *Membership) MemberByRank(rank uint32) *Member {
	m.mu.RLock()
	defer m.mu.RUnlock()
	member := m.byRank[rank]
	if member == nil {
		return nil
	}
	memberCopy := *member
	return &memberCopy
}

// Register adds or updates a member. Returns true if the member is new.
func (m *Membership) Register(identity Identity) (bool, error) {
	m.mu.Lock()
	defer m.mu.Unlock()

	if RunID(identity.RunID) != m.worldID.RunID {
		return false, fmt.Errorf("%w: run ID mismatch: expected %q, got %q", errs.ErrInvalidDistributedID, m.worldID.RunID, identity.RunID)
	}
	if identity.Epoch != m.worldID.Epoch {
		return false, fmt.Errorf("%w: epoch mismatch: expected %d, got %d", errs.ErrInvalidDistributedID, m.worldID.Epoch, identity.Epoch)
	}
	if identity.WorldSize != m.worldID.WorldSize {
		return false, fmt.Errorf("%w: world size mismatch: expected %d, got %d", errs.ErrInvalidDistributedID, m.worldID.WorldSize, identity.WorldSize)
	}
	if err := identity.Validate(); err != nil {
		return false, err
	}

	now := time.Now()
	workerID := WorkerID(identity.WorkerID)
	if existing, ok := m.members[workerID]; ok {
		if occupant, taken := m.byRank[identity.Rank]; taken && occupant != existing {
			return false, fmt.Errorf("%w: rank %d already taken", errs.ErrInvalidDistributedID, identity.Rank)
		}
		// Rejoin setelah kegagalan: identitas yang sama persis (termasuk
		// rank) menghidupkan kembali member terminal menjadi ready.
		if existing.State == MemberStateFailed || existing.State == MemberStateTerminated {
			if existing.Rank != identity.Rank {
				return false, fmt.Errorf("%w: rejoining worker %q must keep rank %d", errs.ErrInvalidDistributedID, identity.WorkerID, existing.Rank)
			}
			existing.Identity = identity
			existing.LastSeen = now
			existing.State = MemberStateReady
			m.version++
			return false, nil
		}
		oldRank := existing.Rank
		// Re-registration: update state to ready if it was init or registering.
		existing.Identity = identity
		existing.LastSeen = now
		if oldRank != identity.Rank {
			delete(m.byRank, oldRank)
			m.byRank[identity.Rank] = existing
		}
		if existing.State == MemberStateInit || existing.State == MemberStateRegistering {
			existing.State = MemberStateReady
		}
		m.version++
		return false, nil
	}
	if _, taken := m.byRank[identity.Rank]; taken {
		return false, fmt.Errorf("%w: rank %d already taken", errs.ErrInvalidDistributedID, identity.Rank)
	}

	member := &Member{
		Identity: identity,
		State:    MemberStateReady,
		JoinedAt: now,
		LastSeen: now,
	}
	m.members[workerID] = member
	m.byRank[identity.Rank] = member
	m.version++
	return true, nil
}

// Leave removes a member by worker ID. Returns true if removed.
func (m *Membership) Leave(workerID WorkerID) bool {
	m.mu.Lock()
	defer m.mu.Unlock()

	member, ok := m.members[workerID]
	if !ok {
		return false
	}
	member.State = MemberStateTerminated
	delete(m.members, workerID)
	delete(m.byRank, member.Rank)
	m.version++
	return true
}

// SetState changes the state of a member. Returns false if not found.
func (m *Membership) SetState(workerID WorkerID, state MemberState) bool {
	m.mu.Lock()
	defer m.mu.Unlock()

	member, ok := m.members[workerID]
	if !ok {
		return false
	}
	member.State = state
	member.LastSeen = time.Now()
	m.version++
	return true
}

// SetWorldEpoch advances the epoch and resets live members to ready
// state. All existing members are kept but their epoch is updated.
// Terminal or leaving members (Failed/Terminated/Left/ShuttingDown)
// keep their state: advancing the epoch must not resurrect a dead
// worker into Ready (which would make IsComplete report a full
// world with a dead member).
func (m *Membership) SetWorldEpoch(epoch uint64) {
	m.mu.Lock()
	defer m.mu.Unlock()

	m.worldID.Epoch = epoch
	for _, member := range m.members {
		member.Identity.Epoch = epoch
		switch member.State {
		case MemberStateFailed, MemberStateTerminated, MemberStateLeft, MemberStateShuttingDown:
			// Keadaan terminal/meninggalkan: tidak dihidupkan kembali.
		default:
			member.State = MemberStateReady
		}
	}
	m.version++
}

// Snapshot returns an Identity slice suitable for ValidateMembership.
func (m *Membership) Snapshot() []Identity {
	m.mu.RLock()
	defer m.mu.RUnlock()
	result := make([]Identity, 0, len(m.members))
	for _, member := range m.members {
		result = append(result, member.Identity)
	}
	return result
}

// IsComplete reports whether all ranks [0, WorldSize) are filled and ready.
func (m *Membership) IsComplete() bool {
	m.mu.RLock()
	defer m.mu.RUnlock()

	if m.worldID.WorldSize == 0 {
		return false
	}
	if uint64(len(m.members)) != uint64(m.worldID.WorldSize) {
		return false
	}
	for _, member := range m.members {
		if member.State != MemberStateReady && member.State != MemberStateActive {
			return false
		}
	}
	return true
}

// WorldSize returns the configured world size.
func (m *Membership) WorldSize() uint32 {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.worldID.WorldSize
}

// StateMachine is a distributed worker state machine. Valid transitions:
//
//	init -> registering -> ready -> active -> shutting_down -> terminated
//	ready -> shutting_down -> terminated (graceful leave before active)
//	active -> terminated (crash/restart path)
type StateMachine struct {
	mu    sync.Mutex
	state MemberState
}

// NewStateMachine creates a state machine in the init state.
func NewStateMachine() *StateMachine {
	return &StateMachine{state: MemberStateInit}
}

// State returns the current state.
func (s *StateMachine) State() MemberState {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.state
}

// Transition attempts to move from from to to. Returns false if the transition
// is not allowed from the current state.
func (s *StateMachine) Transition(from, to MemberState) bool {
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.state != from {
		return false
	}
	if !allowedTransition(from, to) {
		return false
	}
	s.state = to
	return true
}

// CanTransition reports whether a transition from from to to is allowed.
func CanTransition(from, to MemberState) bool {
	return allowedTransition(from, to)
}

func allowedTransition(from, to MemberState) bool {
	switch from {
	case MemberStateInit:
		return to == MemberStateRegistering
	case MemberStateRegistering:
		return to == MemberStateRegistered || to == MemberStateTerminated
	case MemberStateRegistered:
		return to == MemberStateReady || to == MemberStateShuttingDown || to == MemberStateTerminated
	case MemberStateReady:
		return to == MemberStateActive || to == MemberStateShuttingDown || to == MemberStateTerminated
	case MemberStateActive:
		return to == MemberStateShuttingDown || to == MemberStateTerminated
	case MemberStateShuttingDown:
		return to == MemberStateTerminated || to == MemberStateLeft
	case MemberStateTerminated:
		return false
	case MemberStateLeft:
		return false
	case MemberStateFailed:
		return false
	default:
		return false
	}
}
