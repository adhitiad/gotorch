package distributed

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
