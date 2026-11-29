// Package distributed defines stable run and worker identity contracts.
// Transport, collectives, and worker orchestration are implemented in P10.
package distributed

import (
	"encoding/binary"
	"fmt"
	"strings"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// MessageType identifies the kind of a distributed message.
type MessageType uint8

const (
	// MsgTypeRegister is a worker registration request.
	MsgTypeRegister MessageType = iota + 1
	// MsgTypeRegisterAck is the coordinator's registration acknowledgement.
	MsgTypeRegisterAck
	// MsgTypeHeartbeat is a worker liveness heartbeat.
	MsgTypeHeartbeat
	// MsgTypeHeartbeatAck is the coordinator's heartbeat acknowledgement.
	MsgTypeHeartbeatAck
	// MsgTypeLeave is a worker graceful leave notification.
	MsgTypeLeave
	// MsgTypeLeaveAck is the coordinator's leave acknowledgement.
	MsgTypeLeaveAck
	// MsgTypeCollective is a collective operation request (broadcast, allreduce, etc.).
	MsgTypeCollective
	// MsgTypeCollectiveAck is a collective operation acknowledgement.
	MsgTypeCollectiveAck
	// MsgTypeMembershipUpdate is a membership change broadcast.
	MsgTypeMembershipUpdate
	// MsgTypeError is an error response.
	MsgTypeError
)

// String returns a human-readable message type name.
func (t MessageType) String() string {
	switch t {
	case MsgTypeRegister:
		return "register"
	case MsgTypeRegisterAck:
		return "register_ack"
	case MsgTypeHeartbeat:
		return "heartbeat"
	case MsgTypeHeartbeatAck:
		return "heartbeat_ack"
	case MsgTypeLeave:
		return "leave"
	case MsgTypeLeaveAck:
		return "leave_ack"
	case MsgTypeCollective:
		return "collective"
	case MsgTypeCollectiveAck:
		return "collective_ack"
	case MsgTypeMembershipUpdate:
		return "membership_update"
	case MsgTypeError:
		return "error"
	default:
		return fmt.Sprintf("msg_type(%d)", t)
	}
}

// MaxMessageSize is the maximum allowed payload size for a single message.
// Bounded payloads prevent unbounded memory allocation from hostile peers.
const MaxMessageSize = 1 << 20 // 1 MiB

// Message is the wire schema for all distributed communication.
// Payloads are treated as untrusted and must be validated before use.
type Message struct {
	// Version is the message schema version.
	Version uint32
	// Type identifies the message kind.
	Type MessageType
	// RunID identifies the distributed run.
	RunID RunID
	// WorkerID identifies the sender worker.
	WorkerID WorkerID
	// Rank is the sender's rank in the world.
	Rank uint32
	// Epoch is the sender's world epoch.
	Epoch uint64
	// Sequence is a per-sender monotonic sequence number for duplicate detection.
	Sequence uint64
	// Timestamp is the message send time.
	Timestamp time.Time
	// Payload is the message body. Must not exceed MaxMessageSize.
	Payload []byte
}

// Validate checks message invariants.
func (m *Message) Validate() error {
	if m.Version != 1 {
		return fmt.Errorf("%w: unsupported message version %d", errs.ErrInvalidDistributedID, m.Version)
	}
	if strings.TrimSpace(string(m.RunID)) == "" {
		return fmt.Errorf("%w: run ID is required", errs.ErrInvalidDistributedID)
	}
	if strings.TrimSpace(string(m.WorkerID)) == "" {
		return fmt.Errorf("%w: worker ID is required", errs.ErrInvalidDistributedID)
	}
	if m.Type == 0 {
		return fmt.Errorf("%w: message type must be set", errs.ErrInvalidDistributedID)
	}
	if len(m.Payload) > MaxMessageSize {
		return fmt.Errorf("%w: payload too large: %d bytes (max %d)", errs.ErrInvalidDistributedID, len(m.Payload), MaxMessageSize)
	}
	return nil
}

// MarshalBinary serializes the message to a binary wire format.
// Format: [version:4][type:1][run_id_len:2][run_id][worker_id_len:2][worker_id]
//
//	[rank:4][epoch:8][sequence:8][timestamp:8][payload_len:4][payload]
func (m *Message) MarshalBinary() ([]byte, error) {
	if err := m.Validate(); err != nil {
		return nil, err
	}

	runIDBytes := []byte(m.RunID)
	workerIDBytes := []byte(m.WorkerID)
	payloadLen := len(m.Payload)

	buf := make([]byte, 0, 4+1+2+len(runIDBytes)+2+len(workerIDBytes)+4+8+8+8+4+payloadLen)

	buf = binary.LittleEndian.AppendUint32(buf, m.Version)
	buf = append(buf, byte(m.Type))
	buf = binary.LittleEndian.AppendUint16(buf, uint16(len(runIDBytes)))
	buf = append(buf, runIDBytes...)
	buf = binary.LittleEndian.AppendUint16(buf, uint16(len(workerIDBytes)))
	buf = append(buf, workerIDBytes...)
	buf = binary.LittleEndian.AppendUint32(buf, m.Rank)
	buf = binary.LittleEndian.AppendUint64(buf, m.Epoch)
	buf = binary.LittleEndian.AppendUint64(buf, m.Sequence)
	buf = binary.LittleEndian.AppendUint64(buf, uint64(m.Timestamp.UnixNano()))
	buf = binary.LittleEndian.AppendUint32(buf, uint32(payloadLen))
	buf = append(buf, m.Payload...)

	return buf, nil
}

// UnmarshalBinary deserializes a message from binary wire format.
func (m *Message) UnmarshalBinary(data []byte) error {
	if len(data) < 4+1+2+2+4+8+8+8+4 {
		return fmt.Errorf("%w: message too short", errs.ErrInvalidSerialization)
	}

	offset := 0
	m.Version = binary.LittleEndian.Uint32(data[offset:])
	offset += 4

	m.Type = MessageType(data[offset])
	offset += 1

	runIDLen := int(binary.LittleEndian.Uint16(data[offset:]))
	offset += 2
	if len(data)-offset < runIDLen {
		return fmt.Errorf("%w: truncated run ID", errs.ErrInvalidSerialization)
	}
	m.RunID = RunID(data[offset : offset+runIDLen])
	offset += runIDLen

	workerIDLen := int(binary.LittleEndian.Uint16(data[offset:]))
	offset += 2
	if len(data)-offset < workerIDLen {
		return fmt.Errorf("%w: truncated worker ID", errs.ErrInvalidSerialization)
	}
	m.WorkerID = WorkerID(data[offset : offset+workerIDLen])
	offset += workerIDLen

	m.Rank = binary.LittleEndian.Uint32(data[offset:])
	offset += 4
	m.Epoch = binary.LittleEndian.Uint64(data[offset:])
	offset += 8
	m.Sequence = binary.LittleEndian.Uint64(data[offset:])
	offset += 8
	m.Timestamp = time.Unix(0, int64(binary.LittleEndian.Uint64(data[offset:])))
	offset += 8

	payloadLen := int(binary.LittleEndian.Uint32(data[offset:]))
	offset += 4
	if len(data)-offset < payloadLen {
		return fmt.Errorf("%w: truncated payload", errs.ErrInvalidSerialization)
	}
	m.Payload = make([]byte, payloadLen)
	copy(m.Payload, data[offset:offset+payloadLen])

	return m.Validate()
}

// CollectiveType identifies a collective operation within MsgTypeCollective.
type CollectiveType uint8

const (
	// CollectiveTypeBroadcast is a one-to-all broadcast.
	CollectiveTypeBroadcast CollectiveType = iota + 1
	// CollectiveTypeAllReduce is an all-to-all reduction.
	CollectiveTypeAllReduce
	// CollectiveTypeAllGather is an all-to-all gather.
	CollectiveTypeAllGather
	// CollectiveTypeReduceScatter is a reduce-scatter operation.
	CollectiveTypeReduceScatter
)

// String returns a human-readable collective type name.
func (c CollectiveType) String() string {
	switch c {
	case CollectiveTypeBroadcast:
		return "broadcast"
	case CollectiveTypeAllReduce:
		return "all_reduce"
	case CollectiveTypeAllGather:
		return "all_gather"
	case CollectiveTypeReduceScatter:
		return "reduce_scatter"
	default:
		return fmt.Sprintf("collective(%d)", c)
	}
}
