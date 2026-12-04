// Package distributed defines stable run and worker identity contracts.
// Transport, collectives, and worker orchestration are implemented in P10.
package distributed

import (
	"encoding/binary"
	"fmt"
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
	if m == nil {
		return fmt.Errorf("%w: nil message", errs.ErrInvalidDistributedID)
	}
	if m.Version != 1 {
		return fmt.Errorf("%w: unsupported message version %d", errs.ErrInvalidDistributedID, m.Version)
	}
	if err := validateIDString(string(m.RunID), "run ID"); err != nil {
		return err
	}
	if err := validateIDString(string(m.WorkerID), "worker ID"); err != nil {
		return err
	}
	if m.Type == 0 || m.Type > MsgTypeError {
		return fmt.Errorf("%w: message type %d is not supported", errs.ErrInvalidDistributedID, m.Type)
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
// Setiap field dibaca dengan pemeriksaan batas sebelum alokasi, dan receiver
// hanya diubah setelah seluruh wire format tervalidasi.
func (m *Message) UnmarshalBinary(data []byte) error {
	if m == nil {
		return fmt.Errorf("%w: nil message", errs.ErrInvalidArgument)
	}
	offset := 0
	chunk := func(size int) ([]byte, error) {
		if size < 0 || size > len(data)-offset {
			return nil, fmt.Errorf("%w: truncated message field", errs.ErrInvalidSerialization)
		}
		result := data[offset : offset+size]
		offset += size
		return result, nil
	}

	versionBytes, err := chunk(4)
	if err != nil {
		return err
	}
	version := binary.LittleEndian.Uint32(versionBytes)

	typeBytes, err := chunk(1)
	if err != nil {
		return err
	}
	messageType := MessageType(typeBytes[0])

	runIDLenBytes, err := chunk(2)
	if err != nil {
		return err
	}
	runIDBytes, err := chunk(int(binary.LittleEndian.Uint16(runIDLenBytes)))
	if err != nil {
		return fmt.Errorf("%w: truncated run ID", err)
	}
	workerIDLenBytes, err := chunk(2)
	if err != nil {
		return err
	}
	workerIDBytes, err := chunk(int(binary.LittleEndian.Uint16(workerIDLenBytes)))
	if err != nil {
		return fmt.Errorf("%w: truncated worker ID", err)
	}

	rankBytes, err := chunk(4)
	if err != nil {
		return err
	}
	epochBytes, err := chunk(8)
	if err != nil {
		return err
	}
	sequenceBytes, err := chunk(8)
	if err != nil {
		return err
	}
	timestampBytes, err := chunk(8)
	if err != nil {
		return err
	}
	payloadLenBytes, err := chunk(4)
	if err != nil {
		return err
	}
	declaredPayload := binary.LittleEndian.Uint32(payloadLenBytes)
	if int64(declaredPayload) > MaxMessageSize {
		return &ResourceLimitError{
			Limit:   "message_wire_payload_bytes",
			Actual:  int64(declaredPayload),
			Allowed: MaxMessageSize,
		}
	}
	payloadBytes, err := chunk(int(declaredPayload))
	if err != nil {
		return fmt.Errorf("%w: truncated payload", err)
	}
	if offset != len(data) {
		return fmt.Errorf("%w: trailing bytes after message payload", errs.ErrInvalidSerialization)
	}

	decoded := &Message{
		Version:   version,
		Type:      messageType,
		RunID:     RunID(append([]byte(nil), runIDBytes...)),
		WorkerID:  WorkerID(append([]byte(nil), workerIDBytes...)),
		Rank:      binary.LittleEndian.Uint32(rankBytes),
		Epoch:     binary.LittleEndian.Uint64(epochBytes),
		Sequence:  binary.LittleEndian.Uint64(sequenceBytes),
		Timestamp: time.Unix(0, int64(binary.LittleEndian.Uint64(timestampBytes))),
		Payload:   append([]byte(nil), payloadBytes...),
	}
	if err := decoded.Validate(); err != nil {
		return err
	}
	*m = *decoded
	return nil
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
	// CollectiveTypeReduce is a reduction whose result is delivered to one root rank.
	CollectiveTypeReduce
	// CollectiveTypeBarrier is a synchronization-only operation.
	CollectiveTypeBarrier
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
	case CollectiveTypeReduce:
		return "reduce"
	case CollectiveTypeBarrier:
		return "barrier"
	default:
		return fmt.Sprintf("collective(%d)", c)
	}
}
