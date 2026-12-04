package distributed

import (
	"errors"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

func fuzzMessageSeed() []byte {
	msg := &Message{
		Version:   1,
		Type:      MsgTypeHeartbeat,
		RunID:     "run-fuzz",
		WorkerID:  "worker-1",
		Rank:      0,
		Epoch:     1,
		Sequence:  1,
		Timestamp: time.Unix(1, 0),
		Payload:   []byte{1, 2, 3},
	}
	encoded, err := msg.MarshalBinary()
	if err != nil {
		panic(err)
	}
	return encoded
}

func FuzzMessageUnmarshalBinary(f *testing.F) {
	f.Add(fuzzMessageSeed())
	f.Add([]byte(nil))

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > 4096 {
			return
		}
		var decoded Message
		if err := decoded.UnmarshalBinary(data); err != nil {
			return
		}
		reencoded, err := decoded.MarshalBinary()
		if err != nil {
			t.Fatalf("MarshalBinary setelah dekode: %v", err)
		}
		var again Message
		if err := again.UnmarshalBinary(reencoded); err != nil {
			t.Fatalf("UnmarshalBinary hasil encode ulang: %v", err)
		}
		if err := NewMessageLimitChecker(DefaultResourceLimits()).Check(&decoded); err != nil {
			t.Fatalf("pesan valid ditolak pembatas sumber daya: %v", err)
		}
	})
}

func FuzzDecodeCollectivePayload(f *testing.F) {
	validData := encodeCollectivePayload(collectiveWireHeader{
		Op: CollectiveTypeAllReduce, Kind: collectiveMessageData, ChunkIndex: 0, ChunkCount: 1,
		TotalBytes: 8, DType: collectiveDTypeFloat64, ChunkSize: 8,
	}, []byte{1, 2, 3, 4, 5, 6, 7, 8})
	validAck := encodeCollectivePayload(collectiveWireHeader{
		Op: CollectiveTypeAllReduce, Kind: collectiveMessageAck, DType: collectiveDTypeFloat64,
	}, nil)
	f.Add(validData)
	f.Add(validAck)
	f.Add([]byte(nil))
	f.Add([]byte{0, 1, 2, 3})

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > 8192 {
			return
		}
		header, chunk, err := decodeCollectivePayload(data)
		if err != nil {
			return
		}
		_ = header
		_ = chunk
	})
}

// TestMessageValidateRejectsUnsupportedVersion memastikan Message.Validate
// menolak versi pesan yang tidak didukung (format wire yang terima input tidak
// tepercaya).
func TestMessageValidateRejectsUnsupportedVersion(t *testing.T) {
	msg := &Message{
		Version:   999,
		Type:      MsgTypeHeartbeat,
		RunID:     "run",
		WorkerID:  "worker",
		Rank:      0,
		Epoch:     1,
		Sequence:  1,
		Timestamp: time.Unix(1, 0),
		Payload:   []byte{1, 2, 3},
	}
	if err := msg.Validate(); err == nil {
		t.Fatal("expected error for unsupported message version")
	} else if !errors.Is(err, errs.ErrInvalidDistributedID) {
		t.Fatalf("expected ErrInvalidDistributedID, got %v", err)
	}
}
