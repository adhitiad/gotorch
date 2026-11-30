package distributed

import (
	"testing"
	"time"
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
