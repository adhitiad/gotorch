package distributed

import (
	"context"
	"testing"
	"time"
)

// fixedIdentityAuthenticator mengaku satu identitas tetap untuk
// setiap peer yang lolos autentikasi (mensimulasikan kredensial
// yang terikat ke satu worker).
type fixedIdentityAuthenticator struct{ id WorkerID }

func (a fixedIdentityAuthenticator) AuthenticatePeer(ctx context.Context, peerAddr string) (WorkerID, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	return a.id, nil
}

func (a fixedIdentityAuthenticator) AuthenticateMessage(_ context.Context, msg *Message) error {
	return msg.Validate()
}

// TestTCPTransportRejectsSpoofedWorkerID mempin bug-hunt D4: pesan
// dari koneksi yang terautentikasi sebagai w0 tetapi mengklaim
// WorkerID w1 (korban) harus di-drop di transport penerima, bukan
// diteruskan ke engine kolektif.
func TestTCPTransportRejectsSpoofedWorkerID(t *testing.T) {
	receiver, err := NewTCPTransport(TCPTransportConfig{
		Self: "w1", Listen: "127.0.0.1:0", AllowInsecure: true,
		Auth: fixedIdentityAuthenticator{id: "w0"},
	})
	if err != nil {
		t.Fatalf("receiver: %v", err)
	}
	defer receiver.Close()
	sender, err := NewTCPTransport(TCPTransportConfig{
		Self: "w0", Listen: "127.0.0.1:0", AllowInsecure: true,
		Auth: fixedIdentityAuthenticator{id: "w0"},
	})
	if err != nil {
		t.Fatalf("sender: %v", err)
	}
	defer sender.Close()
	if err := sender.RegisterPeer("w1", receiver.Addr()); err != nil {
		t.Fatalf("RegisterPeer: %v", err)
	}

	// Pesan spoof: koneksi milik w0 tetapi payload mengaku w1.
	spoof := testTransportMessage("w1", 42, []byte("spoof"))
	if err := sender.Send(context.Background(), "w1", spoof); err != nil {
		t.Fatalf("Send spoof: %v", err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 700*time.Millisecond)
	defer cancel()
	if msg, err := receiver.Recv(ctx); err == nil {
		t.Fatalf("pesan spoof terkirim ke penerima: WorkerID=%q seq=%d", msg.WorkerID, msg.Sequence)
	}

	// Pesan jujur dari identitas yang sama tetap terkirim.
	legit := testTransportMessage("w0", 43, []byte("legit"))
	if err := sender.Send(context.Background(), "w1", legit); err != nil {
		t.Fatalf("Send legit: %v", err)
	}
	ctx2, cancel2 := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel2()
	got, err := receiver.Recv(ctx2)
	if err != nil {
		t.Fatalf("Recv legit: %v", err)
	}
	if got.WorkerID != "w0" || got.Sequence != 43 {
		t.Fatalf("pesan legit salah: %+v", got)
	}
}
