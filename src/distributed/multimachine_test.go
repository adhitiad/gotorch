package distributed

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"testing"
	"time"
)

// mmConfig adalah konfigurasi satu worker untuk test lintas mesin.
type mmConfig struct {
	Self      string            `json:"self"`
	Rank      uint32            `json:"rank"`
	Listen    string            `json:"listen"`
	Peers     map[string]string `json:"peers"`
	WorldSize int               `json:"world_size"`
	Steps     int               `json:"steps"`
	Vector    int               `json:"vector"`
}

// TestMultiMachineAllReduce adalah harness opt-in untuk verifikasi lintas
// mesin. Test ini tidak berjalan tanpa GOTORCH_MM_CONFIG dan tidak boleh
// dianggap sebagai bukti multi-node sampai benar-benar dieksekusi di beberapa
// mesin dengan network nyata.
func TestMultiMachineAllReduce(t *testing.T) {
	configPath := os.Getenv("GOTORCH_MM_CONFIG")
	if configPath == "" {
		t.Skip("set GOTORCH_MM_CONFIG ke file JSON untuk menjalankan test lintas mesin")
	}
	if testing.Short() {
		t.Skip("test lintas mesin dilewati pada -short")
	}

	data, err := os.ReadFile(configPath)
	if err != nil {
		t.Fatalf("baca konfigurasi: %v", err)
	}
	var cfg mmConfig
	if err := json.Unmarshal(data, &cfg); err != nil {
		t.Fatalf("decode konfigurasi: %v", err)
	}
	if err := cfg.validate(); err != nil {
		t.Fatalf("konfigurasi tidak valid: %v", err)
	}

	peers := make(map[WorkerID]string, len(cfg.Peers))
	for id, addr := range cfg.Peers {
		peers[WorkerID(id)] = addr
	}
	transport, err := NewTCPTransport(TCPTransportConfig{
		Self:          WorkerID(cfg.Self),
		Listen:        cfg.Listen,
		Peers:         peers,
		AllowInsecure: true, // harness manual opt-in; bukan endpoint produksi
	})
	if err != nil {
		t.Fatalf("NewTCPTransport: %v", err)
	}
	defer transport.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()

	peerIDs := make([]WorkerID, 0, len(peers))
	for id := range peers {
		peerIDs = append(peerIDs, id)
	}
	self := WorkerID(cfg.Self)
	client := newMPCollectiveClient(transport, peerIDs, self, cfg.Rank, cfg.WorldSize)
	for step := 0; step < cfg.Steps; step++ {
		value := float64(cfg.Rank+1) + 0.5*float64(step)
		local := make([]float64, cfg.Vector)
		for i := range local {
			local[i] = value * float64(i+1)
		}
		got, _, err := client.AllReduce(ctx, local, uint64(step+1))
		if err != nil {
			t.Fatalf("all-reduce step %d: %v", step, err)
		}
		wantValue := (float64(cfg.WorldSize)+1)/2 + 0.5*float64(step)
		for i := range got {
			want := wantValue * float64(i+1)
			if math.Abs(got[i]-want) > 1e-9 {
				t.Fatalf("step %d elemen %d = %v, want %v", step, i, got[i], want)
			}
		}
	}
	t.Logf("multi-machine all-reduce lulus: self=%s world=%d steps=%d", cfg.Self, cfg.WorldSize, cfg.Steps)
}

func TestMultiMachineConfigValidation(t *testing.T) {
	valid := mmConfig{
		Self:      "w0",
		Rank:      0,
		Listen:    "0.0.0.0:29500",
		Peers:     map[string]string{"w1": "host-b:29500"},
		WorldSize: 2,
		Steps:     1,
		Vector:    16,
	}
	if err := valid.validate(); err != nil {
		t.Fatalf("valid config ditolak: %v", err)
	}

	invalid := []mmConfig{
		{},
		{Self: "w0", Listen: "0.0.0.0:1", WorldSize: 1, Steps: 1, Vector: 1, Peers: map[string]string{}},
		{Self: "w0", Listen: "0.0.0.0:1", Rank: 2, WorldSize: 2, Steps: 1, Vector: 1, Peers: map[string]string{"w1": "host:1"}},
		{Self: "w0", Listen: "0.0.0.0:1", Rank: 0, WorldSize: 2, Steps: 1, Vector: 1, Peers: map[string]string{}},
		{Self: "w0", Listen: "0.0.0.0:1", Rank: 0, WorldSize: 2, Steps: 0, Vector: 1, Peers: map[string]string{"w1": "host:1"}},
	}
	for index, cfg := range invalid {
		if err := cfg.validate(); err == nil {
			t.Fatalf("invalid config %d diterima", index)
		}
	}
}

func (c mmConfig) validate() error {
	if c.Self == "" || c.Listen == "" {
		return fmt.Errorf("self dan listen wajib diisi")
	}
	if c.WorldSize < 2 {
		return fmt.Errorf("world_size minimal 2")
	}
	if int(c.Rank) >= c.WorldSize {
		return fmt.Errorf("rank %d di luar world %d", c.Rank, c.WorldSize)
	}
	if len(c.Peers) != c.WorldSize-1 {
		return fmt.Errorf("jumlah peer %d != world_size-1 %d", len(c.Peers), c.WorldSize-1)
	}
	if c.Steps <= 0 || c.Vector <= 0 {
		return fmt.Errorf("steps dan vector harus positif")
	}
	return nil
}
