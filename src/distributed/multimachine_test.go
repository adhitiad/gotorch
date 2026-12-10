package distributed

import (
	"context"
	"encoding/json"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"
)

// mmConfig adalah konfigurasi satu worker untuk test lintas mesin.
//
// T31.1: untuk run kualifikasi, tls_cert/tls_key/tls_ca wajib terisi
// (semua-atau-tidak-sama-sekali) dan alamat peer tidak boleh loopback.
// allow_insecure/allow_loopback adalah opt-in eksplisit untuk rehearsal
// lokal harness; run dengan keduanya bukan bukti kualifikasi multi-host.
//
// T31.4: harness menjalankan NetworkCollectiveEngine produksi (bukan
// klien test khusus) untuk keenam operasi kolektif terhadap fixture
// deterministik. workers wajib terurut rank (workers[rank] == self)
// agar pemetaan rank→WorkerID identik di semua host; run_id/epoch
// yang sama wajib diisi operator di semua config rank.
type mmConfig struct {
	Self           string            `json:"self"`
	Rank           uint32            `json:"rank"`
	Listen         string            `json:"listen"`
	Peers          map[string]string `json:"peers"`
	Workers        []string          `json:"workers"`
	WorldSize      int               `json:"world_size"`
	Steps          int               `json:"steps"`
	Vector         int               `json:"vector"`
	RunID          string            `json:"run_id,omitempty"`
	Epoch          uint64            `json:"epoch,omitempty"`
	TimeoutSeconds int               `json:"timeout_seconds,omitempty"`
	// Mode "collectives" (default) menjalankan keenam operasi engine;
	// mode "ddp" menjalankan fixture DDPTrainer berbobot sampel yang
	// sama dengan TestMultiProcessDDPWeightedConvergence (steps =
	// jumlah epoch; toleransi asersi longgar untuk steps kecil).
	Mode          string `json:"mode,omitempty"`
	TLSCert       string `json:"tls_cert,omitempty"`
	TLSKey        string `json:"tls_key,omitempty"`
	TLSCA         string `json:"tls_ca,omitempty"`
	AllowInsecure bool   `json:"allow_insecure,omitempty"`
	AllowLoopback bool   `json:"allow_loopback,omitempty"`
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
	if !cfg.AllowLoopback {
		// Guard T31.1 lapisan runtime: nama peer yang ter-resolve ke
		// loopback juga ditolak, bukan hanya literal localhost/IP.
		// Kegagalan resolusi dibiarkan gagal di dial dengan pesan transport.
		for id, addr := range cfg.Peers {
			host, _, err := net.SplitHostPort(addr)
			if err != nil {
				continue
			}
			if ips, err := net.LookupIP(host); err == nil {
				for _, ip := range ips {
					if ip.IsLoopback() {
						t.Fatalf("peer %s ter-resolve ke loopback (%s); run kualifikasi wajib host fisik terpisah (atau set allow_loopback untuk rehearsal lokal)", id, addr)
					}
				}
			}
		}
	}

	if cfg.Mode == "ddp" {
		// Jalur DDP: pakai ulang worker fixture multi-proses yang sama
		// (transport+engine+DDPTrainer berbobot sampel) dengan alamat
		// terurut-rank dari config dan barrier file dilewati (tidak ada
		// filesystem bersama antar-host; sinkronisasi pertama adalah
		// SyncParameters itu sendiri). KillRank wajib -1 agar rank 0
		// tidak disalahartikan sebagai simulasi crash.
		addrs := make([]string, cfg.WorldSize)
		for i, id := range cfg.Workers {
			if id == cfg.Self {
				addrs[i] = cfg.Listen
			} else {
				addrs[i] = cfg.Peers[id]
			}
		}
		resultPath := filepath.Join(t.TempDir(), "ddp-result.txt")
		mpCfg := mpConfig{
			Rank: int(cfg.Rank), World: cfg.WorldSize, Steps: cfg.Steps,
			Mode: "ddp-weighted", Addrs: addrs, ResultFile: resultPath,
			TLS:      cfg.TLSCert != "",
			CertFile: cfg.TLSCert, KeyFile: cfg.TLSKey, CAFile: cfg.TLSCA,
			KillRank: -1,
		}
		runMPDDPWeightedWorker(t, mpCfg)
		result := readMPResult(t, resultPath)
		if !result.OK {
			t.Fatalf("ddp rank %d melaporkan kegagalan", cfg.Rank)
		}
		if diff := result.Weight - 2; diff > 0.35 || diff < -0.35 {
			t.Fatalf("ddp rank %d weight=%v, want ~2 (fixture y=2x+1)", cfg.Rank, result.Weight)
		}
		if diff := result.Bias - 1; diff > 0.5 || diff < -0.5 {
			t.Fatalf("ddp rank %d bias=%v, want ~1 (fixture y=2x+1)", cfg.Rank, result.Bias)
		}
		t.Logf("multi-machine ddp lulus: self=%s rank=%d world=%d run=%s epochs=%d weight=%.6g bias=%.6g", cfg.Self, cfg.Rank, cfg.WorldSize, cfg.RunID, cfg.Steps, result.Weight, result.Bias)
		return
	}

	peers := make(map[WorkerID]string, len(cfg.Peers))
	for id, addr := range cfg.Peers {
		peers[WorkerID(id)] = addr
	}
	transportCfg := TCPTransportConfig{
		Self:   WorkerID(cfg.Self),
		Listen: cfg.Listen,
		Peers:  peers,
	}
	if cfg.TLSCert != "" {
		tlsCfg, err := LoadTLSConfigFromFiles(cfg.TLSCert, cfg.TLSKey, cfg.TLSCA)
		if err != nil {
			t.Fatalf("muat konfigurasi TLS harness: %v", err)
		}
		transportCfg.TLS = tlsCfg
		// Integritas peer kriptografis datang dari mTLS; authenticator
		// eksplisit (bukan Noop) wajib diisi jalur aman. Pengikatan
		// identitas ke WorkerID tetap tanggung jawab komposisi aplikasi
		// pada deployment nyata; harness test memakai alamat peer.
		transportCfg.Auth = explicitTestAuthenticator{}
	} else {
		transportCfg.AllowInsecure = true
		t.Log("PERINGATAN: allow_insecure eksplisit — run ini rehearsal lokal, BUKAN bukti kualifikasi T31")
	}
	transport, err := NewTCPTransport(transportCfg)
	if err != nil {
		t.Fatalf("NewTCPTransport: %v", err)
	}
	defer transport.Close()

	timeout := 2 * time.Minute
	if cfg.TimeoutSeconds > 0 {
		timeout = time.Duration(cfg.TimeoutSeconds) * time.Second
	}
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()

	workers := make([]WorkerID, cfg.WorldSize)
	for i, id := range cfg.Workers {
		workers[i] = WorkerID(id)
	}
	runID := RunID(cfg.RunID)
	if runID == "" {
		runID = "multimachine-t31"
	}
	epoch := cfg.Epoch
	if epoch == 0 {
		epoch = 1
	}
	limits := DefaultResourceLimits()
	limits.CollectiveTimeout = timeout
	engine, err := NewNetworkCollectiveEngine(NetworkCollectiveConfig{
		Self:      WorkerID(cfg.Self),
		Rank:      cfg.Rank,
		WorldSize: uint32(cfg.WorldSize),
		Workers:   workers,
		RunID:     runID,
		Epoch:     epoch,
		Limits:    limits,
		Transport: transport,
	})
	if err != nil {
		t.Fatalf("NewNetworkCollectiveEngine: %v", err)
	}

	rank := cfg.Rank
	world := uint32(cfg.WorldSize)
	// MM_MEASURE (T31.6): satu baris per operasi berhasil untuk
	// dikumpulkan operator per trial dari kedua host. call_us adalah
	// durasi panggilan lokal dari sudut rank ini; karena semua rank
	// menjalankan urutan yang sama, peer dapat mengirim tensor
	// operasi berikutnya sebelum panggilan kita selesai, sehingga
	// nilai sesudah operasi pertama dapat mendekati nol dan BUKAN
	// latensi jaringan. Angka jaringan yang bermakna pada run ini
	// adalah wall total (MM_RESOURCE) dan durasi operasi pertama
	// yang mencakup dial/handshake. bytes adalah payload lokal per
	// rank (vector float64), bukan total jaringan.
	measure := func(op string, step int, start time.Time, nbytes int) {
		t.Logf("MM_MEASURE op=%s step=%d call_us=%d bytes=%d", op, step, time.Since(start).Microseconds(), nbytes)
	}
	payloadBytes := cfg.Vector * 8
	startedAll := time.Now()
	for step := 0; step < cfg.Steps; step++ {
		root := uint32(step) % world
		value := func(r uint32) float64 {
			return float64(r+1) + 0.5*float64(step)
		}
		local := make([]float64, cfg.Vector)
		for i := range local {
			local[i] = value(rank) * float64(i+1)
		}

		var broadcastInput *Tensor
		if rank == root {
			broadcastInput = float64Tensor(local)
		}
		opStart := time.Now()
		broadcast, err := engine.Broadcast(ctx, broadcastInput, root)
		if err != nil {
			t.Fatalf("broadcast step %d: %v", step, err)
		}
		measure("broadcast", step, opStart, payloadBytes)
		wantBroadcast := make([]float64, cfg.Vector)
		for i := range wantBroadcast {
			wantBroadcast[i] = value(root) * float64(i+1)
		}
		if err := checkFloat64s("broadcast", bytesToFloat64s(broadcast.Data), wantBroadcast, 1e-9); err != nil {
			t.Fatalf("step %d: %v", step, err)
		}

		opStart = time.Now()
		reduced, err := engine.AllReduce(ctx, float64Tensor(local))
		if err != nil {
			t.Fatalf("all-reduce step %d: %v", step, err)
		}
		measure("allreduce", step, opStart, payloadBytes)
		summedValue := 0.0
		for r := uint32(0); r < world; r++ {
			summedValue += value(r)
		}
		wantReduced := make([]float64, cfg.Vector)
		for i := range wantReduced {
			wantReduced[i] = summedValue * float64(i+1)
		}
		if err := checkFloat64s("all-reduce", bytesToFloat64s(reduced.Data), wantReduced, 1e-9); err != nil {
			t.Fatalf("step %d: %v", step, err)
		}

		opStart = time.Now()
		gathered, err := engine.AllGather(ctx, float64Tensor(local))
		if err != nil {
			t.Fatalf("all-gather step %d: %v", step, err)
		}
		measure("allgather", step, opStart, payloadBytes)
		wantGathered := make([]float64, 0, cfg.Vector*cfg.WorldSize)
		for r := uint32(0); r < world; r++ {
			for i := 0; i < cfg.Vector; i++ {
				wantGathered = append(wantGathered, value(r)*float64(i+1))
			}
		}
		if err := checkFloat64s("all-gather", bytesToFloat64s(gathered.Data), wantGathered, 1e-9); err != nil {
			t.Fatalf("step %d: %v", step, err)
		}

		opStart = time.Now()
		scattered, err := engine.ReduceScatter(ctx, float64Tensor(local))
		if err != nil {
			t.Fatalf("reduce-scatter step %d: %v", step, err)
		}
		measure("reducescatter", step, opStart, payloadBytes)
		segment := cfg.Vector / cfg.WorldSize
		wantScattered := make([]float64, segment)
		for i := 0; i < segment; i++ {
			index := int(rank)*segment + i
			for r := uint32(0); r < world; r++ {
				wantScattered[i] += value(r) * float64(index+1)
			}
		}
		if err := checkFloat64s("reduce-scatter", bytesToFloat64s(scattered.Data), wantScattered, 1e-9); err != nil {
			t.Fatalf("step %d: %v", step, err)
		}

		opStart = time.Now()
		rootReduced, err := engine.Reduce(ctx, float64Tensor(local), root)
		if err != nil {
			t.Fatalf("reduce step %d: %v", step, err)
		}
		measure("reduce", step, opStart, payloadBytes)
		if rank == root {
			if rootReduced == nil {
				t.Fatalf("reduce step %d: root received nil", step)
			}
			if err := checkFloat64s("reduce", bytesToFloat64s(rootReduced.Data), wantReduced, 1e-9); err != nil {
				t.Fatalf("step %d: %v", step, err)
			}
		} else if rootReduced != nil {
			t.Fatalf("reduce step %d: non-root rank %d received a result", step, rank)
		}

		opStart = time.Now()
		if err := engine.Barrier(ctx); err != nil {
			t.Fatalf("barrier step %d: %v", step, err)
		}
		measure("barrier", step, opStart, 0)
	}
	t.Logf("multi-machine collectives lulus: self=%s rank=%d world=%d run=%s epoch=%d steps=%d ops=6", cfg.Self, cfg.Rank, cfg.WorldSize, runID, epoch, cfg.Steps)
	var mem runtime.MemStats
	runtime.ReadMemStats(&mem)
	t.Logf("MM_RESOURCE platform=%s/%s go=%s wall_ms=%.3f heap_alloc_bytes=%d goroutines=%d", runtime.GOOS, runtime.GOARCH, runtime.Version(), float64(time.Since(startedAll))/float64(time.Millisecond), mem.HeapAlloc, runtime.NumGoroutine())
}

func TestMultiMachineConfigValidation(t *testing.T) {
	valid := mmConfig{
		Self:      "w0",
		Rank:      0,
		Listen:    "0.0.0.0:29500",
		Peers:     map[string]string{"w1": "host-b:29500"},
		Workers:   []string{"w0", "w1"},
		WorldSize: 2,
		Steps:     1,
		Vector:    16,
		RunID:     "run-uji",
		Epoch:     3,
		TLSCert:   "cert.pem",
		TLSKey:    "key.pem",
		TLSCA:     "ca.pem",
	}
	if err := valid.validate(); err != nil {
		t.Fatalf("valid config ditolak: %v", err)
	}
	// Rehearsal lokal eksplisit: plaintext + loopback hanya sah bila
	// kedua opt-in dinyatakan; hasil run-nya bukan bukti kualifikasi.
	rehearsal := mmConfig{
		Self: "w0", Rank: 0, Listen: "127.0.0.1:29500",
		Peers:     map[string]string{"w1": "127.0.0.1:29501"},
		Workers:   []string{"w0", "w1"},
		WorldSize: 2, Steps: 1, Vector: 16,
		AllowInsecure: true, AllowLoopback: true,
	}
	if err := rehearsal.validate(); err != nil {
		t.Fatalf("rehearsal config eksplisit ditolak: %v", err)
	}

	invalid := []mmConfig{
		{},
		{Self: "w0", Listen: "0.0.0.0:1", WorldSize: 1, Steps: 1, Vector: 1, Peers: map[string]string{}, TLSCert: "c", TLSKey: "k", TLSCA: "a"},
		{Self: "w0", Listen: "0.0.0.0:1", Rank: 2, WorldSize: 2, Steps: 1, Vector: 1, Peers: map[string]string{"w1": "host:1"}, TLSCert: "c", TLSKey: "k", TLSCA: "a"},
		{Self: "w0", Listen: "0.0.0.0:1", Rank: 0, WorldSize: 2, Steps: 1, Vector: 1, Peers: map[string]string{}, TLSCert: "c", TLSKey: "k", TLSCA: "a"},
		{Self: "w0", Listen: "0.0.0.0:1", Rank: 0, WorldSize: 2, Steps: 0, Vector: 1, Peers: map[string]string{"w1": "host:1"}, TLSCert: "c", TLSKey: "k", TLSCA: "a"},
		// Tanpa TLS dan tanpa allow_insecure eksplisit.
		{Self: "w0", Listen: "0.0.0.0:29500", Rank: 0, WorldSize: 2, Steps: 1, Vector: 1, Peers: map[string]string{"w1": "host-b:29500"}},
		// TLS parsial.
		{Self: "w0", Listen: "0.0.0.0:29500", Rank: 0, WorldSize: 2, Steps: 1, Vector: 1, Peers: map[string]string{"w1": "host-b:29500"}, TLSCert: "c", TLSKey: "k"},
		// TLS digabung allow_insecure.
		{Self: "w0", Listen: "0.0.0.0:29500", Rank: 0, WorldSize: 2, Steps: 1, Vector: 1, Peers: map[string]string{"w1": "host-b:29500"}, TLSCert: "c", TLSKey: "k", TLSCA: "a", AllowInsecure: true},
		// Peer loopback tanpa allow_loopback.
		{Self: "w0", Listen: "0.0.0.0:29500", Rank: 0, WorldSize: 2, Steps: 1, Vector: 1, Peers: map[string]string{"w1": "127.0.0.1:29500"}, TLSCert: "c", TLSKey: "k", TLSCA: "a"},
		// Listen loopback tanpa allow_loopback.
		{Self: "w0", Listen: "127.0.0.1:29500", Rank: 0, WorldSize: 2, Steps: 1, Vector: 1, Peers: map[string]string{"w1": "host-b:29500"}, TLSCert: "c", TLSKey: "k", TLSCA: "a"},
		// Workers tidak terurut/inkonsisten dengan self.
		{Self: "w0", Listen: "0.0.0.0:29500", Rank: 0, WorldSize: 2, Steps: 1, Vector: 16, Peers: map[string]string{"w1": "host-b:29500"}, Workers: []string{"w1", "w0"}, TLSCert: "c", TLSKey: "k", TLSCA: "a"},
		{Self: "w0", Listen: "0.0.0.0:29500", Rank: 0, WorldSize: 2, Steps: 1, Vector: 16, Peers: map[string]string{"w1": "host-b:29500"}, TLSCert: "c", TLSKey: "k", TLSCA: "a"},
		// Vector tidak habis dibagi world (reduce-scatter deterministik).
		{Self: "w0", Listen: "0.0.0.0:29500", Rank: 0, WorldSize: 2, Steps: 1, Vector: 15, Peers: map[string]string{"w1": "host-b:29500"}, Workers: []string{"w0", "w1"}, TLSCert: "c", TLSKey: "k", TLSCA: "a"},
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
	if c.Vector%c.WorldSize != 0 {
		return fmt.Errorf("vector %d harus habis dibagi world_size %d untuk reduce-scatter deterministik", c.Vector, c.WorldSize)
	}
	if c.TimeoutSeconds < 0 {
		return fmt.Errorf("timeout_seconds tidak boleh negatif")
	}
	switch c.Mode {
	case "", "collectives", "ddp":
	default:
		return fmt.Errorf("mode %q tidak dikenal (pilihan: collectives, ddp)", c.Mode)
	}
	// workers terurut rank wajib konsisten dengan self dan peers,
	// agar pemetaan rank→WorkerID identik di semua host (T31.4).
	if len(c.Workers) != c.WorldSize {
		return fmt.Errorf("workers wajib berisi tepat world_size (%d) entri terurut rank, dapat %d", c.WorldSize, len(c.Workers))
	}
	seen := make(map[string]bool, c.WorldSize)
	for _, id := range c.Workers {
		if id == "" || seen[id] {
			return fmt.Errorf("workers mengandung entri kosong atau duplikat: %q", id)
		}
		seen[id] = true
	}
	if c.Workers[c.Rank] != c.Self {
		return fmt.Errorf("workers[%d]=%q harus sama dengan self %q", c.Rank, c.Workers[c.Rank], c.Self)
	}
	for id := range c.Peers {
		if !seen[id] || id == c.Self {
			return fmt.Errorf("peer %q tidak konsisten dengan daftar workers/self", id)
		}
	}
	// Guard T31.1: TLS semua-atau-tidak-sama-sekali; plaintext hanya
	// lewat allow_insecure eksplisit (rehearsal, bukan kualifikasi).
	tlsSet := 0
	for _, f := range []string{c.TLSCert, c.TLSKey, c.TLSCA} {
		if f != "" {
			tlsSet++
		}
	}
	if tlsSet != 0 && tlsSet != 3 {
		return fmt.Errorf("tls_cert, tls_key, dan tls_ca wajib diisi bersamaan atau tidak sama sekali")
	}
	if tlsSet == 3 && c.AllowInsecure {
		return fmt.Errorf("allow_insecure tidak boleh digabung konfigurasi TLS")
	}
	if tlsSet == 0 && !c.AllowInsecure {
		return fmt.Errorf("tls_cert/tls_key/tls_ca wajib untuk harness lintas-mesin, kecuali allow_insecure eksplisit (rehearsal lokal, bukan bukti kualifikasi)")
	}
	if !c.AllowLoopback {
		if mmAddrIsLoopback(c.Listen) {
			return fmt.Errorf("listen %q adalah alamat loopback; run kualifikasi wajib antarmuka non-loopback (atau set allow_loopback untuk rehearsal lokal)", c.Listen)
		}
		for id, addr := range c.Peers {
			if mmAddrIsLoopback(addr) {
				return fmt.Errorf("peer %s %q adalah alamat loopback; run kualifikasi wajib host fisik terpisah (atau set allow_loopback untuk rehearsal lokal)", id, addr)
			}
		}
	}
	return nil
}

// mmAddrIsLoopback melaporkan apakah host pada addr host:port adalah
// loopback literal (localhost atau IP loopback). Host kosong dan
// binding semua-antarmuka (0.0.0.0/::) bukan loopback. Resolusi nama
// ke loopback diperiksa terpisah di runtime TestMultiMachineAllReduce.
func mmAddrIsLoopback(addr string) bool {
	host, _, err := net.SplitHostPort(addr)
	if err != nil {
		return false
	}
	if strings.EqualFold(host, "localhost") {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}
