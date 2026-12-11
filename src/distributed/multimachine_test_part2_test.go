package distributed

import (
	"fmt"
	"net"
	"strings"
)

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
