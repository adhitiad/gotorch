package shader

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
	"strings"
)

// File ini memisahkan Fingerprint/ProgramSummary dari lower.go agar setiap
// file tetap ringkas.

// Fingerprint mengembalikan digest deterministik atas struktur program dan isi
// konstanta. Nilai float32 konstan di-hash sebagai bit mentah.
func (p *Program) Fingerprint() (string, error) {
	if err := p.Validate(); err != nil {
		return "", err
	}
	h := sha256.New()
	var scratch [8]byte
	writeU64 := func(v uint64) {
		binary.LittleEndian.PutUint64(scratch[:], v)
		_, _ = h.Write(scratch[:])
	}
	_, _ = h.Write([]byte("gotorch-shader-v1\n"))
	_, _ = h.Write([]byte(p.Name))
	_, _ = h.Write([]byte{0})
	for _, buf := range p.Buffers {
		writeU64(uint64(buf.ValueID))
		writeU64(uint64(buf.Role))
		writeU64(uint64(len(buf.Shape)))
		for _, d := range buf.Shape {
			writeU64(uint64(d))
		}
		writeU64(uint64(len(buf.Initial)))
		var b [4]byte
		for _, v := range buf.Initial {
			binary.LittleEndian.PutUint32(b[:], math.Float32bits(v))
			_, _ = h.Write(b[:])
		}
	}
	for _, bk := range p.Kernels {
		_, _ = h.Write([]byte(bk.Kernel.Name))
		_, _ = h.Write([]byte{0})
		_, _ = h.Write([]byte(bk.Kernel.Op))
		writeU64(uint64(bk.Kernel.Output))
		writeU64(uint64(len(bk.BufferIDs)))
		for _, id := range bk.BufferIDs {
			writeU64(uint64(id))
		}
		for _, binding := range bk.Kernel.Bindings {
			writeU64(uint64(binding.Access))
			writeU64(uint64(len(binding.Shape)))
			for _, d := range binding.Shape {
				writeU64(uint64(d))
			}
		}
	}
	for _, out := range p.Outputs {
		writeU64(uint64(out.ValueID))
		writeU64(uint64(out.SourceValueID))
		writeU64(uint64(out.Buffer))
		writeU64(uint64(len(out.Shape)))
		for _, d := range out.Shape {
			writeU64(uint64(d))
		}
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// ProgramSummary mengembalikan ringkasan singkat deterministik untuk log/diagnostik.
func (p *Program) ProgramSummary() string {
	if p == nil {
		return "nil-program"
	}
	var b strings.Builder
	fmt.Fprintf(&b, "program %q: %d buffers, %d kernels, %d outputs", p.Name, len(p.Buffers), len(p.Kernels), len(p.Outputs))
	return b.String()
}
