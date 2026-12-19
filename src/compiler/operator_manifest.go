package compiler

import (
	"encoding/json"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// OperatorManifestEntry adalah catatan manifest untuk satu operator registry:
// arity, dtype yang didukung, sifat determinisme/side-effect, dan klaim
// coverage float32/contiguous per backend dengan semantik yang sama persis
// dengan TestCompatibilityMatrixMatchesCode (Reference = dideklarasikan pada
// status CoverageCPUReference; SIMD/BLAS = dideklarasikan).
type OperatorManifestEntry struct {
	Name            string   `json:"name"`
	MinInputs       int      `json:"min_inputs"`
	MaxInputs       int      `json:"max_inputs"`
	MinOutputs      int      `json:"min_outputs"`
	MaxOutputs      int      `json:"max_outputs"`
	SupportedDTypes []string `json:"supported_dtypes,omitempty"` // kosong = aturan dtype per-op
	SameInputDType  bool     `json:"same_input_dtype"`
	Deterministic   bool     `json:"deterministic"`
	HasSideEffect   bool     `json:"has_side_effect_attr"`
	Marker          bool     `json:"marker"` // graph marker (placeholder/constant/output): passthrough, tanpa klaim kernel
	Reference       bool     `json:"reference"`
	SIMD            bool     `json:"simd"`
	BLAS            bool     `json:"blas"`
}

// OperatorManifest adalah snapshot machine-readable registri operator yang
// deterministik: urutan op terurut nama (RegisteredOps), field struct
// berurutan deklarasi, tanpa map. Dua proses/build dengan registry dan
// coverage matrix yang sama menghasilkan byte manifest yang identik, sehingga
// manifest dapat dipakai alat eksternal untuk memverifikasi konsistensi
// registri antar-proses/versi (lihat ADR-0017 untuk format IR, bukan registry).
type OperatorManifest struct {
	IRVersion int                     `json:"ir_version"`
	Ops       []OperatorManifestEntry `json:"ops"`
}

// NewOperatorManifest membangun snapshot registri operator saat ini. Coverage
// dibaca dari compute.DefaultCPUCoverage pada float32/contiguous — satu-satunya
// titik klaim yang diverifikasi matriks kompatibilitas publik.
func NewOperatorManifest() OperatorManifest {
	coverage := compute.DefaultCPUCoverage()
	registered := RegisteredOps()
	manifest := OperatorManifest{
		IRVersion: IRVersion,
		Ops:       make([]OperatorManifestEntry, 0, len(registered)),
	}
	for _, op := range registered {
		schema, ok := LookupOpSchema(op)
		if !ok {
			continue // defensif: RegisteredOps hanya mengembalikan op terdaftar
		}
		name := string(op)
		entry := OperatorManifestEntry{
			Name:           name,
			MinInputs:      schema.MinInputs,
			MaxInputs:      schema.MaxInputs,
			MinOutputs:     schema.MinOutputs,
			MaxOutputs:     schema.MaxOutputs,
			SameInputDType: schema.SameInputDType,
			Deterministic:  schema.Deterministic,
			Marker:         isGraphMarkerOp(op),
		}
		if len(schema.SupportedDTypes) > 0 {
			names := make([]string, 0, len(schema.SupportedDTypes))
			for _, dt := range schema.SupportedDTypes {
				names = append(names, dt.String())
			}
			entry.SupportedDTypes = names
		}
		if _, ok := schema.Attrs[AttrSideEffect]; ok {
			entry.HasSideEffect = true
		}
		if !entry.Marker {
			if refEntry, declared := coverage.Lookup(name, dtype.Float32, tensor.LayoutContiguous, compute.BackendReference); declared {
				entry.Reference = refEntry.Status == compute.CoverageCPUReference
			}
			if _, declared := coverage.Lookup(name, dtype.Float32, tensor.LayoutContiguous, compute.BackendSIMD); declared {
				entry.SIMD = true
			}
			if _, declared := coverage.Lookup(name, dtype.Float32, tensor.LayoutContiguous, compute.BackendBLAS); declared {
				entry.BLAS = true
			}
		}
		manifest.Ops = append(manifest.Ops, entry)
	}
	return manifest
}

// OperatorManifestJSON meng-marshal manifest menjadi JSON deterministik
// (indentasi dua spasi, urutan field dan op stabil). Error hanya mungkin dari
// marshaling; struktur manifest dijamin bebas nilai yang tidak dapat
// dikodekan JSON.
func OperatorManifestJSON() ([]byte, error) {
	return json.MarshalIndent(NewOperatorManifest(), "", "  ")
}
