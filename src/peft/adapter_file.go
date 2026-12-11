package peft

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// AdapterFileVersion adalah versi manifest file adapter saat ini.
const AdapterFileVersion = 1

var adapterFileMagic = [8]byte{'G', 'T', 'A', 'D', 'P', 'T', 'R', '1'}

const (
	// maxAdapterFileBytes membatasi ukuran file adapter yang dibaca
	// dari disk; adapter LoRA jauh di bawah batas ini dalam praktik,
	// batas hanya pagar terhadap file bermusuhan.
	maxAdapterFileBytes = int64(2) << 30
	// maxAdapterManifestBytes membatasi manifest JSON.
	maxAdapterManifestBytes = 16 << 20
	maxAdapterFileTargets   = 8192
	maxAdapterFileTensors   = 16384
	maxAdapterFileString    = 512
)

// AdapterFileIdentity adalah identitas model dasar tujuan adapter.
// Ketiga field dibandingkan persis (termasuk kosong) antara manifest
// file dan ekspektasi pemuat; tidak ada mode "abaikan identitas".
type AdapterFileIdentity struct {
	BaseModelID       string
	BaseModelRevision string
	Architecture      string
}

// AdapterFileTarget adalah satu target proyektor pada manifest.
type AdapterFileTarget struct {
	Logical   string  `json:"logical"`
	Rank      int64   `json:"rank"`
	Alpha     float64 `json:"alpha"`
	Scaling   float64 `json:"scaling"`
	DType     string  `json:"dtype"`
	InputDim  int64   `json:"input_dim"`
	OutputDim int64   `json:"output_dim"`
}

// AdapterFileTensor adalah satu tensor adapter pada manifest.
// SHA256 adalah digest atas nilai-nilai tensor sebagai float64
// little-endian (kanonik lintas dtype float32/float64; dtype dicatat
// terpisah pada field DType).
type AdapterFileTensor struct {
	Name   string  `json:"name"`
	Shape  []int64 `json:"shape"`
	DType  string  `json:"dtype"`
	SHA256 string  `json:"sha256"`
}

// AdapterFileManifest adalah manifest file adapter versi 1.
// Urutan Targets terurut ketat menurut Logical dan Tensors terurut
// ketat menurut Name.
type AdapterFileManifest struct {
	Version           int                 `json:"version"`
	AdapterName       string              `json:"adapter_name"`
	BaseModelID       string              `json:"base_model_id"`
	BaseModelRevision string              `json:"base_model_revision"`
	Architecture      string              `json:"architecture"`
	Enabled           bool                `json:"enabled"`
	Merged            bool                `json:"merged"`
	Targets           []AdapterFileTarget `json:"targets"`
	Tensors           []AdapterFileTensor `json:"tensors"`
	PayloadSHA256     string              `json:"payload_sha256"`
}

// SaveAdapterFile menulis adapter ke file berversi secara atomik
// (temp + sync + rename, direktori dibuat bila belum ada). Payload
// adalah Adapter.MarshalState yang sudah ada; manifest mengikatnya
// ke identitas model dasar, target, dan digest per tensor.
// Adapter kosong dan adapter dengan status enabled yang tidak
// seragam antar-wrapper ditolak sebelum file apa pun ditulis.
func SaveAdapterFile(path string, adapter *Adapter, identity AdapterFileIdentity) error {
	manifest, payload, err := buildAdapterFile(adapter, identity)
	if err != nil {
		return err
	}
	manifestBytes, err := json.Marshal(manifest)
	if err != nil {
		return err
	}
	data := assembleAdapterFile(manifestBytes, payload)
	return writeFileAtomic(path, data)
}

// LoadAdapterFile memuat file adapter ke adapter hidup. Seluruh
// manifest dan payload divalidasi terhadap adapter dan identitas
// yang diharapkan SEBELUM mutasi apa pun: kegagalan pada tahap ini
// meninggalkan adapter dan model dasar persis seperti semula.
// Setelah validasi lolos, LoadState menerapkan payload dan status
// enabled dari manifest diterapkan terakhir.
func LoadAdapterFile(path string, adapter *Adapter, expected AdapterFileIdentity) (*AdapterFileManifest, error) {
	if adapter == nil || adapter.ModuleBase == nil {
		return nil, errs.ErrInvalidArgument
	}
	if len(adapter.Wrappers()) == 0 {
		return nil, fmt.Errorf("%w: adapter tujuan belum memiliki wrapper", errs.ErrInvalidArgument)
	}
	raw, err := readBoundedAdapterFile(path)
	if err != nil {
		return nil, err
	}
	manifest, payload, err := parseAdapterFile(raw)
	if err != nil {
		return nil, err
	}
	if err := validateLoadedAdapterFile(manifest, payload, adapter, expected); err != nil {
		return nil, err
	}
	if err := adapter.LoadState(payload); err != nil {
		return nil, err
	}
	if err := adapter.SetEnabled(manifest.Enabled); err != nil {
		return nil, err
	}
	return manifest, nil
}

func buildAdapterFile(adapter *Adapter, identity AdapterFileIdentity) (*AdapterFileManifest, []byte, error) {
	if adapter == nil || adapter.ModuleBase == nil {
		return nil, nil, errs.ErrInvalidArgument
	}
	wrappers := adapter.Wrappers()
	if len(wrappers) == 0 {
		return nil, nil, fmt.Errorf("%w: adapter kosong tidak dapat disimpan", errs.ErrInvalidArgument)
	}
	if err := validateAdapterIdentity(identity); err != nil {
		return nil, nil, err
	}
	merged := wrappers[0].IsMerged()
	enabled := wrappers[0].IsEnabled()
	for _, wrapper := range wrappers[1:] {
		if wrapper.IsMerged() != merged {
			return nil, nil, fmt.Errorf("%w: adapter wrappers have inconsistent merged state", errs.ErrInvalidState)
		}
		if wrapper.IsEnabled() != enabled {
			return nil, nil, fmt.Errorf("%w: adapter wrappers have inconsistent enabled state", errs.ErrInvalidState)
		}
	}
	payload, err := adapter.MarshalState()
	if err != nil {
		return nil, nil, err
	}
	targets, err := liveAdapterTargets(adapter)
	if err != nil {
		return nil, nil, err
	}
	tensors, err := liveAdapterTensors(adapter)
	if err != nil {
		return nil, nil, err
	}
	payloadSum := sha256.Sum256(payload)
	return &AdapterFileManifest{
		Version:           AdapterFileVersion,
		AdapterName:       adapter.Name(),
		BaseModelID:       identity.BaseModelID,
		BaseModelRevision: identity.BaseModelRevision,
		Architecture:      identity.Architecture,
		Enabled:           enabled,
		Merged:            merged,
		Targets:           targets,
		Tensors:           tensors,
		PayloadSHA256:     hex.EncodeToString(payloadSum[:]),
	}, payload, nil
}

func validateAdapterIdentity(identity AdapterFileIdentity) error {
	for _, field := range []string{identity.BaseModelID, identity.BaseModelRevision, identity.Architecture} {
		if len(field) > maxAdapterFileString {
			return fmt.Errorf("%w: adapter file identity field melebihi %d karakter", errs.ErrInvalidArgument, maxAdapterFileString)
		}
	}
	return nil
}

// liveAdapterTargets membangun daftar target dari wrapper hidup,
// terurut menurut nama logis.
func liveAdapterTargets(adapter *Adapter) ([]AdapterFileTarget, error) {
	wrappers := adapter.Wrappers()
	targets := make([]AdapterFileTarget, 0, len(wrappers))
	for _, wrapper := range wrappers {
		if wrapper.A == nil || wrapper.B == nil || wrapper.Rank() <= 0 || wrapper.DType() == dtype.Invalid {
			return nil, fmt.Errorf("%w: wrapper %q tidak memiliki konfigurasi lengkap", errs.ErrInvalidState, wrapper.Name())
		}
		targets = append(targets, AdapterFileTarget{
			Logical:   wrapperLogicalName(adapter, wrapper),
			Rank:      wrapper.Rank(),
			Alpha:     wrapper.Alpha(),
			Scaling:   wrapper.Scale,
			DType:     wrapper.DType().String(),
			InputDim:  wrapper.InputDim(),
			OutputDim: wrapper.OutputDim(),
		})
	}
	sort.Slice(targets, func(i, j int) bool { return targets[i].Logical < targets[j].Logical })
	return targets, nil
}

// wrapperLogicalName adalah nama logis injeksi bila tercatat,
// selain itu jalur kualifikasi wrapper di dalam pohon adapter
// (tanpa nama akar adapter dan sufiks ".a" dari parameter A).
func wrapperLogicalName(adapter *Adapter, wrapper *LoRALinear) string {
	if logical := wrapper.LogicalTarget(); logical != "" {
		return logical
	}
	for _, named := range adapter.Parameters() {
		if named.Parameter == wrapper.A {
			name := strings.TrimPrefix(named.Name, adapter.Name()+".")
			return strings.TrimSuffix(name, ".a")
		}
	}
	return wrapper.Name()
}

// liveAdapterTensors membangun entri tensor dari parameter hidup,
// terurut menurut nama kualifikasi penuh, dengan digest kanonik.
func liveAdapterTensors(adapter *Adapter) ([]AdapterFileTensor, error) {
	params := adapter.Parameters()
	tensors := make([]AdapterFileTensor, 0, len(params))
	for _, named := range params {
		if named.Parameter == nil || named.Parameter.Value() == nil {
			return nil, fmt.Errorf("%w: parameter %q tidak tersedia", errs.ErrInvalidState, named.Name)
		}
		value := named.Parameter.Value()
		metadata, err := value.Metadata()
		if err != nil {
			return nil, err
		}
		values, err := readFloatValues(value)
		if err != nil {
			return nil, err
		}
		tensors = append(tensors, AdapterFileTensor{
			Name:   named.Name,
			Shape:  append([]int64(nil), metadata.Shape().Dims()...),
			DType:  metadata.DType().String(),
			SHA256: tensorValuesDigest(values),
		})
	}
	sort.Slice(tensors, func(i, j int) bool { return tensors[i].Name < tensors[j].Name })
	return tensors, nil
}

// tensorValuesDigest adalah SHA-256 atas bit float64 little-endian
// setiap nilai (deterministik lintas dtype float32/float64).
func tensorValuesDigest(values []float64) string {
	buf := make([]byte, 0, len(values)*8)
	var encoded [8]byte
	for _, value := range values {
		binary.LittleEndian.PutUint64(encoded[:], math.Float64bits(value))
		buf = append(buf, encoded[:]...)
	}
	sum := sha256.Sum256(buf)
	return hex.EncodeToString(sum[:])
}

func assembleAdapterFile(manifestBytes, payload []byte) []byte {
	size := len(adapterFileMagic) + 4 + len(manifestBytes) + 8 + len(payload) + sha256.Size
	buffer := make([]byte, 0, size)
	buffer = append(buffer, adapterFileMagic[:]...)
	var lenBytes [4]byte
	binary.LittleEndian.PutUint32(lenBytes[:], uint32(len(manifestBytes)))
	buffer = append(buffer, lenBytes[:]...)
	buffer = append(buffer, manifestBytes...)
	var payloadBytes [8]byte
	binary.LittleEndian.PutUint64(payloadBytes[:], uint64(len(payload)))
	buffer = append(buffer, payloadBytes[:]...)
	buffer = append(buffer, payload...)
	sum := sha256.Sum256(buffer)
	return append(buffer, sum[:]...)
}

func writeFileAtomic(path string, data []byte) error {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, ".adapter-*.tmp")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	cleanup := func() {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
	}
	if _, err := tmp.Write(data); err != nil {
		cleanup()
		return err
	}
	if err := tmp.Sync(); err != nil {
		cleanup()
		return err
	}
	if err := tmp.Close(); err != nil {
		cleanup()
		return err
	}
	if err := os.Rename(tmpName, path); err != nil {
		_ = os.Remove(tmpName)
		return err
	}
	return nil
}

// tensorDigestOfPayload membaca digest tensor dari StateDict payload
// untuk pencocokan manifest. Tensor yang dibaca ditutup di sini.
func tensorDigestOfPayloadValue(value *tensor.Tensor) (string, error) {
	values, err := readFloatValues(value)
	if err != nil {
		return "", err
	}
	return tensorValuesDigest(values), nil
}
