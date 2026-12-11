package peft

import (
	"bytes"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

func equalAdapterDims(a, b []int64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func readBoundedAdapterFile(path string) ([]byte, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil {
		return nil, err
	}
	if info.Size() > maxAdapterFileBytes {
		return nil, fmt.Errorf("%w: adapter file exceeds %d bytes", errs.ErrShapeOverflow, maxAdapterFileBytes)
	}
	data, err := io.ReadAll(io.LimitReader(file, maxAdapterFileBytes+1))
	if err != nil {
		return nil, err
	}
	if int64(len(data)) > maxAdapterFileBytes {
		return nil, fmt.Errorf("%w: adapter file exceeds %d bytes", errs.ErrShapeOverflow, maxAdapterFileBytes)
	}
	return data, nil
}

// parseAdapterFile mengurai kontainer dan memvalidasi checksum
// trailer sebelum field apa pun dipercaya.
func parseAdapterFile(data []byte) (*AdapterFileManifest, []byte, error) {
	headerLen := len(adapterFileMagic) + 4 + 8 + sha256.Size
	if len(data) < headerLen {
		return nil, nil, errs.ErrInvalidSerialization
	}
	for i, b := range adapterFileMagic {
		if data[i] != b {
			return nil, nil, fmt.Errorf("%w: invalid adapter file magic", errs.ErrInvalidSerialization)
		}
	}
	body := data[:len(data)-sha256.Size]
	sum := sha256.Sum256(body)
	if subtle.ConstantTimeCompare(sum[:], data[len(data)-sha256.Size:]) != 1 {
		return nil, nil, fmt.Errorf("%w: adapter file checksum mismatch", errs.ErrInvalidSerialization)
	}
	offset := len(adapterFileMagic)
	manifestLen := int64(binary.LittleEndian.Uint32(body[offset:]))
	offset += 4
	if manifestLen <= 0 || manifestLen > maxAdapterManifestBytes || manifestLen > int64(len(body)-offset) {
		return nil, nil, errs.ErrInvalidSerialization
	}
	manifestBytes := body[offset : offset+int(manifestLen)]
	offset += int(manifestLen)
	if offset+8 > len(body) {
		return nil, nil, errs.ErrInvalidSerialization
	}
	payloadLen := int64(binary.LittleEndian.Uint64(body[offset:]))
	offset += 8
	if payloadLen < 0 || payloadLen > int64(len(body)-offset) || offset+int(payloadLen) != len(body) {
		return nil, nil, errs.ErrInvalidSerialization
	}
	payload := append([]byte(nil), body[offset:offset+int(payloadLen)]...)

	manifest := &AdapterFileManifest{}
	decoder := json.NewDecoder(bytes.NewReader(manifestBytes))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(manifest); err != nil {
		return nil, nil, fmt.Errorf("%w: invalid adapter manifest: %v", errs.ErrInvalidSerialization, err)
	}
	if err := decoder.Decode(&struct{}{}); err != io.EOF {
		return nil, nil, fmt.Errorf("%w: trailing data after adapter manifest", errs.ErrInvalidSerialization)
	}
	if err := manifest.validate(); err != nil {
		return nil, nil, err
	}
	return manifest, payload, nil
}

// validate memeriksa batas dan bentuk manifest itu sendiri (tanpa
// membandingkan adapter hidup).
func (m *AdapterFileManifest) validate() error {
	invalid := func(format string, args ...any) error {
		return fmt.Errorf("%w: %s", errs.ErrInvalidSerialization, fmt.Sprintf(format, args...))
	}
	if m.Version != AdapterFileVersion {
		return fmt.Errorf("%w: adapter file version %d, supported %d", errs.ErrUnsupportedSerializationVersion, m.Version, AdapterFileVersion)
	}
	if m.AdapterName == "" || len(m.AdapterName) > maxAdapterFileString {
		return invalid("adapter_name kosong atau terlalu panjang")
	}
	for _, field := range []string{m.BaseModelID, m.BaseModelRevision, m.Architecture} {
		if len(field) > maxAdapterFileString {
			return invalid("identity field terlalu panjang")
		}
	}
	payloadSum, err := hex.DecodeString(m.PayloadSHA256)
	if err != nil || len(payloadSum) != sha256.Size {
		return invalid("payload_sha256 bukan hex 32 byte")
	}
	if len(m.Targets) == 0 || len(m.Targets) > maxAdapterFileTargets {
		return invalid("jumlah target di luar batas: %d", len(m.Targets))
	}
	prevTarget := ""
	for _, target := range m.Targets {
		if target.Logical == "" || len(target.Logical) > maxAdapterFileString {
			return invalid("target logical kosong atau terlalu panjang")
		}
		if prevTarget != "" && target.Logical <= prevTarget {
			return invalid("targets tidak terurut ketat menurut logical")
		}
		prevTarget = target.Logical
		if target.Rank <= 0 || target.InputDim <= 0 || target.OutputDim <= 0 {
			return invalid("target %q dimensi tidak positif", target.Logical)
		}
		if target.DType != "float32" && target.DType != "float64" {
			return invalid("target %q dtype tidak didukung: %q", target.Logical, target.DType)
		}
	}
	if len(m.Tensors) == 0 || len(m.Tensors) > maxAdapterFileTensors {
		return invalid("jumlah tensor di luar batas: %d", len(m.Tensors))
	}
	prevName := ""
	for _, entry := range m.Tensors {
		if entry.Name == "" || len(entry.Name) > maxAdapterFileString {
			return invalid("nama tensor kosong atau terlalu panjang")
		}
		if prevName != "" && entry.Name <= prevName {
			return invalid("tensors tidak terurut ketat menurut name")
		}
		prevName = entry.Name
		if len(entry.Shape) == 0 || len(entry.Shape) > 8 {
			return invalid("tensor %q rank di luar batas", entry.Name)
		}
		for _, dim := range entry.Shape {
			if dim <= 0 {
				return invalid("tensor %q memiliki dimensi tidak positif", entry.Name)
			}
		}
		if entry.DType != "float32" && entry.DType != "float64" {
			return invalid("tensor %q dtype tidak didukung: %q", entry.Name, entry.DType)
		}
		digest, err := hex.DecodeString(entry.SHA256)
		if err != nil || len(digest) != sha256.Size {
			return invalid("tensor %q sha256 bukan hex 32 byte", entry.Name)
		}
	}
	return nil
}

// validateLoadedAdapterFile membandingkan manifest dan payload
// terhadap adapter hidup dan identitas yang diharapkan. Fungsi ini
// tidak memutasi apa pun.
func validateLoadedAdapterFile(manifest *AdapterFileManifest, payload []byte, adapter *Adapter, expected AdapterFileIdentity) error {
	incompatible := func(format string, args ...any) error {
		return fmt.Errorf("%w: %s", errs.ErrInvalidArgument, fmt.Sprintf(format, args...))
	}
	if manifest.BaseModelID != expected.BaseModelID ||
		manifest.BaseModelRevision != expected.BaseModelRevision ||
		manifest.Architecture != expected.Architecture {
		return incompatible("adapter terikat model %q@%q (%s), diharapkan %q@%q (%s)",
			manifest.BaseModelID, manifest.BaseModelRevision, manifest.Architecture,
			expected.BaseModelID, expected.BaseModelRevision, expected.Architecture)
	}
	payloadSum := sha256.Sum256(payload)
	if hex.EncodeToString(payloadSum[:]) != manifest.PayloadSHA256 {
		return fmt.Errorf("%w: adapter payload digest mismatch", errs.ErrInvalidSerialization)
	}
	liveTargets, err := liveAdapterTargets(adapter)
	if err != nil {
		return err
	}
	if len(liveTargets) != len(manifest.Targets) {
		return incompatible("jumlah target manifest %d != adapter hidup %d", len(manifest.Targets), len(liveTargets))
	}
	for i := range liveTargets {
		if liveTargets[i] != manifest.Targets[i] {
			return incompatible("target manifest %+v != adapter hidup %+v", manifest.Targets[i], liveTargets[i])
		}
	}
	liveTensors, err := liveAdapterTensors(adapter)
	if err != nil {
		return err
	}
	if len(liveTensors) != len(manifest.Tensors) {
		return incompatible("jumlah tensor manifest %d != adapter hidup %d", len(manifest.Tensors), len(liveTensors))
	}
	for i := range liveTensors {
		live, entry := liveTensors[i], manifest.Tensors[i]
		if live.Name != entry.Name || live.DType != entry.DType || !equalAdapterDims(live.Shape, entry.Shape) {
			return incompatible("tensor manifest %q (%v,%s) != adapter hidup %q (%v,%s)",
				entry.Name, entry.Shape, entry.DType, live.Name, live.Shape, live.DType)
		}
	}
	return validatePayloadAgainstManifest(manifest, payload)
}

// validatePayloadAgainstManifest memeriksa payload terhadap
// manifest: himpunan nama tensor, digest per tensor, dan flag merge.
func validatePayloadAgainstManifest(manifest *AdapterFileManifest, payload []byte) error {
	decoded := nn.NewStateDict()
	defer func() { _ = decoded.Close() }()
	if err := decoded.UnmarshalBinary(payload); err != nil {
		return fmt.Errorf("%w: adapter payload tidak dapat diuraikan: %v", errs.ErrInvalidSerialization, err)
	}
	flag, err := decoded.Get(mergedStateKey)
	if err != nil {
		return fmt.Errorf("%w: adapter payload tanpa flag merge", errs.ErrInvalidSerialization)
	}
	flagValues, readErr := tensor.Read[int64](flag)
	_ = flag.Close()
	if readErr != nil || len(flagValues) != 1 {
		return fmt.Errorf("%w: adapter payload flag merge tidak valid", errs.ErrInvalidSerialization)
	}
	if (flagValues[0] == 1) != manifest.Merged {
		return fmt.Errorf("%w: flag merge payload != manifest merged=%v", errs.ErrInvalidSerialization, manifest.Merged)
	}
	names := decoded.Names()
	if len(names) != len(manifest.Tensors)+1 {
		return fmt.Errorf("%w: payload memiliki %d tensor, manifest %d", errs.ErrInvalidSerialization, len(names)-1, len(manifest.Tensors))
	}
	byName := make(map[string]AdapterFileTensor, len(manifest.Tensors))
	for _, entry := range manifest.Tensors {
		byName[entry.Name] = entry
	}
	for _, name := range names {
		if name == mergedStateKey {
			continue
		}
		entry, ok := byName[name]
		if !ok {
			return fmt.Errorf("%w: payload tensor asing %q", errs.ErrInvalidSerialization, name)
		}
		value, err := decoded.Get(name)
		if err != nil {
			return err
		}
		digest, err := tensorDigestOfPayloadValue(value)
		_ = value.Close()
		if err != nil {
			return err
		}
		if digest != entry.SHA256 {
			return fmt.Errorf("%w: tensor %q digest payload != manifest", errs.ErrInvalidSerialization, name)
		}
	}
	return nil
}
