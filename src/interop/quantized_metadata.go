package interop

import (
	"fmt"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/quantization"
)

// QuantizedLinearMetadataVersion adalah versi skema metadata kuantisasi
// per-Linear T41.1. Skema ini berada di lapisan encoding kuantisasi di atas
// kontrak artefak TASK_38: ArtifactQuantization tetap ringkasan manifest,
// sedangkan tipe-tipe di berkas ini adalah kontrak yang divalidasi terhadap
// tensor terpaket sebelum dekuantisasi mengalokasikan hasil.
const QuantizedLinearMetadataVersion = 1

// QuantizedPackedAxis menyatakan sumbu tempat nilai terkuantisasi terpaket
// dalam kata int32 penyimpanan. Nilainya bagian dari kontrak format: sumbu
// yang salah berarti tafsir packing yang salah, bukan varian yang setara.
type QuantizedPackedAxis string

const (
	// QuantizedPackedAxisInput: packing sepanjang dimensi input (GPTQ).
	QuantizedPackedAxisInput QuantizedPackedAxis = "input"
	// QuantizedPackedAxisOutput: packing sepanjang dimensi output (AWQ GEMM).
	QuantizedPackedAxisOutput QuantizedPackedAxis = "output"
	// QuantizedPackedAxisColumnBitstream: bitstream little-endian per
	// kolom per grup (EXL2, mengikuti pack_columns upstream).
	QuantizedPackedAxisColumnBitstream QuantizedPackedAxis = "column-bitstream"
)

// QuantizedZeroPointConvention menyatakan konvensi titik-nol format.
// Ketiga konvensi ini berbeda satu sama lain dan tidak boleh dipertukarkan.
type QuantizedZeroPointConvention string

const (
	// QuantizedZeroPointStoredPlusOne: nilai tersimpan adalah
	// zero_point-1; dekuantisasi menambah kembali 1 (GPTQ asimetris).
	QuantizedZeroPointStoredPlusOne QuantizedZeroPointConvention = "stored-plus-one"
	// QuantizedZeroPointStoredAsIs: nilai tersimpan adalah zero point
	// apa adanya (AWQ GEMM).
	QuantizedZeroPointStoredAsIs QuantizedZeroPointConvention = "stored-as-is"
	// QuantizedZeroPointSymmetricMidpoint: tanpa titik-nol tersimpan;
	// kode dikurangi 2^(bits-1) (GPTQ simetris dan EXL2).
	QuantizedZeroPointSymmetricMidpoint QuantizedZeroPointConvention = "symmetric-midpoint"
)

// QuantizedRounding menyatakan kebijakan pembulatan jalur dekuantisasi.
// GPTQ/AWQ mengonversi kode integer kecil (persis terwakili) lalu satu
// perkalian float32. EXL2 merekonstruksi skala dengan langkah pembulatan
// half upstream (qscale^2 dan q_scale_max/256 dibulatkan ke half).
type QuantizedRounding string

const (
	QuantizedRoundingExact     QuantizedRounding = "exact"
	QuantizedRoundingHalfSteps QuantizedRounding = "half-steps"
)

// GPTQLinearMetadata adalah kontrak metadata satu bobot Linear GPTQ
// (subset dense yang didekode sekarang, mencakup dua layout producer
// untuk qzeros — lihat QzerosPackedAlongOutput). GroupSize -1 berarti
// satu grup untuk seluruh input, mengikuti semantik GPTQConfig yang ada.
// Symmetric=false mewajibkan tensor qzeros ada pada validasi tensor-set.
// Symmetric=true memperbolehkan qzeros absen, atau hadir dengan semua
// kode konstan di midpoint (2^(bits-1)-1 tersimpan) pada layout yang
// dinyatakan — pola checkpoint GPTQModel/ExLlama yang disensus T41.2.
type GPTQLinearMetadata struct {
	SchemaVersion       int                          `json:"schema_version"`
	Bits                int                          `json:"bits"`
	GroupSize           int64                        `json:"group_size"`
	Symmetric           bool                         `json:"symmetric"`
	DescAct             bool                         `json:"desc_act"`
	PackedAxis          QuantizedPackedAxis          `json:"packed_axis"`
	ZeroPointConvention QuantizedZeroPointConvention `json:"zero_point_convention"`
	Rounding            QuantizedRounding            `json:"rounding"`
	// QzerosPackedAlongOutput memilih layout qzeros producer kedua;
	// lihat quantization.GPTQConfig.QzerosPackedAlongOutput.
	QzerosPackedAlongOutput bool `json:"qzeros_packed_along_output,omitempty"`
}

// NewGPTQLinearMetadata membangun metadata GPTQ yang konsisten: bidang
// turunan (sumbu, konvensi, pembulatan) diisi dari kombinasi yang diberikan
// lalu divalidasi.
func NewGPTQLinearMetadata(bits int, groupSize int64, symmetric, descAct, qzerosPackedAlongOutput bool) (GPTQLinearMetadata, error) {
	convention := QuantizedZeroPointStoredPlusOne
	if symmetric {
		convention = QuantizedZeroPointSymmetricMidpoint
	}
	m := GPTQLinearMetadata{
		SchemaVersion:           QuantizedLinearMetadataVersion,
		Bits:                    bits,
		GroupSize:               groupSize,
		Symmetric:               symmetric,
		DescAct:                 descAct,
		PackedAxis:              QuantizedPackedAxisInput,
		ZeroPointConvention:     convention,
		Rounding:                QuantizedRoundingExact,
		QzerosPackedAlongOutput: qzerosPackedAlongOutput,
	}
	if err := m.Validate(); err != nil {
		return GPTQLinearMetadata{}, err
	}
	return m, nil
}

// Validate memeriksa kontrak metadata GPTQ tanpa menyentuh tensor apa pun.
func (m GPTQLinearMetadata) Validate() error {
	if m.SchemaVersion != QuantizedLinearMetadataVersion {
		return fmt.Errorf("%w: GPTQ quantization metadata schema version %d, want %d", errs.ErrUnsupportedSerializationVersion, m.SchemaVersion, QuantizedLinearMetadataVersion)
	}
	if m.Bits != 2 && m.Bits != 4 && m.Bits != 8 {
		return fmt.Errorf("%w: GPTQ bits %d is unsupported; only 2/4/8-bit subset is implemented", errs.ErrUnsupportedOperation, m.Bits)
	}
	if err := validateQuantizedGroupSize(m.GroupSize); err != nil {
		return fmt.Errorf("GPTQ quantization metadata: %w", err)
	}
	if m.PackedAxis != QuantizedPackedAxisInput {
		return fmt.Errorf("%w: GPTQ packed axis %q, want %q", errs.ErrInvalidArgument, m.PackedAxis, QuantizedPackedAxisInput)
	}
	wantConvention := QuantizedZeroPointStoredPlusOne
	if m.Symmetric {
		wantConvention = QuantizedZeroPointSymmetricMidpoint
	}
	if m.ZeroPointConvention != wantConvention {
		return fmt.Errorf("%w: GPTQ zero-point convention %q does not match symmetric=%v, want %q", errs.ErrInvalidArgument, m.ZeroPointConvention, m.Symmetric, wantConvention)
	}
	if m.Rounding != QuantizedRoundingExact {
		return fmt.Errorf("%w: GPTQ rounding %q, want %q", errs.ErrInvalidArgument, m.Rounding, QuantizedRoundingExact)
	}
	return nil
}

// Config memetakan metadata ke konfigurasi decoder GPTQ yang ada.
func (m GPTQLinearMetadata) Config() quantization.GPTQConfig {
	return quantization.GPTQConfig{Bits: m.Bits, GroupSize: int(m.GroupSize), DescAct: m.DescAct, QzerosPackedAlongOutput: m.QzerosPackedAlongOutput}
}

// ArtifactQuantization adalah ringkasan level-manifest dari metadata ini.
func (m GPTQLinearMetadata) ArtifactQuantization() *ArtifactQuantization {
	return &ArtifactQuantization{Encoding: "gptq", Bits: m.Bits, GroupSize: m.GroupSize, WeightDType: "int32", ComputeDType: "float32"}
}

// AWQLinearMetadata adalah kontrak metadata satu bobot Linear AWQ.
// Hanya packing GEMM subset yang didukung; ZeroPoint=false adalah varian
// di luar subset (decoder mensyaratkan qzeros dengan konvensi
// stored-as-is) dan ditolak Validate secara eksplisit.
type AWQLinearMetadata struct {
	SchemaVersion       int                          `json:"schema_version"`
	Bits                int                          `json:"bits"`
	GroupSize           int64                        `json:"group_size"`
	Packing             string                       `json:"packing"`
	ZeroPoint           bool                         `json:"zero_point"`
	PackedAxis          QuantizedPackedAxis          `json:"packed_axis"`
	ZeroPointConvention QuantizedZeroPointConvention `json:"zero_point_convention"`
	Rounding            QuantizedRounding            `json:"rounding"`
}

// NewAWQLinearMetadata membangun metadata AWQ GEMM yang konsisten.
func NewAWQLinearMetadata(bits int, groupSize int64, zeroPoint bool) (AWQLinearMetadata, error) {
	m := AWQLinearMetadata{
		SchemaVersion:       QuantizedLinearMetadataVersion,
		Bits:                bits,
		GroupSize:           groupSize,
		Packing:             "gemm",
		ZeroPoint:           zeroPoint,
		PackedAxis:          QuantizedPackedAxisOutput,
		ZeroPointConvention: QuantizedZeroPointStoredAsIs,
		Rounding:            QuantizedRoundingExact,
	}
	if err := m.Validate(); err != nil {
		return AWQLinearMetadata{}, err
	}
	return m, nil
}

// Validate memeriksa kontrak metadata AWQ tanpa menyentuh tensor apa pun.
func (m AWQLinearMetadata) Validate() error {
	if m.SchemaVersion != QuantizedLinearMetadataVersion {
		return fmt.Errorf("%w: AWQ quantization metadata schema version %d, want %d", errs.ErrUnsupportedSerializationVersion, m.SchemaVersion, QuantizedLinearMetadataVersion)
	}
	if m.Bits != 2 && m.Bits != 4 && m.Bits != 8 {
		return fmt.Errorf("%w: AWQ bits %d is unsupported; only the GEMM 2/4/8-bit subset is implemented", errs.ErrUnsupportedOperation, m.Bits)
	}
	if err := validateQuantizedGroupSize(m.GroupSize); err != nil {
		return fmt.Errorf("AWQ quantization metadata: %w", err)
	}
	if packing := strings.ToLower(strings.TrimSpace(m.Packing)); packing != "gemm" {
		return fmt.Errorf("%w: AWQ packing %q is unsupported; only the GEMM packing subset is implemented (GEMV/GEMV-fast/marlin variants use a different lane order)", errs.ErrUnsupportedOperation, m.Packing)
	}
	if !m.ZeroPoint {
		return fmt.Errorf("%w: AWQ without zero point is unsupported; only the stored-as-is zero-point GEMM subset is implemented", errs.ErrUnsupportedOperation)
	}
	if m.PackedAxis != QuantizedPackedAxisOutput {
		return fmt.Errorf("%w: AWQ packed axis %q, want %q", errs.ErrInvalidArgument, m.PackedAxis, QuantizedPackedAxisOutput)
	}
	if m.ZeroPointConvention != QuantizedZeroPointStoredAsIs {
		return fmt.Errorf("%w: AWQ zero-point convention %q, want %q", errs.ErrInvalidArgument, m.ZeroPointConvention, QuantizedZeroPointStoredAsIs)
	}
	if m.Rounding != QuantizedRoundingExact {
		return fmt.Errorf("%w: AWQ rounding %q, want %q", errs.ErrInvalidArgument, m.Rounding, QuantizedRoundingExact)
	}
	return nil
}

// Config memetakan metadata ke konfigurasi decoder AWQ yang ada.
func (m AWQLinearMetadata) Config() quantization.AWQConfig {
	return quantization.AWQConfig{Bits: m.Bits, GroupSize: int(m.GroupSize), Packing: m.Packing}
}

// ArtifactQuantization adalah ringkasan level-manifest dari metadata ini.
func (m AWQLinearMetadata) ArtifactQuantization() *ArtifactQuantization {
	return &ArtifactQuantization{Encoding: "awq", Bits: m.Bits, GroupSize: m.GroupSize, WeightDType: "int32", ComputeDType: "float32"}
}

// EXL2LinearMetadata adalah kontrak metadata satu bobot Linear EXL2.
// Bit width bersifat per grup dan dibaca dari tensor q_groups checkpoint
// pada validasi tensor-set; karena itu tidak ada bidang Bits tunggal di
// sini — satu angka nominal akan salah untuk alokasi variabel-bit.
type EXL2LinearMetadata struct {
	SchemaVersion       int                          `json:"schema_version"`
	GroupSizes          []int64                      `json:"group_sizes"`
	OutFeatures         int64                        `json:"out_features"`
	PackedAxis          QuantizedPackedAxis          `json:"packed_axis"`
	ZeroPointConvention QuantizedZeroPointConvention `json:"zero_point_convention"`
	Rounding            QuantizedRounding            `json:"rounding"`
}

// NewEXL2LinearMetadata membangun metadata EXL2 yang konsisten. GroupSizes
// disalin agar mutasi slice pemanggil tidak mengubah metadata terverifikasi.
func NewEXL2LinearMetadata(groupSizes []int64, outFeatures int64) (EXL2LinearMetadata, error) {
	m := EXL2LinearMetadata{
		SchemaVersion:       QuantizedLinearMetadataVersion,
		GroupSizes:          append([]int64(nil), groupSizes...),
		OutFeatures:         outFeatures,
		PackedAxis:          QuantizedPackedAxisColumnBitstream,
		ZeroPointConvention: QuantizedZeroPointSymmetricMidpoint,
		Rounding:            QuantizedRoundingHalfSteps,
	}
	if err := m.Validate(); err != nil {
		return EXL2LinearMetadata{}, err
	}
	return m, nil
}

// InFeatures adalah jumlah input logis dari GroupSizes (tercek overflow).
func (m EXL2LinearMetadata) InFeatures() (int64, error) {
	var total int64
	for _, size := range m.GroupSizes {
		if size < 0 || total > maxSafetensorsInt64-size {
			return 0, fmt.Errorf("%w: EXL2 group sizes overflow input feature count", errs.ErrShapeOverflow)
		}
		if size == 0 {
			return 0, fmt.Errorf("%w: EXL2 group size must be positive", errs.ErrInvalidArgument)
		}
		total += size
	}
	return total, nil
}

// Validate memeriksa kontrak metadata EXL2 tanpa menyentuh tensor apa pun.
func (m EXL2LinearMetadata) Validate() error {
	if m.SchemaVersion != QuantizedLinearMetadataVersion {
		return fmt.Errorf("%w: EXL2 quantization metadata schema version %d, want %d", errs.ErrUnsupportedSerializationVersion, m.SchemaVersion, QuantizedLinearMetadataVersion)
	}
	if len(m.GroupSizes) == 0 {
		return fmt.Errorf("%w: EXL2 group sizes are required", errs.ErrInvalidArgument)
	}
	if _, err := m.InFeatures(); err != nil {
		return err
	}
	if m.OutFeatures <= 0 {
		return fmt.Errorf("%w: EXL2 out features must be positive", errs.ErrInvalidArgument)
	}
	if m.PackedAxis != QuantizedPackedAxisColumnBitstream {
		return fmt.Errorf("%w: EXL2 packed axis %q, want %q", errs.ErrInvalidArgument, m.PackedAxis, QuantizedPackedAxisColumnBitstream)
	}
	if m.ZeroPointConvention != QuantizedZeroPointSymmetricMidpoint {
		return fmt.Errorf("%w: EXL2 zero-point convention %q, want %q", errs.ErrInvalidArgument, m.ZeroPointConvention, QuantizedZeroPointSymmetricMidpoint)
	}
	if m.Rounding != QuantizedRoundingHalfSteps {
		return fmt.Errorf("%w: EXL2 rounding %q, want %q", errs.ErrInvalidArgument, m.Rounding, QuantizedRoundingHalfSteps)
	}
	return nil
}

// Config memetakan metadata ke konfigurasi decoder EXL2 yang ada.
// GroupSizes disalin agar hasil tidak berbagi backing dengan metadata.
func (m EXL2LinearMetadata) Config() quantization.EXL2Config {
	return quantization.EXL2Config{GroupSizes: append([]int64(nil), m.GroupSizes...), OutFeatures: m.OutFeatures}
}

// ArtifactQuantization adalah ringkasan level-manifest dari metadata ini.
// Bits sengaja 0 (dikosongkan): bit width EXL2 per grup, bukan satu angka;
// detail otoritatifnya adalah metadata EXL2LinearMetadata itu sendiri.
func (m EXL2LinearMetadata) ArtifactQuantization() *ArtifactQuantization {
	return &ArtifactQuantization{Encoding: "exl2", WeightDType: "int32", ComputeDType: "float32"}
}

func validateQuantizedGroupSize(groupSize int64) error {
	if groupSize == -1 || groupSize > 0 {
		if groupSize > int64(^uint32(0)>>1) {
			return fmt.Errorf("%w: quantization group size %d exceeds supported range", errs.ErrInvalidArgument, groupSize)
		}
		return nil
	}
	return fmt.Errorf("%w: quantization group size %d must be positive or -1 (single group)", errs.ErrInvalidArgument, groupSize)
}
