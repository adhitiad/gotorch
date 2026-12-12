package interop

import (
	"crypto/sha256"
	"encoding/hex"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/quantization"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Pin fixture T41.2/T41.3 (audit T41.0 §3 ditambah model dasar BF16 yang
// dipin dengan metode yang sama pada sesi T41.2). Test di berkas-berkas ini
// adalah gerbang env: GOTORCH_T41_FIXTURE_DIR menunjuk direktori berisi
// subdirektori gptq/ awq/ exl2/ base/, masing-masing dengan file safetensors
// terpin dan config.json pada revisi yang sama. Tanpa variabel itu test
// dilewati; bila variabel diset, ketidakcocokan hash adalah kegagalan.
// Byte fixture tidak pernah di-vendor ke repo.
const (
	t41GPTQRevision  = "c34a4a91629f09f73a285f32dbd26106b033c654"
	t41GPTQFile      = "model.safetensors"
	t41GPTQSHA256    = "44a35e86a46fe9735e3d8bc85a3c015a6d5d51dbf9917f907b18593dbe8bac3a"
	t41AWQRevision   = "db09cd27ead7fee40cdee309693cf83601b9c899"
	t41AWQFile       = "model.safetensors"
	t41AWQSHA256     = "c50d807b7bed7ff314308972e0f4bcf4e5a70bc60ad88fc7df53940831ed0c1b"
	t41BaseRevision  = "7ae557604adf67be50417f59c2c2f167def9a775"
	t41BaseFile      = "model.safetensors"
	t41BaseSHA256    = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
	t41EXL2Revision  = "658760235749b52278d7dbc7523626b6dd32fc8c"
	t41EXL2File      = "output.safetensors"
	t41EXL2SHA256    = "169b98d8f6c82690a2dd9b06789b2b802c466d81d820e3fce020b140e0f35207"
	t41PinnedEnvName = "GOTORCH_T41_FIXTURE_DIR"
)

func t41PinnedPath(t *testing.T, rel string) string {
	t.Helper()
	root := os.Getenv(t41PinnedEnvName)
	if root == "" {
		t.Skipf("%s not set; pinned T41 fixture qualification skipped", t41PinnedEnvName)
	}
	return filepath.Join(root, rel)
}

func t41PinnedSHA256(t *testing.T, path, want string) {
	t.Helper()
	file, err := os.Open(path)
	if err != nil {
		t.Fatalf("open pinned fixture %s: %v", path, err)
	}
	defer file.Close()
	hash := sha256.New()
	if _, err := io.Copy(hash, file); err != nil {
		t.Fatalf("hash pinned fixture %s: %v", path, err)
	}
	if got := hex.EncodeToString(hash.Sum(nil)); got != want {
		t.Fatalf("pinned fixture %s SHA-256 = %s, want %s (bytes are not the pinned revision)", path, got, want)
	}
}

func t41Limits() SafetensorsLimits {
	limits := DefaultSafetensorsLimits()
	limits.MaxFileBytes = 2 << 30
	limits.MaxElements = 1 << 50
	limits.MaxTensors = 8192
	return limits
}

// t41LoadTensors memuat seluruh tensor satu file terpin ke peta, menutupnya
// saat test selesai. Tensor hasil SafetensorsFile.Tensor adalah owned oleh
// test ini.
func t41LoadTensors(t *testing.T, path string) (map[string]*tensor.Tensor, *SafetensorsFile) {
	t.Helper()
	parsed, err := ReadSafetensorsFile(path, t41Limits())
	if err != nil {
		t.Fatalf("ReadSafetensorsFile %s: %v", path, err)
	}
	tensors := make(map[string]*tensor.Tensor)
	for _, name := range parsed.Names() {
		value, err := parsed.Tensor(name)
		if err != nil {
			t.Fatalf("tensor %s: %v", name, err)
		}
		tensors[name] = value
	}
	t.Cleanup(func() {
		for _, value := range tensors {
			_ = value.Close()
		}
	})
	return tensors, parsed
}

func t41CountSuffix(tensors map[string]*tensor.Tensor, suffix string) int {
	count := 0
	for name := range tensors {
		if strings.HasSuffix(name, suffix) {
			count++
		}
	}
	return count
}

// t41ParityVsBase membandingkan tensor dekuantisasi F32 terhadap bobot
// BF16 model dasar dengan nama yang sama. Metrik yang dilaporkan adalah
// bukti seperti: korelasi mendekati 1 membuktikan tafsir packing benar
// (salah urutan lane akan mengkorelasikan nol), dan relL2 kecil membuktikan
// skala/zero point benar.
func t41ParityVsBase(t *testing.T, base map[string]*tensor.Tensor, dense *tensor.Tensor, baseName string) {
	t.Helper()
	t41ParityCore(t, base, dense, baseName, nil, 0.25)
}

// t41FoldedParityVsBase membandingkan dekuantisasi AWQ setelah folding
// channel-scale AWQ: bobot AWQ tersimpan adalah W*s per channel input dan
// norm pendahulu di checkpoint AWQ adalah normBase/s. Membandingkan
// dekuantisasi mentah terhadap W base karenanya salah referensi; yang
// benar adalah got_j * (normAWQ_j/normBase_j) terhadap W_j. (Sensus sesi
// T41.2: gain per channel terhadap base berkorelasi 0.995–0.999 dengan
// kebalikan rasio norm tersebut.)
func t41FoldedParityVsBase(t *testing.T, base, awq map[string]*tensor.Tensor, dense *tensor.Tensor, baseName, normName string) {
	t.Helper()
	ratio := t41NormRatio(t, awq, base, normName)
	t41ParityCore(t, base, dense, baseName, ratio, 0.30)
}

func t41NormRatio(t *testing.T, awq, base map[string]*tensor.Tensor, normName string) []float64 {
	t.Helper()
	awqNorm, ok := awq[normName]
	if !ok {
		t.Fatalf("awq norm tensor %q missing", normName)
	}
	baseNorm, ok := base[normName]
	if !ok {
		t.Fatalf("base norm tensor %q missing", normName)
	}
	awqFloat, err := quantization.ConvertTensorToFloat32(awqNorm)
	if err != nil {
		t.Fatalf("convert awq norm %s: %v", normName, err)
	}
	defer awqFloat.Close()
	baseFloat, err := quantization.ConvertTensorToFloat32(baseNorm)
	if err != nil {
		t.Fatalf("convert base norm %s: %v", normName, err)
	}
	defer baseFloat.Close()
	awqValues, err := tensor.Read[float32](awqFloat)
	if err != nil {
		t.Fatalf("read awq norm %s: %v", normName, err)
	}
	baseValues, err := tensor.Read[float32](baseFloat)
	if err != nil {
		t.Fatalf("read base norm %s: %v", normName, err)
	}
	if len(awqValues) != len(baseValues) {
		t.Fatalf("norm %s length awq=%d base=%d", normName, len(awqValues), len(baseValues))
	}
	ratio := make([]float64, len(baseValues))
	for i := range ratio {
		if baseValues[i] == 0 || math.IsNaN(float64(baseValues[i])) || math.IsInf(float64(baseValues[i]), 0) {
			t.Fatalf("base norm %s[%d] = %v, cannot fold", normName, i, baseValues[i])
		}
		ratio[i] = float64(awqValues[i]) / float64(baseValues[i])
	}
	return ratio
}

func t41ParityCore(t *testing.T, base map[string]*tensor.Tensor, dense *tensor.Tensor, baseName string, columnScale []float64, relMax float64) {
	t.Helper()
	baseTensor, ok := base[baseName]
	if !ok {
		t.Fatalf("base tensor %q missing", baseName)
	}
	converted, err := quantization.ConvertTensorToFloat32(baseTensor)
	if err != nil {
		t.Fatalf("ConvertTensorToFloat32 %s: %v", baseName, err)
	}
	defer converted.Close()
	want, err := tensor.Read[float32](converted)
	if err != nil {
		t.Fatalf("read base %s: %v", baseName, err)
	}
	got, err := tensor.Read[float32](dense)
	if err != nil {
		t.Fatalf("read dequantized: %v", err)
	}
	if len(got) != len(want) {
		t.Fatalf("parity %s: dequantized %d elements, base %d", baseName, len(got), len(want))
	}
	var inFeatures int64
	if columnScale != nil {
		metadata, err := dense.Metadata()
		if err != nil {
			t.Fatalf("dense Metadata: %v", err)
		}
		dims := metadata.Shape().Dims()
		if len(dims) != 2 {
			t.Fatalf("parity %s: folded comparison requires rank-2 dense, got %v", baseName, dims)
		}
		inFeatures = dims[1]
		if int64(len(columnScale)) != inFeatures {
			t.Fatalf("parity %s: column scale length %d, want inFeatures %d", baseName, len(columnScale), inFeatures)
		}
	}
	var sumGot, sumWant, sumGG, sumWW, sumGW, sumErrSq, sumWW2 float64
	for i := range got {
		if math.IsNaN(float64(got[i])) || math.IsInf(float64(got[i]), 0) {
			t.Fatalf("parity %s: dequantized value %d is not finite: %v", baseName, i, got[i])
		}
		g, w := float64(got[i]), float64(want[i])
		if columnScale != nil {
			g *= columnScale[int64(i)%inFeatures]
		}
		sumGot += g
		sumWant += w
		sumGG += g * g
		sumWW += w * w
		sumGW += g * w
		d := g - w
		sumErrSq += d * d
		sumWW2 += w * w
	}
	n := float64(len(got))
	cov := sumGW/n - (sumGot/n)*(sumWant/n)
	varGot := sumGG/n - (sumGot/n)*(sumGot/n)
	varWant := sumWW/n - (sumWant/n)*(sumWant/n)
	corr := 0.0
	if varGot > 0 && varWant > 0 {
		corr = cov / math.Sqrt(varGot*varWant)
	}
	relL2 := math.Sqrt(sumErrSq / sumWW2)
	t.Logf("parity %s: elements=%d corr=%.6f relL2=%.6f", baseName, len(got), corr, relL2)
	// Ambang longgar atas: korelasi tafsir salah mendekati 0 dan relL2
	// orde 1; ambang ini memisahkan tafsir benar dari salah dengan margin
	// besar. Angka terukur sesi kualifikasi dicatat di audit T41.2.
	if corr < 0.95 {
		t.Fatalf("parity %s: correlation %.6f < 0.95 (packing interpretation likely wrong)", baseName, corr)
	}
	if relL2 > relMax {
		t.Fatalf("parity %s: relative L2 %.6f > %.2f (scale/zero-point interpretation likely wrong)", baseName, relL2, relMax)
	}
}

func t41ConfigQuantization(t *testing.T, dir string) *HuggingFaceQuantizationConfig {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		t.Fatalf("read pinned config.json in %s: %v", dir, err)
	}
	raw, found, err := HuggingFaceQuantizationConfigRaw(data, DefaultHuggingFaceLimits())
	if err != nil {
		t.Fatalf("extract quantization_config: %v", err)
	}
	if !found {
		t.Fatalf("config.json in %s has no quantization_config", dir)
	}
	parsed, err := ParseHuggingFaceQuantizationConfig(raw, DefaultHuggingFaceLimits())
	if err != nil {
		t.Fatalf("parse pinned quantization_config: %v", err)
	}
	return parsed
}

func t41RequireBase(t *testing.T, root string) map[string]*tensor.Tensor {
	t.Helper()
	basePath := filepath.Join(root, "base", t41BaseFile)
	t41PinnedSHA256(t, basePath, t41BaseSHA256)
	base, _ := t41LoadTensors(t, basePath)
	return base
}
