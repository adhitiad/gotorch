package interop

import (
	"bytes"
	"context"
	"encoding/binary"
	"hash/crc32"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func buildBughuntONNXModel(t *testing.T) *ONNXModel {
	t.Helper()
	model, err := NewONNXModel(8, 13, "bughunt-d1")
	if err != nil {
		t.Fatal(err)
	}
	if err := model.AddInput(ONNXValueInfo{Name: "x", DType: dtype.Float32, Shape: []int64{2}}); err != nil {
		t.Fatal(err)
	}
	if err := model.AddNode(ONNXNode{Name: "add", OpType: "Add", Inputs: []string{"x", "x"}, Outputs: []string{"y"}}); err != nil {
		t.Fatal(err)
	}
	if err := model.AddOutput(ONNXValueInfo{Name: "y", DType: dtype.Float32, Shape: []int64{2}}); err != nil {
		t.Fatal(err)
	}
	return model
}

// Regresi D1-1 (deterministik): operasi publik pada model tertutup
// harus gagal bersih, bukan bekerja pada map yang sudah dikuras.
func TestONNXModelOpsAfterCloseRejected(t *testing.T) {
	model := buildBughuntONNXModel(t)
	if err := model.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := MarshalONNX(model); err == nil {
		t.Fatal("MarshalONNX after Close succeeded, want error")
	}
	if err := model.Validate(); err == nil {
		t.Fatal("Validate after Close succeeded, want error")
	}
	if err := model.AddInput(ONNXValueInfo{Name: "z", DType: dtype.Float32, Shape: []int64{1}}); err == nil {
		t.Fatal("AddInput after Close succeeded, want error")
	}
	if err := model.SetLimits(DefaultONNXLimits()); err == nil {
		t.Fatal("SetLimits after Close succeeded, want error")
	}
}

// Regresi D1-1 (konkuren): Marshal/Validate/AddInput konkuren
// dengan Close tidak boleh fatal concurrent map access.
func TestONNXModelConcurrentMarshalValidateClose(t *testing.T) {
	model := buildBughuntONNXModel(t)
	weight, err := tensor.From([]float32{1, 2, 3, 4}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer weight.Close()
	if err := model.SetInitializer("w", weight); err != nil {
		t.Fatal(err)
	}

	var wg sync.WaitGroup
	stop := make(chan struct{})
	for i := 0; i < 3; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				select {
				case <-stop:
					return
				default:
				}
				_, _ = MarshalONNX(model)
				_ = model.Validate()
			}
		}()
	}
	time.Sleep(30 * time.Millisecond)
	_ = model.Close()
	close(stop)
	done := make(chan struct{})
	go func() { wg.Wait(); close(done) }()
	select {
	case <-done:
	case <-time.After(10 * time.Second):
		t.Fatal("concurrent Marshal/Validate did not finish after Close")
	}
}

// Regresi D1-3: executor menolak graf builder dengan redefinisi
// nama nilai (output node == nama input), yang membocorkan retain
// dan dapat menimpa tensor input pemanggil pada jalur QOp.
func TestONNXExecutorRejectsRedefinitionGraph(t *testing.T) {
	model, err := NewONNXModel(8, 13, "redef")
	if err != nil {
		t.Fatal(err)
	}
	if err := model.AddInput(ONNXValueInfo{Name: "x", DType: dtype.Float32, Shape: []int64{2}}); err != nil {
		t.Fatal(err)
	}
	if err := model.AddInput(ONNXValueInfo{Name: "w", DType: dtype.Float32, Shape: []int64{2}}); err != nil {
		t.Fatal(err)
	}
	if err := model.AddNode(ONNXNode{Name: "add1", OpType: "Add", Inputs: []string{"x", "w"}, Outputs: []string{"x"}}); err != nil {
		t.Fatal(err)
	}
	if err := model.AddNode(ONNXNode{Name: "add2", OpType: "Add", Inputs: []string{"x", "w"}, Outputs: []string{"y"}}); err != nil {
		t.Fatal(err)
	}
	if err := model.AddOutput(ONNXValueInfo{Name: "y", DType: dtype.Float32, Shape: []int64{2}}); err != nil {
		t.Fatal(err)
	}
	if _, err := NewONNXExecutor(model, compute.NewReferenceCPUBackend()); err == nil {
		t.Fatal("NewONNXExecutor accepted graph redefining input x, want validation error")
	}
}

// Regresi D1-6: metode ONNXExecutor nil-safe (tidak panic).
func TestONNXExecutorNilSafety(t *testing.T) {
	var e *ONNXExecutor
	if got := e.FallbackCount(); got != 0 {
		t.Fatalf("nil FallbackCount = %d, want 0", got)
	}
	if err := e.Close(); err != nil {
		t.Fatalf("nil Close = %v, want nil", err)
	}
	if _, err := e.Run(context.Background(), nil); err == nil {
		t.Fatal("nil Run succeeded, want error")
	}
	zero := &ONNXExecutor{}
	if _, err := zero.Run(context.Background(), nil); err == nil {
		t.Fatal("zero-value Run succeeded, want error (model nil)")
	}
	if err := zero.Close(); err != nil {
		t.Fatalf("zero-value Close = %v, want nil", err)
	}
}

// Regresi D1-2: total semua shard dibandingkan ke budget total
// kontrak, bukan ke batas per-file parser.
func TestSafetensorsShardedTotalNotClampedToPerFileLimit(t *testing.T) {
	dir := t.TempDir()
	writeShardedSafetensorsFixture(t, dir, false)
	info1, err := os.Stat(filepath.Join(dir, shardedFile1))
	if err != nil {
		t.Fatal(err)
	}
	info2, err := os.Stat(filepath.Join(dir, shardedFile2))
	if err != nil {
		t.Fatal(err)
	}
	maxShard := info1.Size()
	if info2.Size() > maxShard {
		maxShard = info2.Size()
	}
	contract := DefaultArtifactContractLimits()
	fileLimits := DefaultSafetensorsLimits()
	fileLimits.MaxFileBytes = maxShard
	fileLimits.MaxHeaderBytes = maxShard
	adapter, err := NewSafetensorsArtifactAdapter(contract, fileLimits)
	if err != nil {
		t.Fatal(err)
	}
	if adapter.contract.MaxTotalBytes != contract.MaxTotalBytes {
		t.Fatalf("contract MaxTotalBytes = %d, want %d (tidak di-clamp ke per-file)", adapter.contract.MaxTotalBytes, contract.MaxTotalBytes)
	}
	if adapter.fileLimits.MaxFileBytes != maxShard {
		t.Fatalf("parser MaxFileBytes = %d, want per-file %d", adapter.fileLimits.MaxFileBytes, maxShard)
	}
	if _, err := adapter.Inspect(context.Background(), ArtifactLocator{Path: dir}); err != nil {
		t.Fatalf("Inspect sharded total > per-file limit: %v", err)
	}
}

// Regresi D1-5: Inspect/Open NPZ menolak entri yang panjang stream
// aktualnya tidak sama dengan deklarasi central directory.
func TestNPZInspectRejectsDeclaredSizeMismatch(t *testing.T) {
	full := buildNPYBytes("<f4", false, []int64{2}, npyF32LEPayload(1, 2), 1)
	// Data stream terpotong tepat sesudah header NPY yang valid;
	// central directory tetap mendeklarasikan ukuran penuh.
	const headerEnd = 128 // panjang header NPY v1 yang dibangun buildNPYBytes (prefix 10 + dict terpad)
	truncated := full[:headerEnd]
	if len(truncated) >= len(full) {
		t.Fatalf("fixture truncated len=%d full=%d, want truncated < full", len(truncated), len(full))
	}
	archive := buildLyingNPZArchive(t, "a.weight.npy", truncated, uint32(len(full)))

	path := writeNPYFixture(t, "model.npz", archive)
	adapter, err := NewDefaultNPZArtifactAdapter()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := adapter.Inspect(context.Background(), ArtifactLocator{Path: path}); err == nil {
		t.Fatal("Inspect accepted NPZ entry whose declared size lies about stream length")
	}
}

// buildLyingNPZArchive membangun arsip ZIP Store satu entri secara
// manual: data aktual terpotong (truncated), CRC atas data aktual,
// tetapi ukuran uncompressed pada central (dan local) header
// mendeklarasikan declaredUncompressed yang lebih besar.
func buildLyingNPZArchive(t *testing.T, name string, truncated []byte, declaredUncompressed uint32) []byte {
	t.Helper()
	crc := crc32.ChecksumIEEE(truncated)
	compSize := uint32(len(truncated))
	var buf bytes.Buffer
	pos := uint32(0)
	writeU16 := func(v uint16) { _ = binary.Write(&buf, binary.LittleEndian, v) }
	writeU32 := func(v uint32) { _ = binary.Write(&buf, binary.LittleEndian, v) }
	// Local file header.
	buf.WriteString("PK\x03\x04")
	writeU16(20) // version needed
	writeU16(0)  // flags
	writeU16(0)  // method Store
	writeU16(0)  // time
	writeU16(0)  // date
	writeU32(crc)
	writeU32(compSize)
	writeU32(declaredUncompressed)
	writeU16(uint16(len(name)))
	writeU16(0) // extra
	buf.WriteString(name)
	buf.Write(truncated)
	pos += uint32(buf.Len())
	cdStart := pos
	// Central directory header.
	buf.WriteString("PK\x01\x02")
	writeU16(20) // version made by
	writeU16(20) // version needed
	writeU16(0)  // flags
	writeU16(0)  // method
	writeU16(0)  // time
	writeU16(0)  // date
	writeU32(crc)
	writeU32(compSize)
	writeU32(declaredUncompressed)
	writeU16(uint16(len(name)))
	writeU16(0) // extra
	writeU16(0) // comment
	writeU16(0) // disk start
	writeU16(0) // internal attrs
	writeU32(0) // external attrs
	writeU32(0) // local header offset
	buf.WriteString(name)
	cdSize := uint32(buf.Len()) - cdStart
	// End of central directory.
	buf.WriteString("PK\x05\x06")
	writeU16(0)
	writeU16(0)
	writeU16(1)
	writeU16(1)
	writeU32(cdSize)
	writeU32(cdStart)
	writeU16(0)
	return buf.Bytes()
}
