//go:build windows && gotorch_vulkan

package vulkan

import (
	"context"
	"encoding/binary"
	"math"
	"os"
	"os/exec"
	"testing"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/gpu"
)

// Tes di paket ini adalah satu-satunya sumber klaim eksekusi Vulkan fisik.
// Semua di-gate di balik GOTORCH_VULKAN_HARDWARE=1 dan build tag
// gotorch_vulkan; tanpa itu tes skip dan tidak ada klaim hardware.
//
// Isolasi subprocess: beberapa driver Vulkan (terdapat pada host tertentu)
// crash (access violation) di dalam vkAllocateCommandBuffers/vkAllocate-
// DescriptorSets meskipun handle valid. Agar crash driver tidak mematikan
// binari tes, verifikasi compute dijalankan ulang sebagai subprocess; induk
// melaporkan hasil subprocess secara bersih.

const hwChildEnv = "GOTORCH_VK_HW_CHILD"

func hardwareEnabled() bool { return os.Getenv("GOTORCH_VULKAN_HARDWARE") == "1" }

func testDevice() accelerator.Device {
	return accelerator.Device{Kind: accelerator.DeviceKindGPU, ID: "vulkan:0"}
}

// hardwareSubprocess menjalankan work dalam subprocess yang dieksekusi ulang.
// Jika subprocess crash (mis. bug driver) atau gagal, induk melaporkan error
// yang jelas tanpa membunuh binari tes.
func hardwareSubprocess(t *testing.T, work func(*testing.T)) {
	t.Helper()
	if os.Getenv(hwChildEnv) == "1" {
		work(t)
		return
	}
	exe, err := os.Executable()
	if err != nil {
		t.Fatalf("os.Executable: %v", err)
	}
	cmd := exec.Command(exe, "-test.run=^"+t.Name()+"$", "-test.v", "-test.timeout=120s")
	cmd.Env = append(os.Environ(), hwChildEnv+"=1", "GOTORCH_VULKAN_HARDWARE=1")
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Errorf("verifikasi hardware gagal/crash (driver Vulkan mungkin tidak mendukung compute di host ini): %v\noutput:\n%s", err, out)
		return
	}
	t.Logf("subprocess hardware OK:\n%s", out)
}

func newHardwareRuntime(t *testing.T) *ComputeRuntime {
	t.Helper()
	rt, err := NewComputeRuntime(context.Background(), testDevice())
	if err != nil {
		t.Fatalf("NewComputeRuntime: %v", err)
	}
	t.Cleanup(func() { _ = rt.Close() })
	return rt
}

func f32ToBytes(v []float32) []byte {
	b := make([]byte, len(v)*4)
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(x))
	}
	return b
}

func bytesToF32(b []byte) []float32 {
	v := make([]float32, len(b)/4)
	for i := range v {
		v[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:]))
	}
	return v
}

func allocBuffer(t *testing.T, rt *ComputeRuntime, ctx context.Context, bytes int64) gpu.DeviceBuffer {
	t.Helper()
	buf, err := rt.Allocate(ctx, testDevice(), bytes)
	if err != nil {
		t.Fatalf("Allocate(%d): %v", bytes, err)
	}
	t.Cleanup(func() { _ = buf.Close() })
	return buf
}

func closeEnough(t *testing.T, got, want []float32, relTol float32, label string) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: length %d != %d", label, len(got), len(want))
	}
	for i := range got {
		w := want[i]
		g := got[i]
		diff := float32(math.Abs(float64(g - w)))
		scale := float32(math.Max(math.Abs(float64(w)), 1.0))
		if diff/scale > relTol {
			t.Fatalf("%s[%d] = %v, want %v (rel diff %v)", label, i, g, w, diff/scale)
		}
	}
}

func TestVulkanHardwareDeviceProps(t *testing.T) {
	if !hardwareEnabled() {
		t.Skip("set GOTORCH_VULKAN_HARDWARE=1 pada runner dengan perangkat Vulkan compute fisik")
	}
	hardwareSubprocess(t, func(t *testing.T) {
		rt := newHardwareRuntime(t)
		backend, ok := rt.backend.(*nativeBackendWindows)
		if !ok {
			t.Fatalf("backend bukan nativeBackendWindows: %T", rt.backend)
		}
		props := backend.Props()
		if props.Name == "" {
			t.Fatal("device name kosong; deteksi perangkat tidak berjalan")
		}
		if props.QueueFamilyCount == 0 {
			t.Fatal("queue family count nol")
		}
		t.Logf("perangkat Vulkan: %q api=0x%08x vendor=%d device=%d type=%d queueFamily=%d memType=%d",
			props.Name, props.APIVersion, props.VendorID, props.DeviceID, props.DeviceType, props.QueueFamily, props.MemoryTypeIndex)
	})
}

func TestVulkanHardwareElementwiseBinary(t *testing.T) {
	if !hardwareEnabled() {
		t.Skip("set GOTORCH_VULKAN_HARDWARE=1 pada runner dengan perangkat Vulkan compute fisik")
	}
	hardwareSubprocess(t, hardwareElementwiseBinary)
}

func TestVulkanHardwareElementwiseUnary(t *testing.T) {
	if !hardwareEnabled() {
		t.Skip("set GOTORCH_VULKAN_HARDWARE=1 pada runner dengan perangkat Vulkan compute fisik")
	}
	hardwareSubprocess(t, hardwareElementwiseUnary)
}

func TestVulkanHardwareReduce(t *testing.T) {
	if !hardwareEnabled() {
		t.Skip("set GOTORCH_VULKAN_HARDWARE=1 pada runner dengan perangkat Vulkan compute fisik")
	}
	hardwareSubprocess(t, hardwareReduce)
}

func TestVulkanHardwareMatMul(t *testing.T) {
	if !hardwareEnabled() {
		t.Skip("set GOTORCH_VULKAN_HARDWARE=1 pada runner dengan perangkat Vulkan compute fisik")
	}
	hardwareSubprocess(t, hardwareMatMul)
}

// TestVulkanHardwareTransfer memverifikasi jalur transfer host<->device
// (CopyH2D/CopyD2H/ReadAt/WriteAt) TANPA dispatch compute. Pada GPU terpadu
// jalur ini memakai memcpy host-visible (tanpa command buffer); pada GPU
// diskrit ia memakai staging + vkCmdCopyBuffer.
func TestVulkanHardwareTransfer(t *testing.T) {
	if !hardwareEnabled() {
		t.Skip("set GOTORCH_VULKAN_HARDWARE=1 pada runner dengan perangkat Vulkan compute fisik")
	}
	hardwareSubprocess(t, hardwareTransfer)
}

func hardwareTransfer(t *testing.T) {
	rt := newHardwareRuntime(t)
	ctx := context.Background()
	const n = 256
	buf := allocBuffer(t, rt, ctx, int64(n)*4)
	src := make([]float32, n)
	for i := range src {
		src[i] = float32(i) * 0.5
	}
	if err := rt.CopyH2D(ctx, buf, f32ToBytes(src)); err != nil {
		t.Fatalf("CopyH2D: %v", err)
	}
	got := make([]byte, n*4)
	if err := rt.CopyD2H(ctx, got, buf); err != nil {
		t.Fatalf("CopyD2H: %v", err)
	}
	closeEnough(t, bytesToF32(got), src, 1e-6, "CopyH2D/D2H")

	// Jalur storage.Storage (ReadAt/WriteAt) dengan offset parsial.
	w := make([]float32, 8)
	for i := range w {
		w[i] = float32(i) + 100
	}
	if _, err := buf.WriteAt(f32ToBytes(w), 16); err != nil {
		t.Fatalf("WriteAt: %v", err)
	}
	r := make([]byte, 32)
	if _, err := buf.ReadAt(r, 16); err != nil {
		t.Fatalf("ReadAt: %v", err)
	}
	closeEnough(t, bytesToF32(r), w, 1e-6, "ReadAt/WriteAt")
	// Verifikasi WriteAt di byte offset 16 (= float index 4) mengganti hanya
	// rentangnya; data di luar rentang tetap dari CopyH2D awal.
	full := make([]byte, n*4)
	if err := rt.CopyD2H(ctx, full, buf); err != nil {
		t.Fatalf("CopyD2H full: %v", err)
	}
	fv := bytesToF32(full)
	for i := 0; i < 4; i++ { // sebelum rentang tulis: tidak berubah
		if fv[i] != src[i] {
			t.Fatalf("index %d = %v, want %v (seharusnya tak berubah)", i, fv[i], src[i])
		}
	}
	for i := 0; i < len(w); i++ { // rentang tulis: hasil WriteAt
		if fv[4+i] != w[i] {
			t.Fatalf("index %d = %v, want %v (hasil WriteAt)", 4+i, fv[4+i], w[i])
		}
	}
	for i := 4 + len(w); i < n; i++ { // sesudah rentang tulis: tidak berubah
		if fv[i] != src[i] {
			t.Fatalf("index %d = %v, want %v (seharusnya tak berubah)", i, fv[i], src[i])
		}
	}
}

func TestVulkanHardwareRejectsNonFloat32(t *testing.T) {
	if !hardwareEnabled() {
		t.Skip("set GOTORCH_VULKAN_HARDWARE=1 pada runner dengan perangkat Vulkan compute fisik")
	}
	rt := newHardwareRuntime(t)
	ctx := context.Background()
	dev := testDevice()
	buf := allocBuffer(t, rt, ctx, 16)
	stream, err := rt.NewStream(ctx, dev)
	if err != nil {
		t.Fatalf("NewStream: %v", err)
	}
	defer stream.Close()
	err = rt.LaunchElementwise(ctx, stream, "add", dtype.Float64, buf, buf, buf, 2)
	if err == nil {
		t.Fatal("diharapkan error untuk dtype non-float32")
	}
}
