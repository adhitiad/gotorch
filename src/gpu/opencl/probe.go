package opencl

// RuntimeDetected melaporkan apakah library runtime OpenCL terdeteksi.
// Ini bukan bukti bahwa device GPU fisik dapat menjalankan kernel GoTorch.
func RuntimeDetected() bool { return probeRuntimeAvailable() }

// ProbeGPUDevices melakukan probing device GPU melalui runtime OpenCL vendor.
// Hasil kosong tanpa error berarti runtime ada tetapi tidak ada device GPU,
// atau probing tidak didukung pada platform ini.
func ProbeGPUDevices() ([]DeviceInfo, error) { return probeGPUDevices() }
