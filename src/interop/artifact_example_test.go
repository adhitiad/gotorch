package interop_test

import (
	"encoding/binary"
	"fmt"

	"github.com/adhitiad/gotorch/src/interop"
)

func ExampleDetectArtifactHeader() {
	header := make([]byte, 16)
	copy(header, []byte("GGUF"))
	binary.LittleEndian.PutUint32(header[4:8], 3)
	det, err := interop.DetectArtifactHeader(header, interop.DefaultArtifactContractLimits())
	if err != nil {
		panic(err)
	}
	fmt.Println(det.Format, det.Version, det.Kind, det.Evidence)

	// Output:
	// gguf 3 storage content
}

func ExampleNewDefaultArtifactAdapterRegistry() {
	registry, err := interop.NewDefaultArtifactAdapterRegistry()
	if err != nil {
		panic(err)
	}
	fmt.Println(registry.Formats())

	// Output:
	// [gguf native npy npz onnx raw-manifest safetensors]
}
