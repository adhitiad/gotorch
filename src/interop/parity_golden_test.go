package interop

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"reflect"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func goldenSafetensorsBytes(t *testing.T) []byte {
	t.Helper()
	header := `{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}`
	var prefix [8]byte
	binary.LittleEndian.PutUint64(prefix[:], uint64(len(header)))
	data := append(prefix[:], []byte(header)...)
	return append(data, float32Raw(2, 3)...)
}

func TestSpecGoldenSafetensors(t *testing.T) {
	file, err := ParseSafetensors(goldenSafetensorsBytes(t), DefaultSafetensorsLimits())
	if err != nil {
		t.Fatalf("ParseSafetensors: %v", err)
	}
	metadata, ok := file.Metadata("w")
	if !ok || metadata.DType != dtype.Float32 || metadata.Shape.Dims()[0] != 2 {
		t.Fatalf("metadata = %+v/%v", metadata, ok)
	}
	value, err := file.Tensor("w")
	if err != nil {
		t.Fatalf("Tensor: %v", err)
	}
	defer value.Close()
	values, err := tensor.Read[float32](value)
	if err != nil {
		t.Fatalf("tensor.Read: %v", err)
	}
	if !reflect.DeepEqual(values, []float32{2, 3}) {
		t.Fatalf("values = %v", values)
	}
}

func goldenNativeBytes(t *testing.T) []byte {
	t.Helper()
	payload := []byte("payload-parity")
	digest := sha256.Sum256(payload)
	header, err := json.Marshal(nativeHeader{
		Kind:           string(NativeKindState),
		PayloadVersion: 1,
		PayloadBytes:   uint64(len(payload)),
		PayloadSHA256:  hex.EncodeToString(digest[:]),
		Metadata:       map[string]string{"source": "spec"},
	})
	if err != nil {
		t.Fatalf("json.Marshal: %v", err)
	}
	headerDigest := sha256.Sum256(header)
	data := append([]byte(nil), nativeMagic[:]...)
	data = append(data, 1, 0, 0, 0)
	var headerLength [4]byte
	binary.LittleEndian.PutUint32(headerLength[:], uint32(len(header)))
	data = append(data, headerLength[:]...)
	data = append(data, headerDigest[:]...)
	data = append(data, header...)
	return append(data, payload...)
}

func TestSpecGoldenNativeContainer(t *testing.T) {
	file, err := ParseNative(goldenNativeBytes(t), DefaultNativeLimits())
	if err != nil {
		t.Fatalf("ParseNative: %v", err)
	}
	if file.Version != 1 || file.Kind != NativeKindState || file.PayloadVersion != 1 {
		t.Fatalf("header = %+v", file)
	}
	if string(file.Payload()) != "payload-parity" {
		t.Fatalf("payload = %q", file.Payload())
	}
	if file.CustomMetadata()["source"] != "spec" {
		t.Fatalf("metadata = %v", file.CustomMetadata())
	}
	if err := file.Verify(); err != nil {
		t.Fatalf("Verify: %v", err)
	}
}

func goldenONNXTypedInitializer() []byte {
	tensorProto := pbVarint(1, 2)
	tensorProto = append(tensorProto, pbVarint(2, 1)...)
	tensorProto = append(tensorProto, pbString(4, "w")...)
	tensorProto = append(tensorProto, pbFixed32(6, 2)...)
	tensorProto = append(tensorProto, pbFixed32(6, 3)...)
	graph := pbMessage(5, tensorProto)
	graph = append(graph, pbMessage(12, onnxValueInfo("w", 1, 2))...)
	return onnxModelBytes(8, 13, graph)
}

func TestSpecGoldenONNXTypedFields(t *testing.T) {
	model, err := ParseONNX(goldenONNXTypedInitializer(), DefaultONNXLimits())
	if err != nil {
		t.Fatalf("ParseONNX: %v", err)
	}
	defer model.Close()
	weight, err := model.Initializer("w")
	if err != nil {
		t.Fatalf("Initializer: %v", err)
	}
	defer weight.Close()
	values, err := tensor.Read[float32](weight)
	if err != nil {
		t.Fatalf("tensor.Read: %v", err)
	}
	if !reflect.DeepEqual(values, []float32{2, 3}) {
		t.Fatalf("typed initializer values = %v", values)
	}
}

func TestMalformedFilesAcrossFormats(t *testing.T) {
	t.Run("safetensors truncated payload", func(t *testing.T) {
		data := goldenSafetensorsBytes(t)
		if _, err := ParseSafetensors(data[:len(data)-1], DefaultSafetensorsLimits()); err == nil {
			t.Fatal("truncated safetensors payload was accepted")
		}
	})
	t.Run("native digest mismatch", func(t *testing.T) {
		data := goldenNativeBytes(t)
		data[len(data)-1] ^= 0xff
		if _, err := ParseNative(data, DefaultNativeLimits()); err == nil {
			t.Fatal("corrupt native payload was accepted")
		}
	})
	t.Run("onnx truncated initializer", func(t *testing.T) {
		data := goldenONNXTypedInitializer()
		if _, err := ParseONNX(data[:len(data)-2], DefaultONNXLimits()); err == nil {
			t.Fatal("truncated ONNX model was accepted")
		}
	})
}
