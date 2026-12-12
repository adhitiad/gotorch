package interop

import (
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// Parser SavedModel subset beku (T42.2). Nomor field protobuf dipin dari
// descriptor resmi TF 2.22: SavedModel.meta_graphs=2; MetaGraphDef.
// graph_def=2, signature_def=5; SignatureDef.inputs=1, outputs=2;
// map entry key=1, value=2; TensorInfo.name=1, dtype=2, tensor_shape=3.
//
// Hanya meta-graph yang signatures-nya dipilih yang GraphDef-nya diurai;
// meta-graph lain (mis. __saved_model_init_op pada SavedModel hasil
// tf.saved_model.save biasa) tidak disentuh selain batas ukurannya.

type tfMetaGraphRaw struct {
	graphData  []byte
	signatures map[string]*TFSignatureInfo
}

func parseTFSavedModelBytes(data []byte, limits ONNXLimits, signatureName string) (tfGraphDef, *TFSignatureInfo, error) {
	metas, err := parseTFSavedModelMetaGraphs(data, limits)
	if err != nil {
		return tfGraphDef{}, nil, err
	}
	if len(metas) == 0 {
		return tfGraphDef{}, nil, fmt.Errorf("%w: SavedModel has no meta graphs", errs.ErrInvalidSerialization)
	}
	selected, signature, err := selectTFMetaGraph(metas, signatureName)
	if err != nil {
		return tfGraphDef{}, nil, err
	}
	if len(selected.graphData) == 0 {
		return tfGraphDef{}, nil, fmt.Errorf("%w: selected SavedModel meta graph has no graph_def", errs.ErrInvalidSerialization)
	}
	graph, err := parseTFGraphDefBytes(selected.graphData, limits)
	if err != nil {
		return tfGraphDef{}, nil, err
	}
	return graph, signature, nil
}

func selectTFMetaGraph(metas []tfMetaGraphRaw, signatureName string) (tfMetaGraphRaw, *TFSignatureInfo, error) {
	if signatureName != "" {
		for _, meta := range metas {
			if sig, ok := meta.signatures[signatureName]; ok {
				return meta, sig, nil
			}
		}
		return tfMetaGraphRaw{}, nil, fmt.Errorf("%w: SavedModel signature %q not found", errs.ErrInvalidArgument, signatureName)
	}
	// Urutan preferensi deterministik; __saved_model_init_op tidak pernah
	// dipilih secara implisit.
	for _, preferred := range []string{"serving_default", "default"} {
		for _, meta := range metas {
			if sig, ok := meta.signatures[preferred]; ok {
				return meta, sig, nil
			}
		}
	}
	// Satu-satunya signature non-init pada satu-satunya meta-graph yang
	// memilikinya.
	var foundMeta tfMetaGraphRaw
	var foundSig *TFSignatureInfo
	count := 0
	for _, meta := range metas {
		for name, sig := range meta.signatures {
			if name == "__saved_model_init_op" {
				continue
			}
			count++
			foundMeta = meta
			foundSig = sig
		}
	}
	if count == 1 {
		return foundMeta, foundSig, nil
	}
	if count == 0 {
		return tfMetaGraphRaw{}, nil, fmt.Errorf("%w: SavedModel has no usable signature; export a frozen GraphDef or name a signature", errs.ErrInvalidArgument)
	}
	return tfMetaGraphRaw{}, nil, fmt.Errorf("%w: SavedModel has %d signatures; name one explicitly", errs.ErrInvalidArgument, count)
}

func parseTFSavedModelMetaGraphs(data []byte, limits ONNXLimits) ([]tfMetaGraphRaw, error) {
	reader := newPBReader(data, limits, 0)
	var metas []tfMetaGraphRaw
	for reader.pos < len(reader.data) {
		field, wire, err := reader.tag()
		if err != nil {
			return nil, err
		}
		switch field {
		case 2: // meta_graphs
			if wire != pbWireBytes {
				return nil, fmt.Errorf("%w: SavedModel.meta_graphs must be a message", errs.ErrInvalidSerialization)
			}
			meta, err := parseTFMetaGraphDef(reader, limits)
			if err != nil {
				return nil, err
			}
			metas = append(metas, meta)
			if len(metas) > limits.MaxNodes {
				return nil, resourceCountLimit("tensorflow_meta_graphs", len(metas), limits.MaxNodes)
			}
		default:
			if err := reader.skip(wire); err != nil {
				return nil, err
			}
		}
	}
	if err := reader.done(); err != nil {
		return nil, err
	}
	return metas, nil
}

func parseTFMetaGraphDef(r *pbReader, limits ONNXLimits) (tfMetaGraphRaw, error) {
	var meta tfMetaGraphRaw
	meta.signatures = make(map[string]*TFSignatureInfo)
	err := r.subMessage("tensorflow MetaGraphDef", func(inner *pbReader) error {
		for inner.pos < len(inner.data) {
			field, wire, err := inner.tag()
			if err != nil {
				return err
			}
			switch field {
			case 2: // graph_def: tangkap bytes mentah, urai hanya bila terpilih
				if wire != pbWireBytes {
					return fmt.Errorf("%w: MetaGraphDef.graph_def must be a message", errs.ErrInvalidSerialization)
				}
				raw, err := inner.rawBytes(limits.MaxMessageBytes, "tensorflow MetaGraphDef.graph_def")
				if err != nil {
					return err
				}
				meta.graphData = raw
			case 5: // signature_def map entry
				if wire != pbWireBytes {
					return fmt.Errorf("%w: MetaGraphDef.signature_def must be a message", errs.ErrInvalidSerialization)
				}
				if err := inner.subMessage("tensorflow MetaGraphDef.signature_def entry", func(entry *pbReader) error {
					var key string
					var sig *TFSignatureInfo
					for entry.pos < len(entry.data) {
						ef, ew, err := entry.tag()
						if err != nil {
							return err
						}
						switch ef {
						case 1:
							key, err = readStringField(entry, ew, limits.MaxStringBytes, "signature key")
							if err != nil {
								return err
							}
						case 2:
							if ew != pbWireBytes {
								return fmt.Errorf("%w: signature value must be a message", errs.ErrInvalidSerialization)
							}
							sig, err = parseTFSignatureDef(entry, limits, key)
							if err != nil {
								return err
							}
						default:
							if err := entry.skip(ew); err != nil {
								return err
							}
						}
					}
					if err := entry.done(); err != nil {
						return err
					}
					if key == "" || sig == nil {
						return fmt.Errorf("%w: MetaGraphDef signature_def entry requires key and value", errs.ErrInvalidSerialization)
					}
					sig.Name = key
					if _, dup := meta.signatures[key]; dup {
						return fmt.Errorf("%w: duplicate SavedModel signature %q", errs.ErrInvalidSerialization, key)
					}
					meta.signatures[key] = sig
					return nil
				}); err != nil {
					return err
				}
				if len(meta.signatures) > limits.MaxAttributes {
					return resourceCountLimit("tensorflow_signatures", len(meta.signatures), limits.MaxAttributes)
				}
			default:
				if err := inner.skip(wire); err != nil {
					return err
				}
			}
		}
		return inner.done()
	})
	if err != nil {
		return tfMetaGraphRaw{}, err
	}
	return meta, nil
}

func parseTFSignatureDef(r *pbReader, limits ONNXLimits, name string) (*TFSignatureInfo, error) {
	sig := &TFSignatureInfo{
		Name:    name,
		Inputs:  make(map[string]TFTensorInfo),
		Outputs: make(map[string]TFTensorInfo),
	}
	err := r.subMessage("tensorflow SignatureDef", func(inner *pbReader) error {
		for inner.pos < len(inner.data) {
			field, wire, err := inner.tag()
			if err != nil {
				return err
			}
			switch field {
			case 1, 2: // inputs / outputs map entries — parse identik
				if wire != pbWireBytes {
					return fmt.Errorf("%w: SignatureDef entry must be a message", errs.ErrInvalidSerialization)
				}
				target := sig.Inputs
				label := "inputs"
				if field == 2 {
					target = sig.Outputs
					label = "outputs"
				}
				if err := inner.subMessage("tensorflow SignatureDef."+label+" entry", func(entry *pbReader) error {
					var key string
					var info *TFTensorInfo
					for entry.pos < len(entry.data) {
						ef, ew, err := entry.tag()
						if err != nil {
							return err
						}
						switch ef {
						case 1:
							key, err = readStringField(entry, ew, limits.MaxStringBytes, "signature tensor key")
							if err != nil {
								return err
							}
						case 2:
							if ew != pbWireBytes {
								return fmt.Errorf("%w: signature tensor value must be a message", errs.ErrInvalidSerialization)
							}
							parsed, err := parseTFTensorInfo(entry, limits)
							if err != nil {
								return err
							}
							info = parsed
						default:
							if err := entry.skip(ew); err != nil {
								return err
							}
						}
					}
					if err := entry.done(); err != nil {
						return err
					}
					if key == "" || info == nil {
						return fmt.Errorf("%w: SignatureDef %s entry requires key and value", errs.ErrInvalidSerialization, label)
					}
					if _, dup := target[key]; dup {
						return fmt.Errorf("%w: duplicate SignatureDef %s key %q", errs.ErrInvalidSerialization, label, key)
					}
					target[key] = *info
					return nil
				}); err != nil {
					return err
				}
				limit := limits.MaxInputs
				if field == 2 {
					limit = limits.MaxOutputs
				}
				if len(target) > limit {
					return resourceCountLimit("tensorflow_signature_"+label, len(target), limit)
				}
			case 3: // method_name: dibaca terbatas, tidak dipakai subset
				if _, err := readStringField(inner, wire, limits.MaxStringBytes, "signature method_name"); err != nil {
					return err
				}
			default:
				if err := inner.skip(wire); err != nil {
					return err
				}
			}
		}
		return inner.done()
	})
	if err != nil {
		return nil, err
	}
	return sig, nil
}

func parseTFTensorInfo(r *pbReader, limits ONNXLimits) (*TFTensorInfo, error) {
	info := &TFTensorInfo{}
	err := r.subMessage("tensorflow TensorInfo", func(inner *pbReader) error {
		for inner.pos < len(inner.data) {
			field, wire, err := inner.tag()
			if err != nil {
				return err
			}
			switch field {
			case 1: // name
				name, err := readStringField(inner, wire, limits.MaxStringBytes, "TensorInfo name")
				if err != nil {
					return err
				}
				info.Name = name
			case 2: // dtype enum
				if wire != pbWireVarint {
					return fmt.Errorf("%w: TensorInfo.dtype must be varint", errs.ErrInvalidSerialization)
				}
				v, err := inner.varint()
				if err != nil {
					return err
				}
				// Dtype di luar subset (mis. string pada signature init
				// TF) tidak menggagalkan parse: signature tak terpilih
				// boleh membawa dtype Invalid; penolakan operatornya
				// terjadi di prescan konversi graf.
				dt, derr := tfDataType(int64(v))
				if derr == nil {
					info.DType = dt
				} else {
					info.DType = dtype.Invalid
				}
			case 3: // tensor_shape
				if wire != pbWireBytes {
					return fmt.Errorf("%w: TensorInfo.tensor_shape must be a message", errs.ErrInvalidSerialization)
				}
				shape, err := parseTFTensorShape(inner, limits)
				if err != nil {
					return err
				}
				info.Shape = append([]int64(nil), shape.Dims...)
				info.ShapeKnown = !shape.UnknownRank && tfDimsAllKnown(shape.Dims)
			case 4, 5: // coo_sparse / composite_tensor: di luar subset tensor padat
				return fmt.Errorf("%w: TensorInfo uses sparse/composite tensor representation", errs.ErrUnsupportedOperation)
			default:
				if err := inner.skip(wire); err != nil {
					return err
				}
			}
		}
		return inner.done()
	})
	if err != nil {
		return nil, err
	}
	// Name/dtype boleh kosong pada signature yang tidak terpilih (mis.
	// __saved_model_init_op TF menulis TensorInfo tanpa dtype); validasi
	// nama wajib terjadi di jalur konversi signature terpilih saja.
	if _, _, hasPort := strings.Cut(info.Name, ":"); hasPort {
		// Nama tensor TF boleh "name:0"; dipertahankan apa adanya di
		// signature publik. Konverter memakai base name untuk rename.
	}
	return info, nil
}

func tfDimsAllKnown(dims []int64) bool {
	for _, d := range dims {
		if d < 0 {
			return false
		}
	}
	return true
}

func readTFBoundedFile(path string, limits ONNXLimits) ([]byte, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil {
		return nil, err
	}
	if info.Size() > limits.MaxFileBytes {
		return nil, &ResourceLimitError{Limit: "tensorflow_file_bytes", Actual: info.Size(), Allowed: limits.MaxFileBytes}
	}
	data, err := io.ReadAll(io.LimitReader(file, int64(limits.MaxFileBytes)+1))
	if err != nil {
		return nil, err
	}
	if int64(len(data)) > limits.MaxFileBytes {
		return nil, &ResourceLimitError{Limit: "tensorflow_file_bytes", Actual: int64(len(data)), Allowed: limits.MaxFileBytes}
	}
	return data, nil
}
