package transformer

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/adhitiad/gotorch/src/nn"
)

// parseLayerIndex mengekstrak indeks dari segmen nama "layer<N>".
func parseLayerIndex(segment string) (int64, bool) {
	if !strings.HasPrefix(segment, "layer") {
		return 0, false
	}
	n, err := strconv.ParseInt(segment[len("layer"):], 10, 64)
	if err != nil {
		return 0, false
	}
	return n, true
}

// normalizeNormParamName menormalkan nama parameter pada nama logis:
// "gamma" (skala RMSNorm) dan "weight_codes" (kode QuantizedLinear)
// dipetakan menjadi "weight", sehingga pemetaan logis tidak bergantung
// pada konvensi nama internal modul.
func normalizeNormParamName(s string) string {
	if strings.HasSuffix(s, ".gamma") {
		return strings.TrimSuffix(s, ".gamma") + ".weight"
	}
	if strings.HasSuffix(s, ".weight_codes") {
		return strings.TrimSuffix(s, ".weight_codes") + ".weight"
	}
	return s
}

// logicalParameterName memetakan nama parameter aktual (dari pohon modul)
// ke nama logis kanonik model. Parameter yang tidak dikenali dipetakan ke
// nama aktualnya apa adanya dengan prefix logis yang sama.
func logicalParameterName(actual string, kind string) string {
	segs := strings.Split(actual, ".")
	if len(segs) == 0 {
		return actual
	}
	rest := segs[1:] // buang nama modul root
	if len(rest) == 0 {
		return actual
	}
	switch rest[0] {
	case "embedding":
		return "embedding.weight"
	case "position":
		return "position.weight"
	case "src_embedding":
		return "src_embedding.weight"
	case "tgt_embedding":
		return "tgt_embedding.weight"
	case "src_position":
		return "src_position.weight"
	case "tgt_position":
		return "tgt_position.weight"
	case "final_norm":
		return normalizeNormParamName("final_norm." + strings.Join(rest[1:], "."))
	case "lm_head":
		if len(rest) == 3 && rest[1] == "linear" {
			return "lm_head.weight"
		}
		return "lm_head." + strings.Join(rest[1:], ".")
	case "encoder":
		if len(rest) >= 2 {
			if idx, ok := parseLayerIndex(rest[1]); ok {
				return normalizeNormParamName(fmt.Sprintf("encoder.layers.%d.%s", idx, strings.Join(rest[2:], ".")))
			}
		}
		return strings.Join(rest, ".")
	default:
		if idx, ok := parseLayerIndex(rest[0]); ok {
			prefix := "layers"
			if kind == ArchitectureKindEncoderDecoder {
				prefix = "decoder.layers"
			}
			return normalizeNormParamName(fmt.Sprintf("%s.%d.%s", prefix, idx, strings.Join(rest[1:], ".")))
		}
		return strings.Join(rest, ".")
	}
}

// logicalParameterNames membangun peta nama logis -> nama aktual untuk
// seluruh parameter model, termasuk entri lm_head.weight tied yang
// menunjuk nama aktual embedding.
func logicalParameterNames(m nn.Module, kind string, tiedHead bool) map[string]string {
	out := make(map[string]string)
	for _, named := range m.Parameters() {
		out[logicalParameterName(named.Name, kind)] = named.Name
	}
	if tiedHead {
		if actual, ok := out["embedding.weight"]; ok {
			out["lm_head.weight"] = actual
		} else if actual, ok := out["tgt_embedding.weight"]; ok {
			out["lm_head.weight"] = actual
		}
	}
	return out
}

// ParameterNameMap mengembalikan peta nama parameter logis kanonik ke
// nama aktual pada pohon modul (yang dipakai StateDict). Peta ini adalah
// dasar parameter-name mapping untuk pemuatan bobot: kunci logis stabil
// antarkonstruksi dengan nama modul berbeda.
func (m *DecoderOnlyModel) ParameterNameMap() map[string]string {
	if m == nil {
		return nil
	}
	return logicalParameterNames(m, ArchitectureKindDecoderOnly, m.Head != nil && m.Head.Tied())
}

// ParameterNameMap mengembalikan peta nama logis untuk model encoder.
func (m *EncoderModel) ParameterNameMap() map[string]string {
	if m == nil {
		return nil
	}
	return logicalParameterNames(m, ArchitectureKindEncoder, false)
}
