package registry

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"sort"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// ResolutionStatus adalah hasil resolusi kapabilitas.
type ResolutionStatus string

const (
	ResolutionCompatible     ResolutionStatus = "compatible"
	ResolutionUnsupported    ResolutionStatus = "unsupported"
	ResolutionPolicyRejected ResolutionStatus = "policy_rejected"
)

// RuntimeCapabilities adalah snapshot kapabilitas runtime/worker yang diketahui.
type RuntimeCapabilities struct {
	RuntimeVersion      string
	Architectures       []string
	TokenizerTypes      []string
	DTypes              []string
	QuantizationMethods []string
	Operators           []string
	Features            []string
	MaxContextTokens    int
	// MaxOperatorOpset adalah opset maksimum domain default yang
	// didukung runtime. Nol berarti tidak ada opset yang dinyatakan:
	// kebutuhan operator beropset (skema v2) kemudian tidak kompatibel,
	// karena opset yang tidak diketahui pemanggil tidak boleh dianggap
	// didukung. Pemanggil tanpa kebutuhan beropset tidak terpengaruh.
	MaxOperatorOpset int
}

// ResolutionResult menjelaskan keputusan resolusi model.
type ResolutionResult struct {
	Status     ResolutionStatus `json:"status"`
	Reasons    []string         `json:"reasons,omitempty"`
	Model      string           `json:"model"`
	Revision   string           `json:"revision"`
	ManifestOK bool             `json:"manifest_ok"`
}

// ResolveManifest memeriksa manifest terhadap kapabilitas runtime.
// Hasilnya eksplisit: compatible, unsupported, atau policy_rejected.
func ResolveManifest(m *ModelManifest, caps RuntimeCapabilities) (ResolutionResult, error) {
	if m == nil {
		return ResolutionResult{}, fmt.Errorf("%w: nil model manifest", errs.ErrInvalidArgument)
	}
	if strings.TrimSpace(m.Revision) == "" {
		return ResolutionResult{Status: ResolutionPolicyRejected, Model: m.Model.Name, Revision: m.Revision, Reasons: []string{"immutable revision is required"}}, nil
	}
	if err := m.Validate(); err != nil {
		return ResolutionResult{Status: ResolutionUnsupported, Model: m.Model.Name, Revision: m.Revision, Reasons: []string{err.Error()}}, nil
	}
	res := ResolutionResult{Status: ResolutionCompatible, Model: m.Model.Name, Revision: m.Revision, ManifestOK: true}
	reasons := []string{}
	add := func(reason string) { reasons = append(reasons, reason) }

	if m.Status == ManifestStatusUnsupported {
		res.Status = ResolutionUnsupported
		add("manifest status is unsupported")
	}
	if m.Status == ManifestStatusDeprecated {
		// deprecated is not executable-by-default unless caller accepts; mark unsupported for resolver safety
		res.Status = ResolutionUnsupported
		add("manifest status is deprecated")
	}
	if !containsString(caps.Architectures, m.Architecture.Name) && len(caps.Architectures) > 0 {
		res.Status = ResolutionUnsupported
		add("architecture not supported: " + m.Architecture.Name)
	}
	if m.Tokenizer.Required && m.Tokenizer.Type != "" && len(caps.TokenizerTypes) > 0 && !containsString(caps.TokenizerTypes, m.Tokenizer.Type) {
		res.Status = ResolutionUnsupported
		add("tokenizer not supported: " + m.Tokenizer.Type)
	}
	for _, dt := range m.DTypes {
		if len(caps.DTypes) > 0 && !containsString(caps.DTypes, dt) {
			res.Status = ResolutionUnsupported
			add("dtype not supported: " + dt)
		}
	}
	for _, q := range m.Quantization {
		if len(caps.QuantizationMethods) > 0 && !containsString(caps.QuantizationMethods, q.Method) {
			res.Status = ResolutionUnsupported
			add("quantization not supported: " + q.Method)
		}
	}
	for _, op := range m.Runtime.RequiredOps {
		if len(caps.Operators) > 0 && !containsString(caps.Operators, op) {
			res.Status = ResolutionUnsupported
			add("required op not supported: " + op)
		}
	}
	for _, requirement := range m.OperatorRequirements {
		if len(caps.Operators) > 0 && !containsString(caps.Operators, requirement.Name) {
			res.Status = ResolutionUnsupported
			add("required operator not supported: " + requirement.Name)
		}
		// MaxOperatorOpset hanya berlaku untuk domain default (kosong);
		// domain kustom dinilai dari kehadiran namanya saja karena
		// snapshot kapabilitas tidak membawa batas opset per-domain.
		if requirement.Domain == "" && requirement.Opset > caps.MaxOperatorOpset {
			res.Status = ResolutionUnsupported
			add(fmt.Sprintf("operator opset not supported: %s needs opset >= %d, runtime supports %d", requirement.Name, requirement.Opset, caps.MaxOperatorOpset))
		}
	}
	for _, f := range m.Runtime.RequiredFeatures {
		if len(caps.Features) > 0 && !containsString(caps.Features, f) {
			res.Status = ResolutionUnsupported
			add("required feature not supported: " + f)
		}
	}
	if m.Context.MaxContextTokens > 0 && caps.MaxContextTokens > 0 && m.Context.MaxContextTokens > caps.MaxContextTokens {
		res.Status = ResolutionUnsupported
		add(fmt.Sprintf("context tokens exceed runtime limit: need %d have %d", m.Context.MaxContextTokens, caps.MaxContextTokens))
	}
	if m.Runtime.MinRuntimeVersion != "" && caps.RuntimeVersion != "" && compareSemver(caps.RuntimeVersion, m.Runtime.MinRuntimeVersion) < 0 {
		res.Status = ResolutionUnsupported
		add("runtime version too old: need >= " + m.Runtime.MinRuntimeVersion)
	}

	sort.Strings(reasons)
	res.Reasons = reasons
	return res, nil
}

func containsString(list []string, v string) bool {
	for _, x := range list {
		if x == v {
			return true
		}
	}
	return false
}

func compareSemver(a, b string) int {
	pa := strings.SplitN(a, ".", 3)
	pb := strings.SplitN(b, ".", 3)
	for i := 0; i < 3; i++ {
		ai, bi := 0, 0
		if i < len(pa) {
			_, _ = fmt.Sscanf(pa[i], "%d", &ai)
		}
		if i < len(pb) {
			_, _ = fmt.Sscanf(pb[i], "%d", &bi)
		}
		if ai < bi {
			return -1
		}
		if ai > bi {
			return 1
		}
	}
	return 0
}

// ResolvedModel adalah binding immutable hasil resolusi.
// Session/runtime harus menyimpan objek ini, bukan alias mutable.
type ResolvedModel struct {
	Model        string           `json:"model"`
	Revision     string           `json:"revision"`
	Manifest     ModelManifest    `json:"manifest"`
	Resolution   ResolutionResult `json:"resolution"`
	ManifestHash string           `json:"manifest_hash,omitempty"`
}

// BindResolvedManifest membuat binding immutable untuk sesi runtime.
func BindResolvedManifest(m *ModelManifest, caps RuntimeCapabilities) (ResolvedModel, error) {
	res, err := ResolveManifest(m, caps)
	if err != nil {
		return ResolvedModel{}, err
	}
	if res.Status != ResolutionCompatible {
		return ResolvedModel{}, fmt.Errorf("%w: model %q revision %q is %s: %s", errs.ErrInvalidArgument, res.Model, res.Revision, res.Status, strings.Join(res.Reasons, "; "))
	}
	clone := m.Clone()
	b, err := MarshalModelManifest(&clone)
	if err != nil {
		return ResolvedModel{}, err
	}
	h := sha256HexBytes(b)
	return ResolvedModel{Model: clone.Model.Name, Revision: clone.Revision, Manifest: clone, Resolution: res, ManifestHash: h}, nil
}

func sha256HexBytes(b []byte) string {
	sum := sha256.Sum256(b)
	return "sha256:" + hex.EncodeToString(sum[:])
}
