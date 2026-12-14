// Package main — runtime_source.go menyediakan sumber data read-only untuk
// alat inspeksi runtime MCP (TASK_46 T46.2). Metadata model diselesaikan dari
// registry model yang sudah ada (src/registry) melalui allowlist alias
// operator (runtime_policy.go); status backend berasal dari status adapter
// artefak (src/interop, TASK_38). Registrasi adapter atau entri registry tidak
// pernah diperlakukan sebagai bukti bahwa model dapat dieksekusi: dukungan
// eksekusi hanya dilaporkan bila runtime yang dimuat terikat pada alias
// (ReadyFn), yang pada tranche ini tidak di-wire sehingga hasilnya jujur
// degraded/unavailable. Pemuatan berkas konfigurasi ada di
// runtime_source_load.go.
package main

import (
	"sort"

	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/registry"
)

// Batas output alat runtime. Inventaris dibatasi jumlah dan ukuran; field
// individual dipotong agar satu entri registry yang bermusuhan tidak dapat
// menghasilkan respons tanpa batas.
const (
	maxRuntimeOutputBytes  = 64 << 10
	maxListedModels        = 256
	maxListedBackends      = 64
	maxRuntimeFieldBytes   = 256
	maxRuntimeNameBytes    = 64
	maxRuntimeReasonBytes  = 256
	maxRuntimeEvidenceItem = 4
	maxRuntimeConfigBytes  = 1 << 20

	evidenceMetadataOnly  = "metadata_only"
	evidenceAdapterStatus = "adapter_status"

	runtimeStateDisabled    = "disabled"
	runtimeStateUnavailable = "unavailable"
	runtimeStateDegraded    = "degraded"
	runtimeStateReady       = "ready"
)

// ApprovedModelInfo adalah proyeksi aman satu alias allowlist beserta metadata
// registry-nya. Tidak ada jalur berkas atau URL yang pernah disertakan.
type ApprovedModelInfo struct {
	Alias              string `json:"alias"`
	ModelName          string `json:"model_name"`
	Revision           string `json:"revision"`
	Available          bool   `json:"available"`
	RuntimeReady       bool   `json:"runtime_ready"`
	ExecutionSupported bool   `json:"execution_supported"`
	EvidenceLevel      string `json:"evidence_level"`
	FallbackReason     string `json:"fallback_reason,omitempty"`
	Architecture       string `json:"architecture,omitempty"`
	Tokenizer          string `json:"tokenizer,omitempty"`
	DType              string `json:"dtype,omitempty"`
	ArtifactFormat     string `json:"artifact_format,omitempty"`
	Quantization       string `json:"quantization,omitempty"`
	Description        string `json:"description,omitempty"`
}

// BackendInfo adalah proyeksi aman satu backend/adapter. Registered=true
// hanya berarti adapter terdaftar; ExecutionSupported tetap false kecuali
// sumber secara eksplisit menegosiasikan kemampuan eksekusi.
type BackendInfo struct {
	Name               string   `json:"name"`
	Kind               string   `json:"kind,omitempty"`
	Registered         bool     `json:"registered"`
	ExecutionSupported bool     `json:"execution_supported"`
	EvidenceLevel      string   `json:"evidence_level"`
	AdapterStatus      string   `json:"adapter_status,omitempty"`
	Evidence           []string `json:"evidence,omitempty"`
	FallbackReason     string   `json:"fallback_reason,omitempty"`
}

// RuntimeStatusInfo adalah ringkasan terbatasi kesehatan permukaan inspeksi.
// InferenceAvailable selalu false pada T46.2: alat ini hanya inspeksi.
type RuntimeStatusInfo struct {
	State             string `json:"state"`
	PolicyEnabled     bool   `json:"policy_enabled"`
	DefaultDeny       bool   `json:"default_deny"`
	ApprovedModels    int    `json:"approved_models"`
	AvailableModels   int    `json:"available_models"`
	ReadyModels       int    `json:"ready_models"`
	Backends          int    `json:"backends"`
	SupportedBackends int    `json:"supported_backends"`
	// InferenceAvailable adalah gerbang T46.3; tidak pernah true dari
	// permukaan inspeksi ini.
	InferenceAvailable bool   `json:"inference_available"`
	FallbackReason     string `json:"fallback_reason,omitempty"`
}

// RuntimeInspectionSource adalah kontrak sumber data alat inspeksi.
// Implementasi harus deterministik dan mengembalikan urutan stabil.
type RuntimeInspectionSource interface {
	ApprovedModels() []ApprovedModelInfo
	ApprovedModel(alias string) (ApprovedModelInfo, bool)
	Backends() []BackendInfo
	Status() RuntimeStatusInfo
}

// RegistryRuntimeSource menyelesaikan metadata dari allowlist operator dan
// registry model, serta status adapter dari registry artefak bawaan.
type RegistryRuntimeSource struct {
	Policy     *RuntimePolicy
	Registry   *registry.Registry
	BackendsFn func() []BackendInfo
	// ReadyFn melaporkan apakah runtime yang dimuat terikat pada alias.
	// Nil berarti tidak ada runtime yang terikat pada tranche ini.
	ReadyFn func(alias string) bool
}

// ApprovedModels mengembalikan satu entri per alias allowlist, terurut alias.
func (s *RegistryRuntimeSource) ApprovedModels() []ApprovedModelInfo {
	if s == nil || s.Policy == nil || !s.Policy.Enabled() {
		return nil
	}
	aliases := s.Policy.Aliases()
	models := make([]ApprovedModelInfo, 0, len(aliases))
	for _, alias := range aliases {
		entry, ok := s.Policy.ModelAliasFor(alias)
		if !ok {
			continue
		}
		models = append(models, s.modelInfo(entry))
		if len(models) >= maxListedModels {
			break
		}
	}
	sort.Slice(models, func(i, j int) bool { return models[i].Alias < models[j].Alias })
	return models
}

// ApprovedModel mengembalikan info satu alias allowlist.
func (s *RegistryRuntimeSource) ApprovedModel(alias string) (ApprovedModelInfo, bool) {
	if s == nil || s.Policy == nil {
		return ApprovedModelInfo{}, false
	}
	entry, ok := s.Policy.ModelAliasFor(alias)
	if !ok {
		return ApprovedModelInfo{}, false
	}
	return s.modelInfo(entry), true
}

func (s *RegistryRuntimeSource) modelInfo(entry ModelAlias) ApprovedModelInfo {
	info := ApprovedModelInfo{
		Alias:          boundRuntimeString(entry.Alias, maxRuntimeNameBytes),
		ModelName:      boundRuntimeString(entry.ModelName, maxRuntimeNameBytes),
		Revision:       boundRuntimeString(entry.Revision, MaxRevisionBytes),
		EvidenceLevel:  evidenceMetadataOnly,
		FallbackReason: "model metadata only; no loaded runtime is bound to this alias in this process",
	}
	if s.Registry != nil {
		if resolved, ok := s.Registry.Resolve(entry.ModelName + "@" + entry.Revision); ok &&
			resolved.Name == entry.ModelName && resolved.Revision == entry.Revision {
			info.Available = true
			info.Architecture = boundRuntimeString(resolved.Architecture, maxRuntimeNameBytes)
			info.Tokenizer = boundRuntimeString(resolved.Tokenizer, maxRuntimeNameBytes)
			info.DType = boundRuntimeString(resolved.DType, maxRuntimeNameBytes)
			info.ArtifactFormat = boundRuntimeString(resolved.ArtifactFormat, maxRuntimeNameBytes)
			info.Description = boundRuntimeString(resolved.Description, maxRuntimeFieldBytes)
			info.Quantization = boundRuntimeString(firstMetadata(resolved.Metadata, "quantization", "quant_type"), maxRuntimeNameBytes)
		}
	}
	if info.Available && s.ReadyFn != nil && s.ReadyFn(entry.Alias) {
		info.RuntimeReady = true
		info.ExecutionSupported = true
		info.FallbackReason = ""
	}
	if !info.Available {
		info.FallbackReason = "alias configured by operator; no matching provisioned registry entry"
	}
	return info
}

// Backends mengembalikan status adapter dari BackendsFn (default:
// defaultAdapterBackends). Urutan stabil menurut nama.
func (s *RegistryRuntimeSource) Backends() []BackendInfo {
	if s == nil || s.BackendsFn == nil {
		return nil
	}
	backends := s.BackendsFn()
	sort.Slice(backends, func(i, j int) bool { return backends[i].Name < backends[j].Name })
	if len(backends) > maxListedBackends {
		backends = backends[:maxListedBackends]
	}
	return backends
}

// Status meringkas permukaan inspeksi tanpa mengklaim inferensi tersedia.
func (s *RegistryRuntimeSource) Status() RuntimeStatusInfo {
	status := RuntimeStatusInfo{DefaultDeny: true}
	if s == nil || s.Policy == nil || !s.Policy.Enabled() {
		status.State = runtimeStateDisabled
		status.FallbackReason = "runtime tools disabled by policy"
		return status
	}
	status.PolicyEnabled = true
	models := s.ApprovedModels()
	backends := s.Backends()
	status.ApprovedModels = len(models)
	status.Backends = len(backends)
	for _, m := range models {
		if m.Available {
			status.AvailableModels++
		}
		if m.RuntimeReady {
			status.ReadyModels++
		}
	}
	for _, b := range backends {
		if b.ExecutionSupported {
			status.SupportedBackends++
		}
	}
	switch {
	case len(models) == 0:
		status.State = runtimeStateUnavailable
		status.FallbackReason = "no approved model aliases configured"
	case status.ReadyModels > 0:
		status.State = runtimeStateReady
	case status.AvailableModels == 0:
		status.State = runtimeStateUnavailable
		status.FallbackReason = "no approved model has a provisioned registry entry"
	default:
		status.State = runtimeStateDegraded
		status.FallbackReason = "approved model metadata available; no loaded runtime bound, execution not claimed"
	}
	return status
}

// defaultAdapterBackends memproyeksikan status adapter artefak TASK_38.
// Status adapter menggambarkan kontrak adapter, bukan eksekusi model, jadi
// ExecutionSupported selalu false di sini.
func defaultAdapterBackends() []BackendInfo {
	adapterRegistry, err := interop.NewDefaultArtifactAdapterRegistry()
	if err != nil {
		return nil
	}
	statuses := adapterRegistry.Statuses()
	backends := make([]BackendInfo, 0, len(statuses))
	for _, st := range statuses {
		name := boundRuntimeString(string(st.Format), maxRuntimeNameBytes)
		if name == "" {
			continue
		}
		info := BackendInfo{
			Name:               name,
			Kind:               boundRuntimeString(string(st.Kind), maxRuntimeNameBytes),
			Registered:         true,
			ExecutionSupported: false,
			EvidenceLevel:      evidenceAdapterStatus,
			AdapterStatus:      boundRuntimeString(st.Status.String(), maxRuntimeNameBytes),
			FallbackReason:     "adapter contract status only; not evidence that a model can execute in this process",
		}
		for _, evidence := range st.Evidence {
			if len(info.Evidence) >= maxRuntimeEvidenceItem {
				break
			}
			info.Evidence = append(info.Evidence, boundRuntimeString(evidence, 128))
		}
		backends = append(backends, info)
	}
	return backends
}

func firstMetadata(metadata map[string]string, keys ...string) string {
	for _, key := range keys {
		if value, ok := metadata[key]; ok {
			return value
		}
	}
	return ""
}

// boundRuntimeString memotong string hingga maks byte tanpa memotong rune.
func boundRuntimeString(value string, maxBytes int) string {
	if maxBytes <= 0 || len(value) <= maxBytes {
		return value
	}
	cut := 0
	for i, r := range value {
		size := len(string(r))
		if i+size > maxBytes {
			break
		}
		cut = i + size
	}
	return value[:cut]
}
