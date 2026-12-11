package interop

import (
	"fmt"
	"sort"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/errs"
)

// NegotiateONNXCapabilities menegosiasikan setiap operator graf terhadap
// backend kandidat yang diberikan (dalam urutan input). Backend hanya
// dinyatakan mampu untuk operator berkernel compute bila Supports-nya
// menerima invokasi representatif graf; kernel QDQ/QOperator executor
// dinyatakan dapat dieksekusi pada setiap backend karena berjalan di
// dalam executor, bukan di backend.
func NegotiateONNXCapabilities(model *ONNXModel, backends []compute.Backend) (ONNXCapabilityNegotiation, error) {
	if len(backends) == 0 {
		return ONNXCapabilityNegotiation{}, fmt.Errorf("%w: at least one backend is required", errs.ErrInvalidArgument)
	}
	domain, opset, ops, err := negotiationBase(model)
	if err != nil {
		return ONNXCapabilityNegotiation{}, err
	}
	result := ONNXCapabilityNegotiation{Domain: domain, Opset: opset, Operators: opNames(ops)}

	// Precompute invokasi sintetis per operator unik (domain, op).
	type opPlan struct {
		entry ONNXExecutableOp
		found bool
		spec  compute.KernelSpec
		inv   compute.Invocation
		miss  string
	}
	plans := make(map[string]opPlan, len(ops))
	var cleanups []func()
	defer func() {
		for _, cleanup := range cleanups {
			cleanup()
		}
	}()
	for _, op := range ops {
		key := op.Domain + "\x00" + op.Op
		entry, found := LookupExecutableOperator(op.Domain, op.Op, opset)
		plan := opPlan{entry: entry, found: found}
		if !found {
			if op.Domain != onnxDefaultDomain {
				plan.miss = fmt.Sprintf("domain %q is not executable (closed registry is default-domain only)", op.Domain)
			} else {
				plan.miss = "operator is not in the closed executable registry"
			}
		} else if entry.KernelKind == ONNXKernelCompute {
			node := findNodeByOp(model, op.Domain, op.Op)
			spec, inv, reason := syntheticComputeInvocation(model, node, entry, opset)
			if reason == "" {
				materialized, cleanup, matReason := materializeSyntheticInvocation(inv)
				if matReason != "" {
					reason = matReason
				} else {
					inv = materialized
					cleanups = append(cleanups, cleanup)
				}
			}
			plan.spec = spec
			plan.inv = inv
			plan.miss = reason
		}
		plans[key] = plan
	}

	for _, backend := range backends {
		if backend == nil {
			return ONNXCapabilityNegotiation{}, fmt.Errorf("%w: nil backend in negotiation", errs.ErrInvalidArgument)
		}
		capability := ONNXBackendCapability{
			BackendName:    backend.Name(),
			BackendKind:    backendKindName(backend.Kind()),
			MissingReasons: make(map[string]string),
		}
		for _, op := range ops {
			plan := plans[op.Domain+"\x00"+op.Op]
			switch {
			case !plan.found:
				capability.MissingOps = append(capability.MissingOps, op.Op)
				capability.MissingReasons[op.Op] = plan.miss
			case plan.entry.KernelKind != ONNXKernelCompute:
				capability.ExecutableOps = append(capability.ExecutableOps, op.Op)
			case plan.miss != "":
				capability.MissingOps = append(capability.MissingOps, op.Op)
				capability.MissingReasons[op.Op] = plan.miss
			default:
				if supported, reason := backendSupports(backend, plan.spec, plan.inv); supported {
					capability.ExecutableOps = append(capability.ExecutableOps, op.Op)
				} else {
					capability.MissingOps = append(capability.MissingOps, op.Op)
					capability.MissingReasons[op.Op] = reason
				}
			}
		}
		capability.FullyCapable = len(capability.MissingOps) == 0
		if capability.FullyCapable && result.Recommended == "" {
			result.Recommended = capability.BackendName
		}
		result.Backends = append(result.Backends, capability)
	}
	return result, nil
}

// findNodeByOp mengembalikan node pertama dengan domain/op yang cocok.
func findNodeByOp(model *ONNXModel, domain, op string) *ONNXNode {
	for i := range model.Nodes {
		if model.Nodes[i].Domain == domain && model.Nodes[i].OpType == op {
			return &model.Nodes[i]
		}
	}
	return &ONNXNode{Domain: domain, OpType: op}
}

// NegotiateONNXCapabilitiesWithRegistry menegosiasikan graf terhadap semua
// backend dalam compute.Registry menggunakan Explain (tanpa eksekusi).
// Atribusi per backend berasal dari kandidat keputusan dispatch.
func NegotiateONNXCapabilitiesWithRegistry(registry *compute.Registry, model *ONNXModel) (ONNXCapabilityNegotiation, error) {
	if registry == nil {
		return ONNXCapabilityNegotiation{}, fmt.Errorf("%w: nil compute registry", errs.ErrInvalidArgument)
	}
	names := registry.Backends()
	if len(names) == 0 {
		return ONNXCapabilityNegotiation{}, fmt.Errorf("%w: compute registry has no backends (empty or closed)", errs.ErrInvalidState)
	}
	domain, opset, ops, err := negotiationBase(model)
	if err != nil {
		return ONNXCapabilityNegotiation{}, err
	}
	result := ONNXCapabilityNegotiation{Domain: domain, Opset: opset, Operators: opNames(ops)}
	indexByName := make(map[string]int, len(names))
	for _, name := range names {
		indexByName[name] = len(result.Backends)
		result.Backends = append(result.Backends, ONNXBackendCapability{
			BackendName:    name,
			MissingReasons: make(map[string]string),
		})
	}
	markMissing := func(opName, reason string) {
		for i := range result.Backends {
			result.Backends[i].MissingOps = appendUniqueString(result.Backends[i].MissingOps, opName)
			result.Backends[i].MissingReasons[opName] = reason
		}
	}
	for _, op := range ops {
		entry, found := LookupExecutableOperator(op.Domain, op.Op, opset)
		if !found {
			reason := "operator is not in the closed executable registry"
			if op.Domain != onnxDefaultDomain {
				reason = fmt.Sprintf("domain %q is not executable (closed registry is default-domain only)", op.Domain)
			}
			markMissing(op.Op, reason)
			continue
		}
		if entry.KernelKind != ONNXKernelCompute {
			for i := range result.Backends {
				result.Backends[i].ExecutableOps = appendUniqueString(result.Backends[i].ExecutableOps, op.Op)
			}
			continue
		}
		node := findNodeByOp(model, op.Domain, op.Op)
		spec, inv, miss := syntheticComputeInvocation(model, node, entry, opset)
		if miss != "" {
			markMissing(op.Op, miss)
			continue
		}
		materialized, cleanup, matReason := materializeSyntheticInvocation(inv)
		if matReason != "" {
			markMissing(op.Op, matReason)
			continue
		}
		decision, explainErr := registry.Explain(spec, materialized)
		cleanup()
		supported := make(map[string]struct{})
		for _, candidate := range decision.Candidates {
			if candidate.Supported {
				supported[candidate.Name] = struct{}{}
				if idx, ok := indexByName[candidate.Name]; ok {
					result.Backends[idx].BackendKind = backendKindName(candidate.Kind)
				}
			}
		}
		for i := range result.Backends {
			name := result.Backends[i].BackendName
			if _, ok := supported[name]; ok {
				result.Backends[i].ExecutableOps = appendUniqueString(result.Backends[i].ExecutableOps, op.Op)
			} else {
				reason := "no registry backend supports the requested kernel spec"
				if explainErr != nil {
					reason = explainErr.Error()
				}
				result.Backends[i].MissingOps = appendUniqueString(result.Backends[i].MissingOps, op.Op)
				result.Backends[i].MissingReasons[op.Op] = reason
			}
		}
	}
	for i := range result.Backends {
		sort.Strings(result.Backends[i].ExecutableOps)
		sort.Strings(result.Backends[i].MissingOps)
		result.Backends[i].FullyCapable = len(result.Backends[i].MissingOps) == 0
		if result.Backends[i].FullyCapable && result.Recommended == "" {
			result.Recommended = result.Backends[i].BackendName
		}
	}
	return result, nil
}

func appendUniqueString(values []string, value string) []string {
	for _, existing := range values {
		if existing == value {
			return values
		}
	}
	return append(values, value)
}

// NegotiateCapabilities menegosiasikan model executor ini terhadap backend
// executor itu sendiri.
func (e *ONNXExecutor) NegotiateCapabilities() (ONNXCapabilityNegotiation, error) {
	if e == nil {
		return ONNXCapabilityNegotiation{}, fmt.Errorf("%w: nil ONNX executor", errs.ErrInvalidArgument)
	}
	return NegotiateONNXCapabilities(e.model, []compute.Backend{e.backend})
}

// ValidateExecutableGraph memeriksa bahwa setiap operator graf berada di
// registry tertutup untuk opset graf (negosiasi tingkat graf tanpa backend).
func ValidateExecutableGraph(model *ONNXModel) error {
	if model == nil {
		return fmt.Errorf("%w: nil ONNX model", errs.ErrInvalidArgument)
	}
	opset, ok := model.Opset(onnxDefaultDomain)
	if !ok {
		return fmt.Errorf("%w: ONNX graph has no default-domain opset import", errs.ErrInvalidSerialization)
	}
	for _, node := range model.Nodes {
		if _, found := LookupExecutableOperator(node.Domain, node.OpType, opset); !found {
			if node.Domain != onnxDefaultDomain {
				return fmt.Errorf("%w: ONNX domain %q for operator %q", errs.ErrUnsupportedOperation, node.Domain, node.OpType)
			}
			return fmt.Errorf("%w: ONNX operator %q at opset %d is not in the closed executable registry", errs.ErrUnsupportedOperation, node.OpType, opset)
		}
	}
	return nil
}
