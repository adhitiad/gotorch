package cabi

import (
	"sync"
	"sync/atomic"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/compute"
)

const (
	// MaxGraphNodes dan MaxGraphValues membatasi graph konstruksi C (input
	// tidak tepercaya): kedua hitungan ditegakkan sebelum node/value baru
	// dibuat.
	MaxGraphNodes  = 100000
	MaxGraphValues = 200000
	// MaxGraphNameBytes mencerminkan batas nama graph serialisasi IR compiler.
	MaxGraphNameBytes = 1024
)

// Kode op graph sisi C (enum GT_OP_* di gotorch.h) — himpunan tertutup yang
// dapat diaudit (ADR-0025 keputusan 4). Menambah op = menambah kode baru
// (aditif dalam major 2).
const (
	GraphOpAdd     int32 = 1
	GraphOpSub     int32 = 2
	GraphOpMul     int32 = 3
	GraphOpDiv     int32 = 4
	GraphOpMatMul  int32 = 5
	GraphOpRelu    int32 = 6
	GraphOpSigmoid int32 = 7
	GraphOpTanh    int32 = 8
	GraphOpExp     int32 = 9
	GraphOpLog     int32 = 10
	GraphOpSqrt    int32 = 11
	GraphOpSum     int32 = 12
	GraphOpMean    int32 = 13
	GraphOpOutput  int32 = 99
)

var graphOpCodes = map[int32]compiler.OpType{
	GraphOpAdd:     compiler.OpAdd,
	GraphOpSub:     compiler.OpSub,
	GraphOpMul:     compiler.OpMul,
	GraphOpDiv:     compiler.OpDiv,
	GraphOpMatMul:  compiler.OpMatMul,
	GraphOpRelu:    compiler.OpRelu,
	GraphOpSigmoid: compiler.OpSigmoid,
	GraphOpTanh:    compiler.OpTanh,
	GraphOpExp:     compiler.OpExp,
	GraphOpLog:     compiler.OpLog,
	GraphOpSqrt:    compiler.OpSqrt,
	GraphOpSum:     compiler.OpSum,
	GraphOpMean:    compiler.OpMean,
	GraphOpOutput:  compiler.OpOutput,
}

// graphState adalah state satu handle graph: graph IR, cache kompilasi
// (plan/registry/executor), dan flag umur. mu menyerialisasi mutasi dan
// eksekusi pada graph yang sama; graph berbeda independen (ADR-0025
// keputusan 5). freed atomik agar pembacaan handle value bebas race.
type graphState struct {
	mu       sync.Mutex
	freed    atomic.Bool
	name     string
	g        *compiler.Graph
	registry *compute.Registry
	exec     *compiler.CPUExecutor
	plan     *compiler.ExecutionPlan
	compiled bool
	nodes    int
	values   int
}

// graphValue menghubungkan handle value ke graph pemiliknya; value dibebaskan
// otomatis bersama graph-nya (GraphFree/TensorFree menolak handle value).
type graphValue struct {
	gs *graphState
	v  *compiler.Value
}

// getGraph me-resolve handle graph dan menolak handle yang bukan graph /
// sudah dibebaskan.
func getGraph(id uint64) (*graphState, int32) {
	if id == 0 {
		SetLastError("null graph handle")
		return nil, CodeInvalidHandle
	}
	obj, ok := handles.get(id)
	if !ok {
		SetLastError("unknown or freed graph handle %d", id)
		return nil, CodeInvalidHandle
	}
	gs, ok := obj.(*graphState)
	if !ok {
		SetLastError("handle %d is not a graph", id)
		return nil, CodeInvalidArg
	}
	if gs.freed.Load() {
		SetLastError("graph %d is freed", id)
		return nil, CodeInvalidHandle
	}
	return gs, CodeOK
}

// getGraphValue me-resolve handle value graph.
func getGraphValue(id uint64) (*graphValue, int32) {
	if id == 0 {
		SetLastError("null graph value handle")
		return nil, CodeInvalidHandle
	}
	obj, ok := handles.get(id)
	if !ok {
		SetLastError("unknown or freed handle %d", id)
		return nil, CodeInvalidHandle
	}
	gv, ok := obj.(*graphValue)
	if !ok {
		SetLastError("handle %d is not a graph value", id)
		return nil, CodeInvalidArg
	}
	if gv.gs.freed.Load() {
		SetLastError("graph value %d belongs to a freed graph", id)
		return nil, CodeInvalidHandle
	}
	return gv, CodeOK
}

// compileLocked membangun (atau membangun ulang) cache plan+registry+executor
// untuk graph. Dipanggil dengan gs.mu dipegang.
func (gs *graphState) compileLocked() int32 {
	closeExecLocked(gs)
	plan, err := compiler.LowerGraph(gs.g, compiler.NewKernelSelector(nil), 1)
	if err != nil {
		SetLastError("lower graph: %v", err)
		return CodeBackend
	}
	registry, err := compute.NewDefaultCPURegistry()
	if err != nil {
		SetLastError("new cpu registry: %v", err)
		return CodeInternal
	}
	exec, err := compiler.NewCPUExecutor(plan, registry)
	if err != nil {
		_ = registry.Close()
		SetLastError("new cpu executor: %v", err)
		return CodeInternal
	}
	if err := exec.LoadConstants(gs.g); err != nil {
		_ = exec.Close()
		_ = registry.Close()
		SetLastError("load constants: %v", err)
		return CodeInternal
	}
	gs.plan, gs.registry, gs.exec = plan, registry, exec
	gs.compiled = true
	return CodeOK
}

// closeExecLocked melepas resource cache; dipanggil saat rebuild, mutasi
// pasca-kompilasi (invalidate), dan free. gs.mu wajib dipegang.
func closeExecLocked(gs *graphState) {
	if gs.exec != nil {
		_ = gs.exec.Close()
		gs.exec = nil
	}
	if gs.registry != nil {
		_ = gs.registry.Close()
		gs.registry = nil
	}
	gs.plan = nil
	gs.compiled = false
}

// invalidateGraphLocked membatalkan cache kompilasi setelah mutasi graph.
// gs.mu wajib dipegang.
func invalidateGraphLocked(gs *graphState) {
	if gs.compiled {
		closeExecLocked(gs)
	}
}

// freeGraphState menandai graph freed dan melepas resource (idempoten).
func freeGraphState(gs *graphState) {
	gs.mu.Lock()
	defer gs.mu.Unlock()
	gs.freed.Store(true)
	closeExecLocked(gs)
}

func equalInt64s(a, b []int64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
