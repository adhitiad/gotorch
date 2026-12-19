package cabi

import (
	"context"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/tensor"
)

// GraphNew membuat graph baru dengan nama (panjang <= MaxGraphNameBytes).
func GraphNew(name string) (uint64, int32) {
	clearLastError()
	if len(name) > MaxGraphNameBytes {
		SetLastError("graph name exceeds %d bytes", MaxGraphNameBytes)
		return 0, CodeInvalidArg
	}
	gs := &graphState{name: name, g: compiler.NewGraph(name)}
	return handles.add(gs), CodeOK
}

// GraphAddValue mendeklarasikan value graph (dtype code + dims). Value tanpa
// producer adalah input graph yang di-bind saat execute.
func GraphAddValue(graph uint64, dtypeCode int32, dims []int32) (uint64, int32) {
	clearLastError()
	gs, code := getGraph(graph)
	if code != CodeOK {
		return 0, code
	}
	dt, code := DtypeFromCode(dtypeCode)
	if code != CodeOK {
		return 0, code
	}
	if _, code := validateShape(dims); code != CodeOK {
		SetLastError("invalid shape: rank %d outside 1..%d or non-positive dimension", len(dims), MaxShapeRank)
		return 0, code
	}
	gs.mu.Lock()
	defer gs.mu.Unlock()
	if gs.freed.Load() {
		SetLastError("graph %d is freed", graph)
		return 0, CodeInvalidHandle
	}
	if gs.values >= MaxGraphValues {
		SetLastError("graph value count exceeds %d", MaxGraphValues)
		return 0, CodeSizeLimit
	}
	shape := make([]int64, len(dims))
	for i, d := range dims {
		shape[i] = int64(d)
	}
	v, err := gs.g.AddValue(dt, shape)
	if err != nil {
		SetLastError("add graph value: %v", err)
		return 0, CodeInvalidArg
	}
	gs.values++
	invalidateGraphLocked(gs)
	return handles.add(&graphValue{gs: gs, v: v}), CodeOK
}

// GraphAddNode menambahkan satu node dari kode op tertutup dan mengembalikan
// handle value output node tersebut. GT_OP_OUTPUT menandai output graph:
// handle yang dikembalikannya dipakai di out_values GraphExecute.
func GraphAddNode(graph uint64, opCode int32, inVals []uint64) (uint64, int32) {
	clearLastError()
	gs, code := getGraph(graph)
	if code != CodeOK {
		return 0, code
	}
	op, ok := graphOpCodes[opCode]
	if !ok {
		SetLastError("unknown graph op code %d", opCode)
		return 0, CodeInvalidArg
	}
	values := make([]*compiler.Value, 0, len(inVals))
	for _, id := range inVals {
		gv, code := getGraphValue(id)
		if code != CodeOK {
			return 0, code
		}
		if gv.gs != gs {
			SetLastError("node input value %d belongs to another graph", id)
			return 0, CodeInvalidArg
		}
		values = append(values, gv.v)
	}
	gs.mu.Lock()
	defer gs.mu.Unlock()
	if gs.freed.Load() {
		SetLastError("graph %d is freed", graph)
		return 0, CodeInvalidHandle
	}
	if gs.nodes >= MaxGraphNodes {
		SetLastError("graph node count exceeds %d", MaxGraphNodes)
		return 0, CodeSizeLimit
	}
	node, err := gs.g.AddNode(op, values...)
	if err != nil {
		SetLastError("add graph node (%s): %v", op, err)
		return 0, CodeInvalidArg
	}
	gs.nodes++
	invalidateGraphLocked(gs)
	if len(node.Outputs) != 1 {
		SetLastError("op %s produced %d outputs, expected 1", op, len(node.Outputs))
		return 0, CodeInternal
	}
	return handles.add(&graphValue{gs: gs, v: node.Outputs[0]}), CodeOK
}

// GraphExecute menjalankan graph: bind tensor pemanggil ke value input
// (dtype+shape harus cocok dengan deklarasi), jalankan plan ter-cache, dan
// kembalikan setiap value output sebagai handle tensor baru milik pemanggil.
// Tensor intermediate ditutup otomatis setelah ekstraksi. Kesalahan
// kompilasi/eksekusi mengembalikan CodeBackend dengan pesan compiler/executor.
func GraphExecute(graph uint64, inValues, inTensors, outValues []uint64) ([]uint64, int32) {
	clearLastError()
	if len(inValues) != len(inTensors) {
		SetLastError("in_values/in_tensors length mismatch: %d vs %d", len(inValues), len(inTensors))
		return nil, CodeInvalidArg
	}
	gs, code := getGraph(graph)
	if code != CodeOK {
		return nil, code
	}
	gs.mu.Lock()
	defer gs.mu.Unlock()
	if gs.freed.Load() {
		SetLastError("graph %d is freed", graph)
		return nil, CodeInvalidHandle
	}

	bound := make(map[compiler.ValueID]*tensor.Tensor, len(inValues))
	for i := range inValues {
		gv, code := getGraphValue(inValues[i])
		if code != CodeOK {
			return nil, code
		}
		if gv.gs != gs {
			SetLastError("input value %d belongs to another graph", inValues[i])
			return nil, CodeInvalidArg
		}
		t, code := requireAny(inTensors[i])
		if code != CodeOK {
			return nil, code
		}
		meta, err := t.Metadata()
		if err != nil {
			SetLastError("tensor metadata: %v", err)
			return nil, CodeInternal
		}
		if meta.DType() != gv.v.DType {
			SetLastError("input value %d dtype mismatch: tensor is %s, value declares %s", inValues[i], meta.DType(), gv.v.DType)
			return nil, CodeDTypeMismatch
		}
		if dims := meta.Shape().Dims(); !equalInt64s(dims, gv.v.Shape) {
			SetLastError("input value %d shape mismatch: tensor %v, value %v", inValues[i], dims, gv.v.Shape)
			return nil, CodeShapeMismatch
		}
		bound[gv.v.ID] = t
	}
	// Semua value tanpa producer (input graph) wajib ter-bind.
	for _, v := range gs.g.Values() {
		if v.From == nil {
			if _, ok := bound[v.ID]; !ok {
				SetLastError("graph input value %d is not bound", v.ID)
				return nil, CodeInvalidArg
			}
		}
	}
	outs := make([]*compiler.Value, 0, len(outValues))
	for _, ov := range outValues {
		gv, code := getGraphValue(ov)
		if code != CodeOK {
			return nil, code
		}
		if gv.gs != gs {
			SetLastError("output value %d belongs to another graph", ov)
			return nil, CodeInvalidArg
		}
		if gv.v.From == nil {
			SetLastError("output value %d is a graph input, not produced", ov)
			return nil, CodeInvalidArg
		}
		outs = append(outs, gv.v)
	}

	if !gs.compiled {
		if code := gs.compileLocked(); code != CodeOK {
			return nil, code
		}
	}
	engine := compiler.NewExecutionEngine(gs.plan, gs.exec)
	for id, t := range bound {
		engine.SetInputValue(id, t)
	}
	if err := engine.Run(context.Background(), nil); err != nil {
		SetLastError("graph execute: %v", err)
		return nil, CodeBackend
	}

	all := engine.Outputs()
	keep := make(map[*tensor.Tensor]bool, len(bound)+len(outs))
	for _, t := range bound {
		keep[t] = true
	}
	results := make([]*tensor.Tensor, 0, len(outs))
	for _, v := range outs {
		val, ok := all[v.ID].(*tensor.Tensor)
		if !ok || val == nil {
			SetLastError("output value %d has no tensor result", v.ID)
			closeProducedExcept(all, keep)
			return nil, CodeInternal
		}
		keep[val] = true
		results = append(results, val)
	}
	closeProducedExcept(all, keep)
	outHandles := make([]uint64, 0, len(results))
	for _, t := range results {
		outHandles = append(outHandles, handles.add(t))
	}
	return outHandles, CodeOK
}

// closeProducedExcept menutup tensor hasil produksi di luar keep set (dedup
// per pointer) — mirror disiplin closeProducedTensors engine.
func closeProducedExcept(all map[compiler.ValueID]any, keep map[*tensor.Tensor]bool) {
	closed := make(map[*tensor.Tensor]bool, len(all))
	for _, v := range all {
		tt, ok := v.(*tensor.Tensor)
		if !ok || tt == nil || keep[tt] || closed[tt] {
			continue
		}
		closed[tt] = true
		_ = tt.Close()
	}
}
