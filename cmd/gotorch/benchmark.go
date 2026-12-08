package main

import (
	"context"
	"encoding/binary"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"time"

	"github.com/adhitiad/gotorch/src/cli"
	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/shape"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

type benchmarkData struct {
	Operation string `json:"operation"`
	DType     string `json:"dtype"`
	Layout    string `json:"layout"`
	Size      int    `json:"size"`
	Iters     int    `json:"iters"`
	Warmup    int    `json:"warmup"`
	NsPerOp   int64  `json:"ns_per_op"`
	TotalNs   int64  `json:"total_ns"`
	Backend   string `json:"backend"`
	Note      string `json:"note"`
}

func runBenchmark(args []string) (benchmarkData, cli.ErrorCode, error) {
	var empty benchmarkData
	fs := flag.NewFlagSet("benchmark", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	op := fs.String("op", "add", "operation: add")
	dt := fs.String("dtype", "float32", "dtype: float32 or float64")
	layout := fs.String("layout", "contiguous", "layout: contiguous")
	size := fs.Int("size", 1024, "number of elements")
	iters := fs.Int("iters", 100, "measured iterations")
	warmup := fs.Int("warmup", 10, "warmup iterations")
	if err := fs.Parse(args); err != nil {
		return empty, cli.CodeInvalidArgument, err
	}
	if fs.NArg() != 0 {
		return empty, cli.CodeInvalidArgument, errors.New("benchmark takes no positional arguments")
	}
	if *size <= 0 || *size > 1<<20 || *iters <= 0 || *iters > 100000 || *warmup < 0 || *warmup > 100000 {
		return empty, cli.CodeInvalidArgument, errors.New("invalid benchmark size/iters/warmup")
	}
	if *layout != "contiguous" {
		return empty, cli.CodeInvalidArgument, fmt.Errorf("unsupported layout %q", *layout)
	}
	dtVal, err := parseBenchDType(*dt)
	if err != nil {
		return empty, cli.CodeInvalidArgument, err
	}
	if *op != "add" {
		return empty, cli.CodeInvalidArgument, fmt.Errorf("unsupported benchmark op %q", *op)
	}
	reg, err := compute.NewDefaultCPURegistry()
	if err != nil {
		return empty, cli.CodeExecution, err
	}
	defer reg.Close()
	spec := compute.KernelSpec{Operation: compute.OpAdd, DType: dtVal, Layout: tensor.LayoutContiguous}
	inv, cleanup, err := makeAddInvocation(dtVal, *size)
	if err != nil {
		return empty, cli.CodeExecution, err
	}
	defer cleanup()
	decision, err := reg.Explain(spec, inv)
	if err != nil {
		return empty, cli.CodeExecution, err
	}
	ctx := context.Background()
	for i := 0; i < *warmup; i++ {
		if err := reg.Execute(ctx, spec, inv); err != nil {
			return empty, cli.CodeExecution, err
		}
	}
	start := time.Now()
	for i := 0; i < *iters; i++ {
		if err := reg.Execute(ctx, spec, inv); err != nil {
			return empty, cli.CodeExecution, err
		}
	}
	total := time.Since(start)
	ns := total.Nanoseconds() / int64(*iters)
	return benchmarkData{Operation: *op, DType: *dt, Layout: *layout, Size: *size, Iters: *iters, Warmup: *warmup, NsPerOp: ns, TotalNs: total.Nanoseconds(), Backend: decision.Selected, Note: "bounded CPU microbenchmark; not a hardware proof"}, cli.CodeExecution, nil
}

func parseBenchDType(name string) (dtype.DType, error) {
	switch name {
	case "float32":
		return dtype.Float32, nil
	case "float64":
		return dtype.Float64, nil
	default:
		return dtype.Invalid, fmt.Errorf("unsupported dtype %q", name)
	}
}

func makeAddInvocation(dt dtype.DType, n int) (compute.Invocation, func(), error) {
	pool := storage.NewHeapAllocator()
	ctx := context.Background()
	mk := func() (compute.Argument, func(), error) {
		sh, err := shape.New(int64(n))
		if err != nil {
			return compute.Argument{}, nil, err
		}
		meta, err := tensor.NewMetadata(dt, sh)
		if err != nil {
			return compute.Argument{}, nil, err
		}
		size, err := meta.RequiredBytes()
		if err != nil {
			return compute.Argument{}, nil, err
		}
		st, err := pool.Allocate(ctx, size)
		if err != nil {
			return compute.Argument{}, nil, err
		}
		raw := make([]byte, int(size))
		if dt == dtype.Float64 {
			for i := 0; i < n; i++ {
				binary.LittleEndian.PutUint64(raw[i*8:], math.Float64bits(float64(i)))
			}
		} else {
			for i := 0; i < n; i++ {
				binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(float32(i)))
			}
		}
		if len(raw) > 0 {
			if _, err := st.WriteAt(raw, 0); err != nil {
				_ = st.Release()
				return compute.Argument{}, nil, err
			}
		}
		return compute.Argument{Metadata: meta, Storage: st}, func() { _ = st.Release() }, nil
	}
	a, c1, err := mk()
	if err != nil {
		return compute.Invocation{}, func() {}, err
	}
	b, c2, err := mk()
	if err != nil {
		c1()
		return compute.Invocation{}, func() {}, err
	}
	out, c3, err := mk()
	if err != nil {
		c1()
		c2()
		return compute.Invocation{}, func() {}, err
	}
	cleanup := func() { c1(); c2(); c3() }
	return compute.Invocation{Inputs: []compute.Argument{a, b}, Outputs: []compute.Argument{out}}, cleanup, nil
}
