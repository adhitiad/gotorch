package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"strconv"
	"strings"

	"github.com/adhitiad/gotorch/src/cli"
	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/profiler"
)

const (
	maxProfileOps     = 16
	maxProfileDims    = 4
	maxProfileDim     = 1024
	maxProfileValues  = 1 << 20
	maxProfileWorkers = 64
)

func parseProfileShape(value string) ([]int64, error) {
	if value == "" {
		return nil, errors.New("--shape is required")
	}
	parts := strings.Split(value, ",")
	if len(parts) == 0 || len(parts) > maxProfileDims {
		return nil, fmt.Errorf("--shape must have 1 to %d dimensions", maxProfileDims)
	}
	dims := make([]int64, 0, len(parts))
	total := int64(1)
	for _, part := range parts {
		dim, err := strconv.ParseInt(strings.TrimSpace(part), 10, 64)
		if err != nil {
			return nil, fmt.Errorf("invalid shape dimension %q: %w", part, err)
		}
		if dim <= 0 || dim > maxProfileDim {
			return nil, fmt.Errorf("shape dimension must be between 1 and %d", maxProfileDim)
		}
		if total > maxProfileValues/dim {
			return nil, fmt.Errorf("shape element count exceeds %d", maxProfileValues)
		}
		total *= dim
		dims = append(dims, dim)
	}
	return dims, nil
}

func parseProfileOps(value string) ([]compiler.OpType, error) {
	if value == "" {
		return nil, errors.New("--ops is required")
	}
	parts := strings.Split(value, ",")
	if len(parts) == 0 || len(parts) > maxProfileOps {
		return nil, fmt.Errorf("--ops must have 1 to %d operations", maxProfileOps)
	}
	ops := make([]compiler.OpType, 0, len(parts))
	for _, part := range parts {
		name := strings.ToLower(strings.TrimSpace(part))
		switch name {
		case "add", "mul", "relu":
			ops = append(ops, compiler.OpType(name))
		default:
			return nil, fmt.Errorf("unsupported profile op %q", name)
		}
	}
	return ops, nil
}

func parseProfileDType(value string) (dtype.DType, error) {
	switch strings.ToLower(value) {
	case "float32":
		return dtype.Float32, nil
	case "float64":
		return dtype.Float64, nil
	default:
		return dtype.Invalid, fmt.Errorf("unsupported profile dtype %q", value)
	}
}

func profileGraph(ops []compiler.OpType, dims []int64, dType dtype.DType) (*compiler.Graph, error) {
	graph := compiler.NewGraph("cli-profile")
	left, err := graph.AddValue(dType, append([]int64(nil), dims...))
	if err != nil {
		return nil, err
	}
	right, err := graph.AddValue(dType, append([]int64(nil), dims...))
	if err != nil {
		return nil, err
	}
	current := left
	for _, op := range ops {
		var node *compiler.Node
		if op == compiler.OpRelu {
			node, err = graph.AddNode(op, current)
		} else {
			node, err = graph.AddNode(op, current, right)
		}
		if err != nil {
			return nil, err
		}
		current = node.Outputs[0]
	}
	if _, err := graph.AddNode(compiler.OpOutput, current); err != nil {
		return nil, err
	}
	if err := compiler.AssignInferredOutputs(graph); err != nil {
		return nil, err
	}
	return graph, nil
}

func runProfile(args []string) (any, cli.ErrorCode, error) {
	fs := flag.NewFlagSet("profile", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	opsArg := fs.String("ops", "add,mul", "comma-separated ops: add, mul, relu")
	shapeArg := fs.String("shape", "2,3", "comma-separated positive dimensions")
	dTypeArg := fs.String("dtype", "float32", "float32 or float64")
	workers := fs.Int("workers", 1, "planned worker bound, 1 to 64")
	if err := fs.Parse(args); err != nil {
		return nil, cli.CodeInvalidArgument, err
	}
	if fs.NArg() != 0 {
		return nil, cli.CodeInvalidArgument, errors.New("profile takes no positional arguments")
	}
	ops, err := parseProfileOps(*opsArg)
	if err != nil {
		return nil, cli.CodeInvalidArgument, err
	}
	dims, err := parseProfileShape(*shapeArg)
	if err != nil {
		return nil, cli.CodeInvalidArgument, err
	}
	dType, err := parseProfileDType(*dTypeArg)
	if err != nil {
		return nil, cli.CodeInvalidArgument, err
	}
	if *workers < 1 || *workers > maxProfileWorkers {
		return nil, cli.CodeInvalidArgument, fmt.Errorf("--workers must be between 1 and %d", maxProfileWorkers)
	}
	graph, err := profileGraph(ops, dims, dType)
	if err != nil {
		return nil, cli.CodeExecution, err
	}
	plan, err := compiler.NewExecutionPlan(graph, compiler.NewKernelSelector(nil), *workers)
	if err != nil {
		return nil, cli.CodeExecution, err
	}
	memoryPlan, err := compiler.NewMemoryPlan(graph, plan)
	if err != nil {
		return nil, cli.CodeExecution, err
	}
	report, err := profiler.Plan(plan, memoryPlan)
	if err != nil {
		return nil, cli.CodeExecution, err
	}
	return report, cli.CodeExecution, nil
}
