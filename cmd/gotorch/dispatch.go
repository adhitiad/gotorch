package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"strings"

	"github.com/adhitiad/gotorch/src/cli"
	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/inspect"
	"github.com/adhitiad/gotorch/src/tensor"
)

func runDispatch(args []string) (any, cli.ErrorCode, error) {
	fs := flag.NewFlagSet("dispatch", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	operations := fs.String("op", "", "comma-separated operation names (required)")
	dtypeName := fs.String("dtype", "float32", "compute dtype, e.g. float32, float64, bfloat16")
	layoutName := fs.String("layout", "contiguous", "tensor layout: contiguous or strided")
	preferenceName := fs.String("preference", "", "preferred backend kind: reference, simd, or blas")
	if err := fs.Parse(args); err != nil {
		return nil, cli.CodeInvalidArgument, err
	}
	if fs.NArg() != 0 {
		return nil, cli.CodeInvalidArgument, errors.New("dispatch takes no positional arguments")
	}
	requests, err := parseDispatchRequests(*operations, *dtypeName, *layoutName)
	if err != nil {
		return nil, cli.CodeInvalidArgument, err
	}
	preference, err := parseBackendPreference(*preferenceName)
	if err != nil {
		return nil, cli.CodeInvalidArgument, err
	}
	snapshot, err := inspect.Dispatch(inspect.DispatchConfig{Requests: requests, Preference: preference})
	if err != nil {
		return nil, cli.CodeExecution, err
	}
	return snapshot, cli.CodeExecution, nil
}

func parseDispatchRequests(rawOperations, dtypeName, layoutName string) ([]inspect.DispatchRequest, error) {
	elementType, err := parseDType(dtypeName)
	if err != nil {
		return nil, err
	}
	layout, err := parseLayout(layoutName)
	if err != nil {
		return nil, err
	}
	rawOperations = strings.TrimSpace(rawOperations)
	if rawOperations == "" {
		return nil, errors.New("--op is required")
	}
	requests := make([]inspect.DispatchRequest, 0, 1)
	seen := make(map[string]struct{})
	for _, raw := range strings.Split(rawOperations, ",") {
		operation := strings.TrimSpace(raw)
		if operation == "" {
			return nil, fmt.Errorf("--op contains an empty operation name")
		}
		if _, ok := seen[operation]; ok {
			continue
		}
		seen[operation] = struct{}{}
		requests = append(requests, inspect.DispatchRequest{Operation: operation, DType: elementType, Layout: layout})
	}
	if len(requests) > inspect.MaxDispatchProbes {
		return nil, fmt.Errorf("--op accepts at most %d distinct operations", inspect.MaxDispatchProbes)
	}
	return requests, nil
}

func parseDType(name string) (dtype.DType, error) {
	normalized := strings.ToLower(strings.TrimSpace(name))
	for elementType := dtype.Bool; elementType <= dtype.Complex128; elementType++ {
		if elementType.String() == normalized {
			return elementType, nil
		}
	}
	return dtype.DType(0), fmt.Errorf("unknown dtype %q", name)
}

func parseLayout(name string) (tensor.Layout, error) {
	switch strings.ToLower(strings.TrimSpace(name)) {
	case "contiguous":
		return tensor.LayoutContiguous, nil
	case "strided":
		return tensor.LayoutStrided, nil
	default:
		return tensor.LayoutInvalid, fmt.Errorf("unknown layout %q", name)
	}
}

func parseBackendPreference(name string) (compute.BackendKind, error) {
	switch strings.ToLower(strings.TrimSpace(name)) {
	case "":
		return compute.BackendInvalid, nil
	case "reference":
		return compute.BackendReference, nil
	case "simd":
		return compute.BackendSIMD, nil
	case "blas":
		return compute.BackendBLAS, nil
	default:
		return compute.BackendInvalid, fmt.Errorf("unknown backend preference %q", name)
	}
}
