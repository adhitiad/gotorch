package main

import (
	"errors"
	"flag"
	"io"

	"github.com/adhitiad/gotorch/src/cli"
	"github.com/adhitiad/gotorch/src/registry"
)

type registryListData struct {
	Entries []registry.Entry `json:"entries"`
}

type registryVerifyData struct {
	Reports []registry.Report `json:"reports"`
}

func runRegistry(args []string) (any, cli.ErrorCode, error) {
	if len(args) == 0 {
		return nil, cli.CodeInvalidArgument, errors.New("registry requires a subcommand: list or verify")
	}
	switch args[0] {
	case "list":
		return runRegistryList(args[1:])
	case "verify":
		return runRegistryVerify(args[1:])
	default:
		return nil, cli.CodeInvalidArgument, errors.New("unknown registry subcommand: " + args[0])
	}
}

func runRegistryList(args []string) (any, cli.ErrorCode, error) {
	fs := flag.NewFlagSet("registry list", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	path := fs.String("file", registry.DefaultFileName, "registry metadata file")
	if err := fs.Parse(args); err != nil {
		return nil, cli.CodeInvalidArgument, err
	}
	if fs.NArg() != 0 {
		return nil, cli.CodeInvalidArgument, errors.New("registry list takes no positional arguments")
	}
	reg, err := registry.ReadFile(*path, registry.DefaultLimits())
	if err != nil {
		return nil, cli.CodeExecution, err
	}
	return registryListData{Entries: reg.Entries()}, cli.CodeExecution, nil
}

func runRegistryVerify(args []string) (any, cli.ErrorCode, error) {
	fs := flag.NewFlagSet("registry verify", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	path := fs.String("file", registry.DefaultFileName, "registry metadata file")
	name := fs.String("name", "", "verify only this model name")
	if err := fs.Parse(args); err != nil {
		return nil, cli.CodeInvalidArgument, err
	}
	if fs.NArg() != 0 {
		return nil, cli.CodeInvalidArgument, errors.New("registry verify takes no positional arguments")
	}
	reg, err := registry.ReadFile(*path, registry.DefaultLimits())
	if err != nil {
		return nil, cli.CodeExecution, err
	}
	var reports []registry.Report
	if *name == "" {
		reports, err = registry.VerifyAll(reg, *path, registry.DefaultLimits())
	} else {
		var report registry.Report
		report, err = registry.Verify(reg, *name, *path, registry.DefaultLimits())
		if err == nil {
			reports = []registry.Report{report}
		}
	}
	if err != nil {
		return nil, cli.CodeExecution, err
	}
	return registryVerifyData{Reports: reports}, cli.CodeExecution, nil
}
