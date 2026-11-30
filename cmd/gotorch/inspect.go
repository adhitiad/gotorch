package main

import (
	"errors"
	"flag"
	"io"

	"github.com/adhitiad/gotorch/src/cli"
	"github.com/adhitiad/gotorch/src/inspect"
)

func runEnv(args []string) (any, cli.ErrorCode, error) {
	fs := flag.NewFlagSet("env", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	if err := fs.Parse(args); err != nil {
		return nil, cli.CodeInvalidArgument, err
	}
	if fs.NArg() != 0 {
		return nil, cli.CodeInvalidArgument, errors.New("env takes no positional arguments")
	}
	return inspect.Environment(), cli.CodeExecution, nil
}

func runModel(args []string) (any, cli.ErrorCode, error) {
	fs := flag.NewFlagSet("model", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	dir := fs.String("dir", "", "local model directory")
	if err := fs.Parse(args); err != nil {
		return nil, cli.CodeInvalidArgument, err
	}
	if *dir == "" {
		return nil, cli.CodeInvalidArgument, errors.New("--dir is required")
	}
	if fs.NArg() != 0 {
		return nil, cli.CodeInvalidArgument, errors.New("model takes no positional arguments")
	}
	info, err := inspect.Model(*dir, inspect.DefaultLimits())
	if err != nil {
		return nil, cli.CodeExecution, err
	}
	return info, cli.CodeExecution, nil
}
