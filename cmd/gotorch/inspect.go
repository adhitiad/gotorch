package main

import (
	"errors"
	"flag"
	"github.com/adhitiad/gotorch/src/interop"
	"io"
	"os"
	"path/filepath"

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
	verify := fs.Bool("verify", false, "verify bundle manifest/checksums offline")
	if err := fs.Parse(args); err != nil {
		return nil, cli.CodeInvalidArgument, err
	}
	if *dir == "" {
		return nil, cli.CodeInvalidArgument, errors.New("--dir is required")
	}
	if fs.NArg() != 0 {
		return nil, cli.CodeInvalidArgument, errors.New("model takes no positional arguments")
	}
	if *verify {
		result, err := inspect.Bundle(*dir)
		if err != nil {
			return nil, cli.CodeExecution, err
		}
		return result, cli.CodeExecution, nil
	}
	info, err := inspect.Model(*dir, inspect.DefaultLimits())
	if err != nil {
		return nil, cli.CodeExecution, err
	}
	return info, cli.CodeExecution, nil
}
func runValidate(args []string) (any, cli.ErrorCode, error) {
	fs := flag.NewFlagSet("validate", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	dir := fs.String("dir", "", "local model or bundle directory")
	if err := fs.Parse(args); err != nil {
		return nil, cli.CodeInvalidArgument, err
	}
	if *dir == "" {
		return nil, cli.CodeInvalidArgument, errors.New("--dir is required")
	}
	if fs.NArg() != 0 {
		return nil, cli.CodeInvalidArgument, errors.New("validate takes no positional arguments")
	}
	// If a bundle manifest exists, validate bundle (manifest+checksums) offline.
	manifestPath := filepath.Join(*dir, interop.ModelBundleManifestFile)
	if _, err := os.Stat(manifestPath); err == nil {
		result, err := inspect.Bundle(*dir)
		if err != nil {
			return nil, cli.CodeExecution, err
		}
		return result, cli.CodeExecution, nil
	}
	info, err := inspect.Model(*dir, inspect.DefaultLimits())
	if err != nil {
		return nil, cli.CodeExecution, err
	}
	return info, cli.CodeExecution, nil
}
