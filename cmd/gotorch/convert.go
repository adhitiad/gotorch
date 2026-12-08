package main

import (
	"errors"
	"flag"
	"io"

	"github.com/adhitiad/gotorch/src/cli"
	"github.com/adhitiad/gotorch/src/interop"
)

type convertData struct {
	Format   string            `json:"format"`
	Path     string            `json:"path"`
	Version  uint32            `json:"version,omitempty"`
	Metadata map[string]string `json:"metadata,omitempty"`
	Tensors  []string          `json:"tensors,omitempty"`
}

func runConvert(args []string) (convertData, cli.ErrorCode, error) {
	var empty convertData
	fs := flag.NewFlagSet("convert", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	ggufPath := fs.String("gguf", "", "GGUF file path to inspect/convert metadata")
	if err := fs.Parse(args); err != nil {
		return empty, cli.CodeInvalidArgument, err
	}
	if fs.NArg() != 0 || *ggufPath == "" {
		return empty, cli.CodeInvalidArgument, errors.New("convert requires --gguf <path>")
	}
	file, err := interop.ParseGGUFFile(*ggufPath, interop.DefaultGGUFLimits())
	if err != nil {
		return empty, cli.CodeExecution, err
	}
	defer file.Close()
	meta := make(map[string]string)
	for _, key := range file.MetadataKeys() {
		value, _ := file.Metadata(key)
		meta[key] = value.String
	}
	return convertData{Format: "gguf", Path: *ggufPath, Version: file.Version(), Metadata: meta, Tensors: file.TensorNames()}, cli.CodeExecution, nil
}
