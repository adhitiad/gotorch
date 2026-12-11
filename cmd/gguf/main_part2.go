package main

import (
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"runtime"
	"strings"
	"time"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/inference"
	"github.com/adhitiad/gotorch/src/interop"
)

func runBenchmark(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("benchmark", flag.ExitOnError)
	path := fs.String("path", "", "GGUF file path")
	runs := fs.Int("runs", 5, "number of forward runs")
	if err := fs.Parse(args); err != nil {
		fmt.Fprintln(stderr, err)
		return 2
	}
	if *path == "" {
		fmt.Fprintln(stderr, "error: --path is required")
		return 2
	}
	if *runs <= 0 {
		fmt.Fprintf(stderr, "error: --runs must be positive, got %d\n", *runs)
		return 2
	}

	ctx := context.Background()
	file, err := interop.ParseGGUFFile(*path, interop.DefaultGGUFLimits())
	if err != nil {
		fmt.Fprintf(stderr, "error: parse GGUF: %v\n", err)
		return 1
	}
	defer file.Close()

	tensorInfos := make([]inference.TensorInfo, 0, len(file.TensorNames()))
	for _, name := range file.TensorNames() {
		info, ok := file.Tensor(name)
		if !ok {
			fmt.Fprintf(stderr, "error: tensor %q not found\n", name)
			return 1
		}
		dims := make([]int64, len(info.Dimensions))
		for i, d := range info.Dimensions {
			dims[i] = int64(d)
		}
		tensorInfos = append(tensorInfos, inference.TensorInfo{
			Name:       info.Name,
			DType:      "F32",
			Dimensions: dims,
			ByteSize:   info.ByteSize,
			QuantType:  "none",
		})
	}

	art := &inference.ModelArtifact{
		Format:      inference.ModelFormatGGUF,
		Path:        *path,
		TensorInfos: tensorInfos,
	}
	loader, err := inference.NewGGUFModelLoader(art, file, inference.LoadOptions{})
	if err != nil {
		fmt.Fprintf(stderr, "error: create loader: %v\n", err)
		return 1
	}
	var beforeStats runtime.MemStats
	runtime.ReadMemStats(&beforeStats)
	loadStart := time.Now()
	model, err := loader.Load(ctx)
	loadElapsed := time.Since(loadStart)
	if err != nil {
		fmt.Fprintf(stderr, "error: load model: %v\n", err)
		return 1
	}
	defer model.Close(ctx)

	// Buat input dummy: [1, 4] token IDs.
	input := []int64{0, 1, 2, 3}

	var total time.Duration
	for i := 0; i < *runs; i++ {
		start := time.Now()
		_, _, err := model.Forward(ctx, input, nil)
		if err != nil {
			fmt.Fprintf(stderr, "error: forward run %d: %v\n", i, err)
			return 1
		}
		total += time.Since(start)
	}
	var afterStats runtime.MemStats
	runtime.ReadMemStats(&afterStats)
	avg := total / time.Duration(*runs)
	tokensPerSec := 0.0
	if total > 0 {
		tokensPerSec = float64(*runs*len(input)) / total.Seconds()
	}
	var payloadBytes int64
	for _, ti := range tensorInfos {
		payloadBytes += ti.ByteSize
	}
	fileBytes := int64(0)
	if info, statErr := os.Stat(*path); statErr == nil {
		fileBytes = info.Size()
	}
	fmt.Fprintf(stdout, "benchmark: %d runs, avg forward %v\n", *runs, avg)
	fmt.Fprintf(stdout, "load_time=%v\n", loadElapsed)
	fmt.Fprintf(stdout, "forward_tokens_per_sec=%.2f\n", tokensPerSec)
	fmt.Fprintf(stdout, "heap_total_alloc_delta_bytes=%d\n", int64(afterStats.TotalAlloc-beforeStats.TotalAlloc))
	fmt.Fprintf(stdout, "gguf_file_bytes=%d tensor_payload_bytes=%d\n", fileBytes, payloadBytes)
	return 0
}

func runManifest(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("manifest", flag.ExitOnError)
	platform := fs.String("platform", "", "platform GOOS/GOARCH (default: current runtime)")
	if err := fs.Parse(args); err != nil {
		fmt.Fprintln(stderr, err)
		return 2
	}
	manifest, err := inference.BuildQuantizedCompatibilityManifest(*platform)
	if err != nil {
		fmt.Fprintf(stderr, "error: build manifest: %v\n", err)
		return 1
	}
	raw, err := manifest.MarshalJSON()
	if err != nil {
		fmt.Fprintf(stderr, "error: marshal manifest: %v\n", err)
		return 1
	}
	var pretty bytes.Buffer
	if err := json.Indent(&pretty, raw, "", "  "); err != nil {
		fmt.Fprintf(stderr, "error: indent manifest: %v\n", err)
		return 1
	}
	fmt.Fprintln(stdout, pretty.String())
	return 0
}

func runCapabilities(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("capabilities", flag.ExitOnError)
	path := fs.String("path", "", "ONNX model file path")
	if err := fs.Parse(args); err != nil {
		fmt.Fprintln(stderr, err)
		return 2
	}
	if *path == "" {
		fmt.Fprintln(stderr, "error: --path is required")
		return 2
	}
	model, err := interop.ImportONNX(*path, interop.DefaultONNXLimits())
	if err != nil {
		fmt.Fprintf(stderr, "error: import ONNX: %v\n", err)
		return 1
	}
	defer model.Close()

	registry, err := compute.NewDefaultCPURegistry()
	if err != nil {
		fmt.Fprintf(stderr, "error: create compute registry: %v\n", err)
		return 1
	}
	defer registry.Close()

	negotiation, err := interop.NegotiateONNXCapabilitiesWithRegistry(registry, model)
	if err != nil {
		fmt.Fprintf(stderr, "error: negotiate capabilities: %v\n", err)
		return 1
	}
	raw, err := json.Marshal(negotiation)
	if err != nil {
		fmt.Fprintf(stderr, "error: marshal negotiation: %v\n", err)
		return 1
	}
	var pretty bytes.Buffer
	if err := json.Indent(&pretty, raw, "", "  "); err != nil {
		fmt.Fprintf(stderr, "error: indent negotiation: %v\n", err)
		return 1
	}
	fmt.Fprintln(stdout, pretty.String())
	if negotiation.Recommended == "" {
		fmt.Fprintf(stderr, "note: no registered backend is fully capable for this graph (operators: %s)\n", strings.Join(negotiation.Operators, ", "))
	}
	return 0
}

func generationDefaultSampling() generation.SamplingConfig {
	return generation.SamplingConfig{
		Temperature:       0,
		RepetitionPenalty: 1.0,
		Seed:              42,
	}
}
