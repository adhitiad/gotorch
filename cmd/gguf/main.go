// Command gguf menyediakan contoh CLI offline untuk inspect, validate, load,
// generate, dan benchmark model GGUF menggunakan runtime Go-native TASK_14.
// Semua komputasi dilakukan oleh GoTorch murni; tidak ada dependensi Python,
// CGo, atau runtime ONNX eksternal.
package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"os"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/inference"
	"github.com/adhitiad/gotorch/src/interop"
)

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	if len(args) < 1 {
		fmt.Fprintln(stderr, "usage: gguf <command> [args]")
		fmt.Fprintln(stderr, "commands: inspect, validate, load, generate, benchmark, manifest, capabilities")
		return 2
	}
	switch args[0] {
	case "inspect":
		return runInspect(args[1:], stdout, stderr)
	case "validate":
		return runValidate(args[1:], stdout, stderr)
	case "load":
		return runLoad(args[1:], stdout, stderr)
	case "generate":
		return runGenerate(args[1:], stdout, stderr)
	case "benchmark":
		return runBenchmark(args[1:], stdout, stderr)
	case "manifest":
		return runManifest(args[1:], stdout, stderr)
	case "capabilities":
		return runCapabilities(args[1:], stdout, stderr)
	case "-h", "--help", "help":
		fmt.Fprintln(stdout, "gguf — Go-native GGUF model runtime (TASK_14)")
		fmt.Fprintln(stdout, "")
		fmt.Fprintln(stdout, "commands:")
		fmt.Fprintln(stdout, "  inspect <file>      inspect GGUF metadata and tensors")
		fmt.Fprintln(stdout, "  validate <file>     validate GGUF file structure")
		fmt.Fprintln(stdout, "  load <file>         load GGUF model and report descriptor")
		fmt.Fprintln(stdout, "  generate <file>     generate text from a GGUF model (synthetic prompt)")
		fmt.Fprintln(stdout, "  benchmark <file>    benchmark GGUF load + forward (with load time, tokens/sec, heap and payload metrics)")
		fmt.Fprintln(stdout, "  manifest            print the signed-off quantized compatibility manifest (JSON)")
		fmt.Fprintln(stdout, "  capabilities <file> negotiate ONNX operators against the default CPU registry (JSON)")
		return 0
	default:
		fmt.Fprintf(stderr, "unknown command: %q\n", args[0])
		return 2
	}
}

func runInspect(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("inspect", flag.ExitOnError)
	path := fs.String("path", "", "GGUF file path")
	if err := fs.Parse(args); err != nil {
		fmt.Fprintln(stderr, err)
		return 2
	}
	if *path == "" {
		fmt.Fprintln(stderr, "error: --path is required")
		return 2
	}
	file, err := interop.ParseGGUFFile(*path, interop.DefaultGGUFLimits())
	if err != nil {
		fmt.Fprintf(stderr, "error: parse GGUF: %v\n", err)
		return 1
	}
	defer file.Close()

	fmt.Fprintf(stdout, "GGUF version: %d\n", file.Version())
	fmt.Fprintf(stdout, "alignment: %d\n", file.Alignment())
	fmt.Fprintf(stdout, "metadata keys:\n")
	for _, key := range file.MetadataKeys() {
		value, _ := file.Metadata(key)
		fmt.Fprintf(stdout, "  %s = %s\n", key, value.String)
	}
	fmt.Fprintf(stdout, "tensors:\n")
	for _, name := range file.TensorNames() {
		info, _ := file.Tensor(name)
		fmt.Fprintf(stdout, "  %s: type=%s dims=%v bytes=%d\n", name, info.Type, info.Dimensions, info.ByteSize)
	}
	return 0
}

func runValidate(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("validate", flag.ExitOnError)
	path := fs.String("path", "", "GGUF file path")
	if err := fs.Parse(args); err != nil {
		fmt.Fprintln(stderr, err)
		return 2
	}
	if *path == "" {
		fmt.Fprintln(stderr, "error: --path is required")
		return 2
	}
	file, err := interop.ParseGGUFFile(*path, interop.DefaultGGUFLimits())
	if err != nil {
		fmt.Fprintf(stderr, "error: invalid GGUF: %v\n", err)
		return 1
	}
	defer file.Close()

	// Validasi tensor dapat dibaca.
	for _, name := range file.TensorNames() {
		_, err := file.TensorFloat32(name)
		if err != nil {
			fmt.Fprintf(stderr, "error: tensor %q unreadable: %v\n", name, err)
			return 1
		}
	}
	fmt.Fprintln(stdout, "valid: GGUF file structure and tensors are readable")
	return 0
}

func runLoad(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("load", flag.ExitOnError)
	path := fs.String("path", "", "GGUF file path")
	dtype := fs.String("dtype", "F32", "target compute dtype (F32/F64)")
	if err := fs.Parse(args); err != nil {
		fmt.Fprintln(stderr, err)
		return 2
	}
	if *path == "" {
		fmt.Fprintln(stderr, "error: --path is required")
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
	loader, err := inference.NewGGUFModelLoader(art, file, inference.LoadOptions{DType: *dtype})
	if err != nil {
		fmt.Fprintf(stderr, "error: create loader: %v\n", err)
		return 1
	}
	model, err := loader.Load(ctx)
	if err != nil {
		fmt.Fprintf(stderr, "error: load model: %v\n", err)
		return 1
	}
	defer model.Close(ctx)

	fmt.Fprintf(stdout, "loaded model: %s\n", model.Descriptor().ID)
	fmt.Fprintf(stdout, "  architecture: %s\n", model.Manifest().Architecture)
	fmt.Fprintf(stdout, "  vocab: %d\n", model.Descriptor().VocabularySize)
	fmt.Fprintf(stdout, "  hidden: %d\n", model.Descriptor().HiddenSize)
	fmt.Fprintf(stdout, "  layers: %d\n", model.Descriptor().Layers)
	fmt.Fprintf(stdout, "  query heads: %d\n", model.Descriptor().QueryHeads)
	fmt.Fprintf(stdout, "  kv heads: %d\n", model.Descriptor().KeyValueHeads)
	fmt.Fprintf(stdout, "  max positions: %d\n", model.Descriptor().MaxPositionEmbeddings)
	fmt.Fprintf(stdout, "  dtype: %s\n", model.Descriptor().DType)
	fmt.Fprintf(stdout, "  tokenizer: %s\n", model.Descriptor().TokenizerAlgorithm)
	fmt.Fprintln(stdout, "status: loaded and ready for inference")
	return 0
}

func runGenerate(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("generate", flag.ExitOnError)
	path := fs.String("path", "", "GGUF file path")
	prompt := fs.String("prompt", "", "text prompt")
	maxNew := fs.Int("max-new", 0, "max new tokens (0 = use default)")
	if err := fs.Parse(args); err != nil {
		fmt.Fprintln(stderr, err)
		return 2
	}
	if *path == "" {
		fmt.Fprintln(stderr, "error: --path is required")
		return 2
	}
	if *prompt == "" {
		fmt.Fprintln(stderr, "error: --prompt is required")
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
	model, err := loader.Load(ctx)
	if err != nil {
		fmt.Fprintf(stderr, "error: load model: %v\n", err)
		return 1
	}
	defer model.Close(ctx)

	// Utamakan tokenizer yang terikat dari metadata GGUF model itu sendiri;
	// hanya bila model tidak menyertakannya, contoh CLI memakai tokenizer
	// dummy kecil agar prompt tetap dapat didemonstrasikan.
	tok := model.Tokenizer()
	if tok == nil {
		tok, err = data.NewTokenizerFromConfig(&data.TokenizerConfig{
			Vocab: map[string]int64{
				"<pad>": 0,
				"<bos>": 1,
				"<eos>": 2,
				"a":     3,
				"b":     4,
				"c":     5,
			},
			SpecialTokens: map[string]string{
				"bos_token": "<bos>",
				"eos_token": "<eos>",
				"pad_token": "<pad>",
			},
		}, data.TokenizerAlgorithmBPE)
		if err != nil {
			fmt.Fprintf(stderr, "error: create tokenizer: %v\n", err)
			return 1
		}
	}

	// Batas total mengikuti konteks model bila lebih kecil dari default CLI,
	// agar token yang digenerate tidak melampaui posisi model.
	totalTokens := 128
	if limit := model.Descriptor().MaxPositionEmbeddings; limit > 0 && limit < int64(totalTokens) {
		totalTokens = int(limit)
	}
	gen, err := inference.NewGGUFGenerator(model, tok, inference.GGUFGeneratorOptions{
		Limits:   inference.TextLimits{MaxBatchSize: 1, MaxPromptTokens: 64, MaxNewTokens: *maxNew, MaxTotalTokens: totalTokens},
		Sampling: generationDefaultSampling(),
	})
	if err != nil {
		fmt.Fprintf(stderr, "error: create generator: %v\n", err)
		return 1
	}

	result, err := gen.Generate(ctx, *prompt)
	if err != nil {
		fmt.Fprintf(stderr, "error: generate: %v\n", err)
		return 1
	}
	fmt.Fprintf(stdout, "prompt: %q\n", *prompt)
	fmt.Fprintf(stdout, "generated: %q\n", result.Text)
	fmt.Fprintf(stdout, "prompt tokens: %v\n", result.PromptTokenIDs)
	fmt.Fprintf(stdout, "generated tokens: %v\n", result.GeneratedIDs)
	return 0
}
