// Package main adalah titik masuk executable GoTorch.
// Antarmuka baris perintah memakai kontrak stabil dari src/cli.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/adhitiad/gotorch"
	"github.com/adhitiad/gotorch/src/cli"
	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/errs"
)

const (
	maxTextBytes = 1 << 20
	maxVocabSize = 1 << 20
)

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

type options struct {
	format cli.Format
	help   bool
	rest   []string
}

// parseOptions membaca flag global yang wajib berada sebelum nama perintah.
func parseOptions(args []string) (options, error) {
	opts := options{format: cli.TextFormat}
	i := 0
	for i < len(args) {
		arg := args[i]
		if arg == "--" {
			i++
			break
		}
		if arg == "-h" || arg == "--help" {
			opts.help = true
			i++
			continue
		}
		if arg == "--format" {
			if i+1 >= len(args) {
				return opts, fmt.Errorf("%w: --format requires a value", errs.ErrInvalidArgument)
			}
			format, err := cli.ParseFormat(args[i+1])
			if err != nil {
				return opts, err
			}
			opts.format = format
			i += 2
			continue
		}
		if strings.HasPrefix(arg, "--format=") {
			format, err := cli.ParseFormat(strings.TrimPrefix(arg, "--format="))
			if err != nil {
				return opts, err
			}
			opts.format = format
			i++
			continue
		}
		if strings.HasPrefix(arg, "-") {
			return opts, fmt.Errorf("%w: unknown global flag %q", errs.ErrInvalidArgument, arg)
		}
		break
	}
	opts.rest = args[i:]
	return opts, nil
}

func newRegistry() *cli.Registry {
	reg := cli.NewRegistry()
	for _, cmd := range []cli.Command{
		{Name: "version", Group: cli.GroupCore, Description: "Show version and package contracts"},
		{Name: "help", Group: cli.GroupCore, Description: "Show available command groups"},
		{Name: "tokenize", Group: cli.GroupData, Description: "Encode and decode text with a tokenizer"},
		{Name: "env", Group: cli.GroupInspect, Description: "Show environment diagnostics"},
		{Name: "model", Group: cli.GroupInspect, Description: "Inspect metadata in a local model directory"},
		{Name: "validate", Group: cli.GroupInspect, Description: "Validate a local model or bundle directory offline"},
		{Name: "dispatch", Group: cli.GroupInspect, Description: "Explain backend compatibility for operations"},
		{Name: "convert", Group: cli.GroupInspect, Description: "Inspect supported model metadata as JSON (GGUF)"},
		{Name: "registry", Group: cli.GroupRegistry, Description: "List or verify local model registry metadata"},
		{Name: "profile", Group: cli.GroupProfile, Description: "Show execution plan and memory estimates"},
		{Name: "benchmark", Group: cli.GroupProfile, Description: "Benchmark a dispatchable CPU kernel (bounded microbenchmark)"},
		{Name: "serve", Group: cli.GroupCore, Description: "Serving is app composition (app/serving), not a standalone CLI workflow"},
	} {
		if err := reg.Register(cmd); err != nil {
			panic(err)
		}
	}
	return reg
}

func run(args []string, stdout, stderr io.Writer) int {
	opts, err := parseOptions(args)
	if err != nil {
		return emitFailure(stdout, stderr, opts.format, "cli", cli.CodeInvalidArgument, err.Error())
	}
	reg := newRegistry()
	if opts.help || len(opts.rest) == 0 {
		return writeUsage(stdout, stderr, opts.format, reg)
	}
	name := opts.rest[0]
	if _, ok := reg.Lookup(name); !ok {
		return emitFailure(stdout, stderr, opts.format, name, cli.CodeUnknownCommand, fmt.Sprintf("unknown command %q", name))
	}
	switch name {
	case "version":
		return emitData(stdout, stderr, opts.format, name, newVersionData())
	case "help":
		return writeUsage(stdout, stderr, opts.format, reg)
	case "tokenize":
		dataResult, code, err := runTokenize(opts.rest[1:])
		if err != nil {
			return emitFailure(stdout, stderr, opts.format, name, code, err.Error())
		}
		return emitData(stdout, stderr, opts.format, name, dataResult)
	case "env":
		dataResult, code, err := runEnv(opts.rest[1:])
		if err != nil {
			return emitFailure(stdout, stderr, opts.format, name, code, err.Error())
		}
		return emitData(stdout, stderr, opts.format, name, dataResult)
	case "model":
		dataResult, code, err := runModel(opts.rest[1:])
		if err != nil {
			return emitFailure(stdout, stderr, opts.format, name, code, err.Error())
		}
		return emitData(stdout, stderr, opts.format, name, dataResult)
	case "validate":
		dataResult, code, err := runValidate(opts.rest[1:])
		if err != nil {
			return emitFailure(stdout, stderr, opts.format, name, code, err.Error())
		}
		return emitData(stdout, stderr, opts.format, name, dataResult)
	case "dispatch":
		dataResult, code, err := runDispatch(opts.rest[1:])
		if err != nil {
			return emitFailure(stdout, stderr, opts.format, name, code, err.Error())
		}
		return emitData(stdout, stderr, opts.format, name, dataResult)
	case "convert":
		dataResult, code, err := runConvert(opts.rest[1:])
		if err != nil {
			return emitFailure(stdout, stderr, opts.format, name, code, err.Error())
		}
		return emitData(stdout, stderr, opts.format, name, dataResult)
	case "benchmark":
		dataResult, code, err := runBenchmark(opts.rest[1:])
		if err != nil {
			return emitFailure(stdout, stderr, opts.format, name, code, err.Error())
		}
		return emitData(stdout, stderr, opts.format, name, dataResult)
	case "serve":
		_, code, err := runServe(opts.rest[1:])
		if err != nil {
			return emitFailure(stdout, stderr, opts.format, name, code, err.Error())
		}
		return emitData(stdout, stderr, opts.format, name, map[string]any{})
	case "registry":
		dataResult, code, err := runRegistry(opts.rest[1:])
		if err != nil {
			return emitFailure(stdout, stderr, opts.format, name, code, err.Error())
		}
		return emitData(stdout, stderr, opts.format, name, dataResult)
	case "profile":
		dataResult, code, err := runProfile(opts.rest[1:])
		if err != nil {
			return emitFailure(stdout, stderr, opts.format, name, code, err.Error())
		}
		return emitData(stdout, stderr, opts.format, name, dataResult)
	default:
		return emitFailure(stdout, stderr, opts.format, name, cli.CodeExecution, "command is registered but has no handler")
	}
}

func emitData(stdout, stderr io.Writer, format cli.Format, command string, data any) int {
	env, err := cli.NewEnvelope(command, data)
	if err != nil {
		return emitFailure(stdout, stderr, format, command, cli.CodeExecution, err.Error())
	}
	if err := cli.Write(stdout, format, env); err != nil {
		fmt.Fprintf(stderr, "cannot write output: %v\n", err)
		return cli.ExitError
	}
	return cli.ExitCode(env)
}

func emitFailure(stdout, stderr io.Writer, format cli.Format, command string, code cli.ErrorCode, message string) int {
	env, err := cli.NewErrorEnvelope(command, code, message)
	if err != nil {
		fmt.Fprintf(stderr, "cannot build error envelope: %v\n", err)
		return cli.ExitError
	}
	writer := stderr
	if format == cli.JSONFormat {
		writer = stdout
	}
	if err := cli.Write(writer, format, env); err != nil {
		fmt.Fprintf(stderr, "cannot write error: %v\n", err)
		return cli.ExitError
	}
	return cli.ExitCode(env)
}

type helpData struct {
	Groups []cli.Group `json:"groups"`
}

func writeUsage(stdout, stderr io.Writer, format cli.Format, reg *cli.Registry) int {
	if format == cli.JSONFormat {
		return emitData(stdout, stderr, format, "help", helpData{Groups: reg.Groups()})
	}
	fmt.Fprintln(stdout, "GoTorch CLI — stable command groups (P12-001).")
	fmt.Fprintln(stdout, "")
	fmt.Fprintln(stdout, "Usage:")
	fmt.Fprintln(stdout, "  go run ./cmd/gotorch [--format=text|json] <command> [args]")
	fmt.Fprintln(stdout, "")
	fmt.Fprintln(stdout, "Global flags must precede the command: --format, --help.")
	fmt.Fprintln(stdout, "")
	fmt.Fprintln(stdout, "Commands:")
	for _, group := range reg.Groups() {
		fmt.Fprintf(stdout, "  [%s]\n", group.Name)
		for _, cmd := range group.Commands {
			fmt.Fprintf(stdout, "    %-10s %s\n", cmd.Name, cmd.Description)
		}
	}
	return cli.ExitOK
}

type versionData struct {
	Version    string   `json:"version"`
	Module     string   `json:"module"`
	Package    string   `json:"package"`
	Contracts  []string `json:"contracts"`
	Tokenizers []string `json:"tokenizers"`
	Transforms []string `json:"transforms"`
}

func newVersionData() versionData {
	return versionData{
		Version:    gotorch.Version,
		Module:     "github.com/adhitiad/gotorch",
		Package:    "github.com/adhitiad/gotorch/src/data",
		Contracts:  []string{"Dataset", "Sample", "Sampler", "Batch", "Batcher", "DataLoader", "Cache", "Source"},
		Tokenizers: []string{"ByteTokenizer", "BPETokenizer", "WordPieceTokenizer", "UnigramTokenizer"},
		Transforms: []string{"TransformChain", "RequireFields", "CollateWithTransform"},
	}
}

type tokenizeData struct {
	Tokenizer   string   `json:"tokenizer"`
	Text        string   `json:"text"`
	VocabSize   int64    `json:"vocab_size"`
	TokenCount  int      `json:"token_count"`
	IDs         []int64  `json:"ids"`
	Tokens      []string `json:"tokens"`
	SpecialMask []bool   `json:"special_tokens_mask"`
	Decoded     string   `json:"decoded"`
	RoundTrip   bool     `json:"round_trip"`
}

func runTokenize(args []string) (tokenizeData, cli.ErrorCode, error) {
	var empty tokenizeData
	fs := flag.NewFlagSet("tokenize", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	tokenizerName := fs.String("tokenizer", "byte", "tokenizer: byte, bpe, wordpiece, unigram")
	text := fs.String("text", "", "text to encode")
	vocab := fs.Int("vocab", 200, "vocabulary size for trained tokenizers")
	if err := fs.Parse(args); err != nil {
		return empty, cli.CodeInvalidArgument, err
	}
	if *text == "" || len(*text) > maxTextBytes {
		return empty, cli.CodeInvalidArgument, errors.New("--text must be between 1 and 1048576 bytes")
	}
	if *vocab <= 0 || *vocab > maxVocabSize {
		return empty, cli.CodeInvalidArgument, errors.New("--vocab must be between 1 and 1048576")
	}

	ctx := context.Background()
	var tok data.Tokenizer
	switch strings.ToLower(*tokenizerName) {
	case "byte":
		tok = data.NewByteTokenizer()
	case "bpe":
		trained := data.NewByteLevelBPETokenizer(*vocab, data.DefaultSpecialIDs())
		if err := trained.Train([]string{*text}, *vocab); err != nil {
			return empty, cli.CodeExecution, err
		}
		tok = trained
	case "wordpiece":
		trained := data.NewWordPieceTokenizer(false, data.DefaultSpecialIDs())
		if err := trained.Train([]string{*text}, *vocab); err != nil {
			return empty, cli.CodeExecution, err
		}
		tok = trained
	case "unigram":
		trained := data.NewUnigramTokenizer(false, data.DefaultSpecialIDs())
		if err := trained.Train([]string{*text}, *vocab); err != nil {
			return empty, cli.CodeExecution, err
		}
		tok = trained
	default:
		return empty, cli.CodeInvalidArgument, fmt.Errorf("unknown tokenizer %q", *tokenizerName)
	}

	enc, err := tok.Encode(ctx, *text)
	if err != nil {
		return empty, cli.CodeExecution, err
	}
	decoded, err := tok.Decode(ctx, enc.IDs())
	if err != nil {
		return empty, cli.CodeExecution, err
	}
	return tokenizeData{
		Tokenizer:   strings.ToLower(*tokenizerName),
		Text:        *text,
		VocabSize:   tok.VocabSize(),
		TokenCount:  enc.Len(),
		IDs:         append([]int64(nil), enc.IDs()...),
		Tokens:      append([]string(nil), enc.Tokens()...),
		SpecialMask: append([]bool(nil), enc.SpecialTokensMask()...),
		Decoded:     decoded,
		RoundTrip:   decoded == *text,
	}, cli.CodeExecution, nil
}
