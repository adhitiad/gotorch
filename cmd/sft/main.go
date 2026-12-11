// Command sft menjalankan supervised fine-tuning (SFT) kausal end-to-end
// murni Go: memuat checkpoint Hugging Face SafeTensors lewat jalur
// TASK_32, melatih dengan data instruksi JSONL berlabel (template chat
// berversi), menyimpan checkpoint pelatihan, lalu memuat ulang model
// hasil SFT untuk evaluasi dan inference greedy singkat. Tidak ada
// dependensi Python, CGo, atau runtime bahasa asing pada jalur inti.
//
// Contoh:
//
//	go run ./cmd/sft -checkpoint-dir /path/to/snapshot \
//	  -tokenizer /path/to/tokenizer.json -dataset data.jsonl \
//	  -out sft-checkpoint.bin -epochs 2 -tokenizer-revision <rev>
package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/machine"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/training"
	"github.com/adhitiad/gotorch/src/transformer"
)

type options struct {
	checkpointDir     string
	tokenizerPath     string
	datasetPath       string
	outPath           string
	epochs            int
	learningRate      float64
	seed              int64
	batchSize         int
	accumSteps        int
	maxLen            int
	templateVersion   string
	tokenizerRevision string
	sourceRevision    string
}

func main() {
	ctx := context.Background()
	if err := machine.Check(); err != nil {
		fmt.Fprintf(os.Stderr, "sft: %v\n", err)
		os.Exit(1)
	}
	if err := run(ctx, os.Args[1:], os.Stdout); err != nil {
		fmt.Fprintf(os.Stderr, "sft: %v\n", err)
		os.Exit(1)
	}
}

func parseOptions(args []string, stdout io.Writer) (options, error) {
	var opts options
	fs := flag.NewFlagSet("sft", flag.ContinueOnError)
	fs.SetOutput(stdout)
	fs.StringVar(&opts.checkpointDir, "checkpoint-dir", "", "direktori snapshot Hugging Face (config.json, model.safetensors)")
	fs.StringVar(&opts.tokenizerPath, "tokenizer", "", "path tokenizer.json ByteLevel Hugging Face")
	fs.StringVar(&opts.datasetPath, "dataset", "", "path dataset JSONL instruksi (instruction/input/output)")
	fs.StringVar(&opts.outPath, "out", "", "path checkpoint pelatihan yang ditulis")
	fs.IntVar(&opts.epochs, "epochs", 2, "jumlah epoch")
	fs.Float64Var(&opts.learningRate, "lr", 0.01, "learning rate awal")
	fs.Int64Var(&opts.seed, "seed", 7, "seed resep")
	fs.IntVar(&opts.batchSize, "batch-size", 2, "ukuran batch collate")
	fs.IntVar(&opts.accumSteps, "accum-steps", 1, "langkah akumulasi gradien")
	fs.IntVar(&opts.maxLen, "max-len", 128, "panjang sequence maksimum")
	fs.StringVar(&opts.templateVersion, "template", "chatml/1", "versi template chat")
	fs.StringVar(&opts.tokenizerRevision, "tokenizer-revision", "", "revisi tokenizer (identitas, wajib)")
	fs.StringVar(&opts.sourceRevision, "source-revision", "", "revisi sumber checkpoint (default: nama direktori)")
	if err := fs.Parse(args); err != nil {
		return options{}, err
	}
	if fs.NArg() != 0 {
		return options{}, fmt.Errorf("%w: unexpected arguments %v", errs.ErrInvalidArgument, fs.Args())
	}
	return opts, nil
}

func (o options) validate() error {
	if o.checkpointDir == "" || o.tokenizerPath == "" || o.datasetPath == "" || o.outPath == "" {
		return fmt.Errorf("%w: -checkpoint-dir, -tokenizer, -dataset, dan -out wajib diisi", errs.ErrInvalidArgument)
	}
	if o.epochs <= 0 || o.batchSize <= 0 || o.accumSteps <= 0 || o.maxLen <= 0 {
		return fmt.Errorf("%w: epochs, batch-size, accum-steps, dan max-len harus positif", errs.ErrInvalidArgument)
	}
	if !(o.learningRate > 0) || math.IsNaN(o.learningRate) || math.IsInf(o.learningRate, 0) {
		return fmt.Errorf("%w: lr harus positif dan finite", errs.ErrInvalidArgument)
	}
	if strings.TrimSpace(o.tokenizerRevision) == "" {
		return fmt.Errorf("%w: -tokenizer-revision wajib diisi", errs.ErrInvalidArgument)
	}
	return nil
}

func templatePreset(version string) (startToken, eosToken, padToken string, ok bool) {
	switch version {
	case "chatml/1":
		return "<|im_start|>", "<|im_end|>", "<|endoftext|>", true
	case "llama3/1":
		return "<|begin_of_text|>", "<|eot_id|>", "<|finetune_right_pad_id|>", true
	default:
		return "", "", "", false
	}
}

func run(ctx context.Context, args []string, stdout io.Writer) error {
	if err := machine.Check(); err != nil {
		return err
	}
	opts, err := parseOptions(args, stdout)
	if err != nil {
		if err == flag.ErrHelp {
			return nil
		}
		return err
	}
	if err := opts.validate(); err != nil {
		return err
	}
	tmpl, ok := data.LookupChatTemplate(opts.templateVersion)
	if !ok {
		return fmt.Errorf("%w: template chat %q tidak dikenal", errs.ErrInvalidArgument, opts.templateVersion)
	}
	startToken, eosToken, padToken, ok := templatePreset(opts.templateVersion)
	if !ok {
		return fmt.Errorf("%w: template chat %q tidak didukung CLI (pakai chatml/1 atau llama3/1)", errs.ErrUnsupportedOperation, opts.templateVersion)
	}
	sourceRevision := opts.sourceRevision
	if strings.TrimSpace(sourceRevision) == "" {
		sourceRevision = filepath.Base(filepath.Clean(opts.checkpointDir))
	}

	plan, err := loadPlan(opts.checkpointDir)
	if err != nil {
		return err
	}
	tokenizer, err := data.LoadHuggingFaceByteLevelTokenizerFile(opts.tokenizerPath)
	if err != nil {
		return fmt.Errorf("load tokenizer: %w", err)
	}
	if _, present := tokenizer.SpecialTokens()[padToken]; !present {
		padToken = eosToken
	}
	collate, err := data.NewInstructionCollateWithConfig(tokenizer, data.InstructionCollateConfig{
		MaxLen:            opts.maxLen,
		Truncate:          data.TruncateNone,
		Template:          tmpl,
		TokenizerRevision: opts.tokenizerRevision,
		StartToken:        startToken,
		EOSToken:          eosToken,
		PadToken:          padToken,
	})
	if err != nil {
		return err
	}
	identity := training.LoadedModelIdentity{
		SourceRevision:    sourceRevision,
		TokenizerRevision: opts.tokenizerRevision,
		TemplateVersion:   opts.templateVersion,
	}

	firstInstruction, firstInput, err := firstRecordFields(ctx, opts.datasetPath)
	if err != nil {
		return err
	}

	buildRecipe := func(epochs int, seed int64) (*training.LoadedModelRecipe, *interop.LoadedCheckpointModel, func(), error) {
		loaded, err := interop.LoadExecutableHuggingFaceCheckpoint(ctx, plan, opts.checkpointDir, tokenizer, sourceRevision, interop.ModelBuildOptions{})
		if err != nil {
			return nil, nil, nil, fmt.Errorf("load checkpoint: %w", err)
		}
		source, err := data.NewJSONLSource(opts.datasetPath)
		if err != nil {
			_ = loaded.Model.Close()
			return nil, nil, nil, err
		}
		// Batas record eksplisit: dataset dimaterialkan sesuai kontrak
		// NewSourceDataset yang berbatas memori.
		dataset, err := data.NewSourceDataset(ctx, source, 1<<20)
		_ = source.Close()
		if err != nil {
			_ = loaded.Model.Close()
			return nil, nil, nil, err
		}
		cleanup := func() { _ = dataset.Close() }
		fail := func(err error) (*training.LoadedModelRecipe, *interop.LoadedCheckpointModel, func(), error) {
			cleanup()
			_ = loaded.Model.Close()
			return nil, nil, nil, err
		}
		sampler, err := data.NewSequentialSampler(dataset.Len())
		if err != nil {
			return fail(err)
		}
		batcher, err := data.NewBatcher(int64(opts.batchSize), data.KeepLast, collate.Collate)
		if err != nil {
			return fail(err)
		}
		loader, err := data.NewDataLoader(batcher, dataset, sampler, 1, 0)
		if err != nil {
			return fail(err)
		}
		cfg := training.DefaultRecipeConfig()
		cfg.Epochs = epochs
		cfg.Seed = seed
		cfg.LearningRate = opts.learningRate
		cfg.Optimizer = "adam"
		cfg.Scheduler = "exponential"
		cfg.Gamma = 0.9
		cfg.GradientAccumulationSteps = opts.accumSteps
		cfg.GradientClipNorm = 1.0
		recipe, err := training.NewLoadedModelRecipe(cfg, loaded.Model, tokenizer, loader, sampler, identity, nil)
		if err != nil {
			return fail(err)
		}
		return recipe, loaded, cleanup, nil
	}

	recipe, loaded, cleanupDataset, err := buildRecipe(opts.epochs, opts.seed)
	if err != nil {
		return err
	}
	fmt.Fprintf(stdout, "model architecture=%s parameters=%d vocab=%d dtype=%s revision=%s\n",
		loaded.Summary.Architecture, loaded.Summary.ParameterCount, loaded.Summary.VocabularySize, loaded.Summary.DType, sourceRevision)
	result, err := recipe.Train(ctx)
	if err != nil {
		_ = recipe.Close()
		cleanupDataset()
		_ = loaded.Model.Close()
		return fmt.Errorf("train: %w", err)
	}
	for _, epochResult := range result.EpochResults {
		fmt.Fprintf(stdout, "epoch %d loss=%g\n", epochResult.Epoch, epochResult.Loss)
	}
	if err := recipe.Checkpoint(opts.outPath); err != nil {
		_ = recipe.Close()
		cleanupDataset()
		_ = loaded.Model.Close()
		return fmt.Errorf("checkpoint: %w", err)
	}
	fmt.Fprintf(stdout, "checkpoint saved path=%s\n", opts.outPath)
	_ = recipe.Close()
	cleanupDataset()
	_ = loaded.Model.Close()

	reloadedRecipe, reloaded, cleanupReloaded, err := buildRecipe(opts.epochs, opts.seed)
	if err != nil {
		return err
	}
	defer func() {
		_ = reloadedRecipe.Close()
		cleanupReloaded()
		_ = reloaded.Model.Close()
	}()
	if err := reloadedRecipe.Restore(opts.outPath); err != nil {
		return fmt.Errorf("restore: %w", err)
	}
	evalResult, err := reloadedRecipe.Evaluate(ctx)
	if err != nil {
		return fmt.Errorf("evaluate after reload: %w", err)
	}
	fmt.Fprintf(stdout, "reloaded=true eval_loss=%g\n", evalResult.Loss)
	continuation, err := greedyContinue(ctx, reloaded.Model, tokenizer, tmpl, firstInstruction, firstInput, eosToken)
	if err != nil {
		return fmt.Errorf("inference after reload: %w", err)
	}
	fmt.Fprintf(stdout, "inference continuation=%s\n", strconv.Quote(continuation))
	return nil
}

func loadPlan(checkpointDir string) (*interop.HuggingFacePlan, error) {
	config, err := interop.ReadHuggingFaceConfigFile(filepath.Join(checkpointDir, "config.json"), interop.DefaultHuggingFaceLimits())
	if err != nil {
		return nil, fmt.Errorf("read config: %w", err)
	}
	var generation *interop.HuggingFaceGenerationMetadata
	generationPath := filepath.Join(checkpointDir, "generation_config.json")
	if _, err := os.Stat(generationPath); err == nil {
		generation, err = interop.ReadHuggingFaceGenerationFile(generationPath, interop.DefaultHuggingFaceLimits())
		if err != nil {
			return nil, fmt.Errorf("read generation config: %w", err)
		}
	}
	plan, err := interop.ResolveHuggingFacePlan(config, generation)
	if err != nil {
		return nil, fmt.Errorf("resolve plan: %w", err)
	}
	return plan, nil
}

// firstRecordFields membaca record pertama dataset JSONL untuk prompt
// inference setelah reload.
func firstRecordFields(ctx context.Context, datasetPath string) (string, string, error) {
	source, err := data.NewJSONLSource(datasetPath)
	if err != nil {
		return "", "", fmt.Errorf("open dataset: %w", err)
	}
	defer func() { _ = source.Close() }()
	sample, err := source.Next(ctx)
	if err != nil {
		return "", "", fmt.Errorf("read first dataset record: %w", err)
	}
	instructionValue, _ := sample.Value("instruction")
	instruction, ok := instructionValue.(string)
	if !ok || instruction == "" {
		return "", "", fmt.Errorf("%w: first dataset record has no string instruction", errs.ErrInvalidArgument)
	}
	input := ""
	if inputValue, present := sample.Value("input"); present && inputValue != nil {
		inputText, ok := inputValue.(string)
		if !ok {
			return "", "", fmt.Errorf("%w: first dataset record input is not string", errs.ErrInvalidArgument)
		}
		input = inputText
	}
	return instruction, input, nil
}

func greedyContinue(ctx context.Context, model *transformer.DecoderOnlyModel, tokenizer data.Tokenizer, tmpl data.ChatTemplate, instruction, input, eosToken string) (string, error) {
	userContent := instruction
	if input != "" {
		userContent += "\n" + input
	}
	promptText, err := tmpl.Render([]data.ChatMessage{{Role: "user", Content: userContent}})
	if err != nil {
		return "", err
	}
	enc, err := tokenizer.Encode(ctx, promptText)
	if err != nil {
		return "", err
	}
	ids := append([]int64(nil), enc.IDs()...)
	eosID, hasEOS := tokenizer.SpecialTokens()[eosToken]
	generated := make([]int64, 0, 8)
	tape := autograd.NewTape()
	defer tape.Close()
	if err := nn.RegisterOperations(tape); err != nil {
		return "", err
	}
	for step := 0; step < 8; step++ {
		nnCtx, err := nn.NewContext(tape)
		if err != nil {
			return "", err
		}
		inputTensor, err := tensor.From[int64](ids, 1, int64(len(ids)))
		if err != nil {
			return "", err
		}
		inputVar, err := tape.NewVariable(inputTensor, false)
		_ = inputTensor.Close()
		if err != nil {
			return "", err
		}
		logitsVar, err := model.Forward(nnCtx, inputVar, nil)
		if err != nil {
			return "", err
		}
		logitsTensor, err := logitsVar.Value()
		if err != nil {
			return "", err
		}
		metadata, err := logitsTensor.Metadata()
		if err != nil {
			_ = logitsTensor.Close()
			return "", err
		}
		dims := metadata.Shape().Dims()
		values, err := tensor.Read[float32](logitsTensor)
		_ = logitsTensor.Close()
		if err != nil {
			return "", err
		}
		if len(dims) != 3 || len(values) == 0 {
			return "", fmt.Errorf("%w: unexpected logits shape %v", errs.ErrInvalidState, dims)
		}
		vocab := int(dims[2])
		lastRow := values[len(values)-vocab:]
		best := int64(0)
		for i, v := range lastRow {
			if v > lastRow[best] {
				best = int64(i)
			}
		}
		generated = append(generated, best)
		ids = append(ids, best)
		if hasEOS && best == eosID {
			break
		}
	}
	decoded, err := tokenizer.Decode(ctx, generated)
	if err != nil {
		return "", err
	}
	return decoded, nil
}
