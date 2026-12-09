package inference

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/interop"
)

// ApplyHuggingFacePlan memetakan plan Hugging Face tervalidasi ke konfigurasi
// runtime TextGenerator: sampling, stop token EOS, batas token baru, dan batas
// konteks dari max_position_embeddings/max_length.
//
// DoSample=false memaksa greedy decoding (Temperature 0). BOS dan PAD tidak
// diterapkan otomatis karena penambahan BOS adalah tanggung jawab tokenizer dan
// PAD tidak dipakai pada generation satu sequence.
func (g *TextGenerator) ApplyHuggingFacePlan(plan *interop.HuggingFacePlan) error {
	if g == nil {
		return fmt.Errorf("%w: text generator is nil", errs.ErrInvalidArgument)
	}
	if plan == nil {
		return fmt.Errorf("%w: Hugging Face plan is nil", errs.ErrInvalidArgument)
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	sampling := plan.SamplingConfig
	if !plan.DoSample {
		sampling.Temperature = 0
		sampling.TopK = 0
		sampling.TopP = 0
	}
	if err := sampling.Validate(); err != nil {
		return fmt.Errorf("hugging face sampling config: %w", err)
	}
	g.Sampling = sampling
	g.StopTokenIDs = append([]int64(nil), plan.EOS...)
	if plan.MaxNewTokens > 0 && (g.Limits.MaxNewTokens <= 0 || plan.MaxNewTokens < g.Limits.MaxNewTokens) {
		g.Limits.MaxNewTokens = plan.MaxNewTokens
	}
	total := plan.MaxPositionEmbeddings
	if plan.MaxLength > 0 && (total <= 0 || plan.MaxLength < total) {
		total = plan.MaxLength
	}
	if total > 0 {
		if g.Limits.MaxTotalTokens <= 0 || total < g.Limits.MaxTotalTokens {
			g.Limits.MaxTotalTokens = total
		}
		if g.Limits.MaxPromptTokens <= 0 || g.Limits.MaxPromptTokens > g.Limits.MaxTotalTokens {
			g.Limits.MaxPromptTokens = g.Limits.MaxTotalTokens
		}
	}
	if err := g.Limits.withDefaults().Validate(); err != nil {
		return err
	}
	return nil
}
