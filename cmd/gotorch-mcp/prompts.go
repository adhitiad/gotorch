package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
)

// PromptArgument describes one argument of a curated prompt.
type PromptArgument struct {
	Name        string `json:"name"`
	Description string `json:"description,omitempty"`
	Required    bool   `json:"required,omitempty"`
}

// Prompt is one curated, version-controlled prompt definition.
// Only prompts in promptRegistry are exposed via prompts/list and prompts/get.
type Prompt struct {
	Name        string           `json:"name"`
	Description string           `json:"description"`
	Arguments   []PromptArgument `json:"arguments,omitempty"`
}

// promptRegistry is the curated, version-controlled set of prompts.
// It is intentionally small and maintained by hand; it does not scan the
// repository, so arbitrary repository content is never exposed as a prompt.
var promptRegistry = []Prompt{
	{
		Name:        "package-orientation",
		Description: "Orient an agent to a GoTorch package: purpose, import path, languages, status, and how to read its usage docs.",
		Arguments: []PromptArgument{
			{Name: "name", Description: "Package or executable name to orient to", Required: true},
			{Name: "language", Description: "Documentation language (en, id, jp, zh; default en)", Required: false},
		},
	},
	{
		Name:        "contributor-onboarding",
		Description: "Onboard a contributor to GoTorch: repo layout, canonical task checklist, coding rules, and verification commands.",
		Arguments: []PromptArgument{
			{Name: "area", Description: "Focus area (core, mcp, docs, ci); default covers all", Required: false},
		},
	},
	{
		Name:        "reproducible-benchmark-planning",
		Description: "Plan a reproducible GoTorch benchmark: what to measure, how to record config, and how to avoid silent regressions.",
		Arguments: []PromptArgument{
			{Name: "benchmark", Description: "Benchmark name or operation to plan", Required: false},
			{Name: "target", Description: "Target platform (linux/amd64, linux/arm64, windows/amd64)", Required: false},
		},
	},
}

// promptsList returns the curated prompt list with argument schemas.
func promptsList() []map[string]any {
	list := make([]map[string]any, 0, len(promptRegistry))
	for _, p := range promptRegistry {
		args := make([]map[string]any, 0, len(p.Arguments))
		for _, a := range p.Arguments {
			args = append(args, map[string]any{
				"name":        a.Name,
				"description": a.Description,
				"required":    a.Required,
			})
		}
		list = append(list, map[string]any{
			"name":        p.Name,
			"description": p.Description,
			"arguments":   args,
		})
	}
	return list
}

// promptsGet renders one curated prompt with the given arguments.
// Unknown prompt or missing required argument produces an error result.
func promptsGet(rawParams json.RawMessage) map[string]any {
	var params struct {
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
		Meta      json.RawMessage `json:"_meta,omitempty"`
	}
	if err := strictUnmarshal(rawParams, &params); err != nil {
		return promptErrorResult("invalid prompts/get params: " + err.Error())
	}
	var args map[string]any
	if len(params.Arguments) > 0 {
		if err := json.Unmarshal(params.Arguments, &args); err != nil {
			return promptErrorResult("invalid prompts/get arguments: " + err.Error())
		}
	}
	text, ok, missingArg := promptsGetByName(params.Name, args)
	if !ok {
		if missingArg != "" {
			return promptErrorResult(fmt.Sprintf("missing required argument %q for prompt %q", missingArg, params.Name))
		}
		return promptErrorResult(fmt.Sprintf("unknown prompt %q", params.Name))
	}
	for _, p := range promptRegistry {
		if p.Name == params.Name {
			return promptTextResult(p.Description, text)
		}
	}
	return promptErrorResult(fmt.Sprintf("unknown prompt %q", params.Name))
}

// promptsGetByName renders the prompt text and reports whether the prompt
// exists and its required arguments are present. missingArg is non-empty when
// the prompt exists but a required argument is absent.
func promptsGetByName(name string, args map[string]any) (string, bool, string) {
	for _, p := range promptRegistry {
		if p.Name != name {
			continue
		}
		for _, a := range p.Arguments {
			if a.Required {
				if _, present := args[a.Name]; !present {
					return "", false, a.Name
				}
			}
		}
		return renderPrompt(p, args), true, ""
	}
	return "", false, ""
}

// promptTextResult returns a successful prompts/get result in MCP message form.
func promptTextResult(description, text string) map[string]any {
	return map[string]any{
		"description": description,
		"messages": []map[string]any{
			{"role": "user", "content": map[string]any{"type": "text", "text": text}},
		},
	}
}

// promptErrorResult returns an error result consistent with tool errors.
func promptErrorResult(text string) map[string]any {
	return map[string]any{
		"isError": true,
		"content": []map[string]any{{"type": "text", "text": text}},
	}
}

// renderPrompt builds the rendered text for a curated prompt.
func renderPrompt(p Prompt, args map[string]any) string {
	var b strings.Builder
	b.WriteString("# " + p.Name + "\n\n")
	b.WriteString(p.Description + "\n\n")
	switch p.Name {
	case "package-orientation":
		renderPackageOrientation(&b, args)
	case "contributor-onboarding":
		renderContributorOnboarding(&b, args)
	case "reproducible-benchmark-planning":
		renderReproducibleBenchmarkPlanning(&b, args)
	}
	return b.String()
}

func strArg(args map[string]any, key, def string) string {
	if v, ok := args[key]; ok {
		if s, ok := v.(string); ok {
			return s
		}
	}
	return def
}

func renderPackageOrientation(b *strings.Builder, args map[string]any) {
	name := strArg(args, "name", "")
	lang := strArg(args, "language", "en")
	b.WriteString("## Package orientation\n\n")
	if name == "" {
		b.WriteString("Provide a package or executable `name` to orient to (e.g. `storage`, `workflow`, `gotorch`).\n\n")
		return
	}
	b.WriteString(fmt.Sprintf("Package: `%s`\n", name))
	b.WriteString(fmt.Sprintf("Language: %s\n\n", lang))
	b.WriteString("Use `get_package_docs` with this name and language to read the full usage page.\n")
	b.WriteString("Use `list_packages` to see every documented package and its import path, languages, and status.\n\n")
	b.WriteString("Read-only: this prompt only suggests tool calls; it never mutates the repository.\n")
}

func renderContributorOnboarding(b *strings.Builder, args map[string]any) {
	area := strArg(args, "area", "all")
	b.WriteString("## Contributor onboarding\n\n")
	b.WriteString("GoTorch is a Go-native deep-learning framework. Canonical work is tracked in:\n")
	b.WriteString("- `docs/internal/planning/TASK.md` — phase checklist P0–P28\n")
	b.WriteString("- `docs/internal/planning/TASK_45.md` — this MCP modernization workstream\n\n")
	b.WriteString(fmt.Sprintf("Focus area: %s\n\n", area))
	b.WriteString("Engineering rules (binding, read before implementing):\n")
	b.WriteString("- `.agent/rules/*.md` — mandatory engineering rules\n")
	b.WriteString("- Keep source files under 395 lines where practical\n")
	b.WriteString("- Every tensor-returning API must declare its ownership class explicitly\n\n")
	b.WriteString("Verification: `gofmt -w .`, `go test ./...`, `go vet ./...`, `CC=gcc go test -race ./...`\n\n")
	b.WriteString("Read-only: this prompt only guides contribution; it never mutates the repository.\n")
}

func renderReproducibleBenchmarkPlanning(b *strings.Builder, args map[string]any) {
	benchmark := strArg(args, "benchmark", "")
	target := strArg(args, "target", "linux/amd64")
	b.WriteString("## Reproducible benchmark planning\n\n")
	if benchmark != "" {
		b.WriteString(fmt.Sprintf("Benchmark: %s\n", benchmark))
	}
	b.WriteString(fmt.Sprintf("Target platform: %s\n\n", target))
	b.WriteString("Plan:\n")
	b.WriteString("- Record Go version, OS, arch, CPU backend, and thread config\n")
	b.WriteString("- Run `go test -bench=. -benchmem ./...` before and after changes\n")
	b.WriteString("- Compare against Pure Go reference; optimized kernels must be differentially tested\n")
	b.WriteString("- Never silently mutate process-wide GOMAXPROCS\n\n")
	b.WriteString("Read-only: this prompt only plans measurement; it never mutates the repository.\n")
}

// strictUnmarshal decodes JSON while rejecting unknown fields, mirroring the
// strict tool-argument contract. It is used for prompts/get arguments.
func strictUnmarshal(data []byte, v any) error {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	return dec.Decode(v)
}
