package main

import (
	"context"
	"fmt"
	"io"
	"strings"

	"github.com/adhitiad/gotorch/src/workflow"
)

// runWorkflow adalah contoh tool workflow T16.7: satu tool terdaftar
// (registry + policy allowlist), dijalankan sebagai node workflow, dengan
// event yang di-stream ke stdout. Semua lokal dan deterministik; tidak
// ada jaringan atau layanan eksternal.
func runWorkflow(out io.Writer) error {
	ctx := context.Background()

	registry := workflow.NewToolRegistry()
	err := registry.Register(workflow.Tool{
		Name: "uppercase", Version: "1.0.0",
		Description:          "Mengubah teks menjadi huruf besar (contoh lokal).",
		InputType:            "text",
		OutputType:           "text",
		RequiredCapabilities: []workflow.ToolCapability{"text:transform"},
		Idempotency:          workflow.IdempotencyRetrySafe,
		Handler: func(_ context.Context, call workflow.ToolCall) (any, error) {
			return strings.ToUpper(call.Input.(string)), nil
		},
	})
	if err != nil {
		return err
	}
	policy := workflow.ToolPolicy{
		TenantID:            "demo",
		AllowedTools:        []string{"uppercase"},
		AllowedCapabilities: []workflow.ToolCapability{"text:transform"},
	}
	def := &workflow.Definition{
		Name: "tool-workflow", Version: "1",
		Nodes: []workflow.Node{
			{
				ID: "shout", Kind: workflow.NodeTool, Version: "1", OutputType: "text",
				Handler: workflow.ToolHandler(registry, policy, "uppercase", "", ""),
			},
			{
				ID: "resp", Kind: workflow.NodeResponse, Version: "1", DependsOn: []string{"shout"}, InputType: "text",
				Handler: workflow.ResponseHandler,
			},
		},
	}

	inspection, err := def.Inspect()
	if err != nil {
		return err
	}
	if _, err := fmt.Fprintf(out, "stage=1 workflow=%s nodes=%d order=%s\n", def.Name, inspection.Nodes, strings.Join(inspection.Order, ",")); err != nil {
		return err
	}

	stream, err := workflow.NewEngine().Stream(ctx, def, "hello workflow", workflow.RunOptions{TenantID: "demo"}, 0)
	if err != nil {
		return err
	}
	for event := range stream.Events {
		if _, err := fmt.Fprintf(out, "event seq=%d node=%s kind=%s phase=%s category=%s reason=%s\n",
			event.Seq, event.NodeID, event.Kind, event.Phase, event.Category, event.Reason); err != nil {
			return err
		}
	}
	result := <-stream.Done
	if result.Err != nil {
		return result.Err
	}
	summary := result.Run.Inspect()
	if _, err := fmt.Fprintf(out, "stage=2 status=%s result=%s steps=%d\n", result.Run.Status, result.Run.Result, result.Run.StepsExecuted); err != nil {
		return err
	}
	_, err = fmt.Fprintf(out, "stage=3 events=%d terminal=%s category_terminal=%d\n",
		summary.TotalEvents, summary.TerminalReason, summary.EventsByCategory[workflow.EventCategoryTerminal])
	return err
}
