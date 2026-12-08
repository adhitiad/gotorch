package workflow_test

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/workflow"
)

func ExampleEngine_Run() {
	def := &workflow.Definition{
		Name:    "greet",
		Version: "1",
		Nodes: []workflow.Node{
			{
				ID: "up", Kind: workflow.NodeTransform, Version: "1", OutputType: "string",
				Handler: workflow.TransformFunc(func(in workflow.NodeInput) (any, error) {
					return in.WorkflowInput.(string) + "!", nil
				}),
			},
			{
				ID: "resp", Kind: workflow.NodeResponse, Version: "1",
				DependsOn: []string{"up"}, InputType: "string", Handler: workflow.ResponseHandler,
			},
		},
	}
	run, err := workflow.NewEngine().Run(context.Background(), def, "hello", workflow.RunOptions{})
	if err != nil {
		panic(err)
	}
	fmt.Println(run.Result)
	// Output: hello!
}
