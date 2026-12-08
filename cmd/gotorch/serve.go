package main

import (
	"errors"

	"github.com/adhitiad/gotorch/src/cli"
)

func runServe(_ []string) (any, cli.ErrorCode, error) {
	return nil, cli.CodeInvalidArgument, errors.New("serve is provided as app composition (app/serving); no standalone model-serving CLI workflow is provided")
}
