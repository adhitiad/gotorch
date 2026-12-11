package gpu

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/errs"
)

func (t *Transferer) resourceError(operation string, request accelerator.TransferRequest, cause error) error {
	err := accelerator.NewOperationError(
		accelerator.ErrorClassResourceExhausted,
		BackendName,
		request.Destination.Placement.Device,
		operation,
		cause,
	)
	if err != nil {
		return err
	}
	return err
}

func copyChecked(ctx context.Context, dst, src []byte) error {
	if len(dst) != len(src) {
		return fmt.Errorf("%w: copy length mismatch", errs.ErrInvalidState)
	}
	for offset := 0; offset < len(src); {
		if err := ctx.Err(); err != nil {
			return err
		}
		end := offset + copyChunkBytes
		if end > len(src) {
			end = len(src)
		}
		copy(dst[offset:end], src[offset:end])
		offset = end
	}
	return nil
}
