//go:build !windows && !linux

package platform

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

func detectResources(string) (ResourceSnapshot, error) {
	return ResourceSnapshot{}, fmt.Errorf("%w: resource detection not implemented for this OS", errs.ErrUnsupportedBackend)
}
