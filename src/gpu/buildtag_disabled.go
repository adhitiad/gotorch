//go:build !gotorch_gpu

package gpu

// buildTagEnabled is the compile-time half of the opt-in. It is false in every
// default build and is never derived from an environment variable.
const buildTagEnabled = false
