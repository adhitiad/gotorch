//go:build !gotorch_cabi

// Stub tanpa tag: ekspor C ABI GoTorch membutuhkan build tag gotorch_cabi
// (ADR-0024). Tanpa tag, command ini dibangun sebagai biner no-op sehingga
// `go build ./...` dan verifikasi inti tidak pernah membutuhkan toolchain C.
//
// Build ekspor nyata:
//
//	go build -tags gotorch_cabi -buildmode=c-shared -o gotorch_cabi ./cmd/gotorch-cabi
package main

func main() {}
