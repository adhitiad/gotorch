package extension

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"

	"github.com/adhitiad/gotorch/src/errs"
)

// DescribeProcess meminta descriptor dari proses extension dan memvalidasinya.
// Tidak ada kode extension yang dimuat ke proses ini.
func DescribeProcess(ctx context.Context, runner ProcessRunner) (Descriptor, error) {
	if runner == nil {
		return Descriptor{}, fmt.Errorf("%w: nil process runner", errs.ErrInvalidArgument)
	}
	out, err := runner.Run(ctx, ProcessRequest{Op: "describe"})
	if err != nil {
		return Descriptor{}, err
	}
	var descriptor Descriptor
	if err := decodeProcessJSON(out, &descriptor); err != nil {
		return Descriptor{}, err
	}
	descriptor = descriptor.Clone()
	if err := descriptor.Validate(); err != nil {
		return Descriptor{}, err
	}
	return descriptor, nil
}

// ConformanceProcess meminta laporan konformance dari proses extension.
// Laporan divalidasi secara struktural; nilainya tetap merupakan klaim proses
// terpisah dan bukan bukti sandbox OS.
func ConformanceProcess(ctx context.Context, runner ProcessRunner) (ConformanceReport, error) {
	if runner == nil {
		return ConformanceReport{}, fmt.Errorf("%w: nil process runner", errs.ErrInvalidArgument)
	}
	out, err := runner.Run(ctx, ProcessRequest{Op: "conformance"})
	if err != nil {
		return ConformanceReport{}, err
	}
	var report ConformanceReport
	if err := decodeProcessJSON(out, &report); err != nil {
		return ConformanceReport{}, err
	}
	if err := report.Validate(); err != nil {
		return ConformanceReport{}, err
	}
	return report, nil
}

func decodeProcessJSON(data []byte, dst any) error {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(dst); err != nil {
		return fmt.Errorf("%w: invalid process JSON: %v", ErrProcessIsolation, err)
	}
	if err := dec.Decode(&struct{}{}); err != io.EOF {
		return fmt.Errorf("%w: process JSON has trailing data", ErrProcessIsolation)
	}
	return nil
}
