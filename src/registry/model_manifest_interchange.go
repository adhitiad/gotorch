package registry

import (
	"fmt"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// hasInterchangeFields melaporkan apakah manifest membawa field yang
// hanya ada pada skema v2. Manifest v1 dengan field semacam itu ditolak
// eksplisit oleh Validate agar makna versi tidak ambigu.
func (m *ModelManifest) hasInterchangeFields() bool {
	return len(m.TensorSchemas) > 0 || len(m.OperatorRequirements) > 0 || m.Conversion != nil ||
		m.Tokenizer.VocabularyDigest != "" || m.Tokenizer.VocabularySize != 0 || len(m.Tokenizer.SpecialTokens) > 0
}

// validateInterchangeFields memeriksa field interchange skema v2:
// skema tensor (nama unik, shape ber-rank dan berdimensi berbatas,
// jumlah elemen bebas overflow), persyaratan operator (pasangan
// domain+nama unik), dan laporan konversi produser.
func (m *ModelManifest) validateInterchangeFields() error {
	if len(m.TensorSchemas) > MaxTensorSchemas {
		return fmt.Errorf("%w: tensor schema limit %d exceeded", errs.ErrResourceExhausted, MaxTensorSchemas)
	}
	seenTensor := map[string]struct{}{}
	for _, schema := range m.TensorSchemas {
		if err := schema.Validate(); err != nil {
			return err
		}
		if _, ok := seenTensor[schema.Name]; ok {
			return fmt.Errorf("%w: duplicate tensor schema name %q", errs.ErrInvalidArgument, schema.Name)
		}
		seenTensor[schema.Name] = struct{}{}
	}
	if len(m.OperatorRequirements) > MaxOperatorRequirements {
		return fmt.Errorf("%w: operator requirement limit %d exceeded", errs.ErrResourceExhausted, MaxOperatorRequirements)
	}
	seenOperator := map[string]struct{}{}
	for _, requirement := range m.OperatorRequirements {
		if err := requirement.Validate(); err != nil {
			return err
		}
		key := requirement.Domain + "\x00" + requirement.Name
		if _, ok := seenOperator[key]; ok {
			return fmt.Errorf("%w: duplicate operator requirement %q in domain %q", errs.ErrInvalidArgument, requirement.Name, requirement.Domain)
		}
		seenOperator[key] = struct{}{}
	}
	return m.Conversion.Validate()
}

// Validate memeriksa satu skema tensor: nama dan dtype token berbatas,
// layout dalam himpunan tertutup, rank berbatas, dimensi non-negatif,
// dan jumlah elemen bebas overflow int64 (dimensi nol menghasilkan
// tensor kosong yang sah secara struktural).
func (s ManifestTensorSchema) Validate() error {
	if err := validateSlug(s.Name, MaxNameBytes, "tensor schema name"); err != nil {
		return err
	}
	if err := validateSlug(s.DType, MaxFormatBytes, "tensor schema dtype"); err != nil {
		return err
	}
	switch s.Layout {
	case "", "contiguous", "strided":
	default:
		return fmt.Errorf("%w: tensor schema %q layout %q is unknown", errs.ErrInvalidArgument, s.Name, s.Layout)
	}
	if len(s.Shape) > MaxTensorRank {
		return fmt.Errorf("%w: tensor schema %q rank %d exceeds %d", errs.ErrResourceExhausted, s.Name, len(s.Shape), MaxTensorRank)
	}
	numel := int64(1)
	for _, dim := range s.Shape {
		if dim < 0 {
			return fmt.Errorf("%w: tensor schema %q has a negative dimension", errs.ErrInvalidArgument, s.Name)
		}
		if dim > MaxTensorSchemaDimension {
			return fmt.Errorf("%w: tensor schema %q dimension %d exceeds %d", errs.ErrInvalidArgument, s.Name, dim, MaxTensorSchemaDimension)
		}
		if dim > 0 && numel > (1<<63-1)/dim {
			return fmt.Errorf("%w: tensor schema %q element count overflows int64", errs.ErrInvalidArgument, s.Name)
		}
		numel *= dim
	}
	return nil
}

// Validate memeriksa satu persyaratan operator: nama token berbatas,
// domain opsional token berbatas, dan opset non-negatif.
func (r ManifestOperatorRequirement) Validate() error {
	if err := validateSlug(r.Name, MaxNameBytes, "operator requirement name"); err != nil {
		return err
	}
	if r.Domain != "" {
		if err := validateSlug(r.Domain, MaxFormatBytes, "operator requirement domain"); err != nil {
			return err
		}
	}
	if r.Opset < 0 {
		return fmt.Errorf("%w: operator requirement %q opset must not be negative", errs.ErrInvalidArgument, r.Name)
	}
	return nil
}

// Validate memeriksa laporan konversi: alat dan format sumber/target
// wajib terisi bila laporan ada, dan kedua daftar teks terurut unik
// agar laporan yang sama selalu dibandingkan secara deterministik.
// Nil receiver (tidak ada laporan) selalu valid.
func (c *ManifestConversionReport) Validate() error {
	if c == nil {
		return nil
	}
	if strings.TrimSpace(c.Tool) == "" || c.Tool != strings.TrimSpace(c.Tool) || len(c.Tool) > MaxPublisherBytes {
		return fmt.Errorf("%w: conversion tool must be trimmed text of at most %d bytes", errs.ErrInvalidArgument, MaxPublisherBytes)
	}
	if err := validateSlug(c.SourceFormat, MaxFormatBytes, "conversion source format"); err != nil {
		return err
	}
	if err := validateSlug(c.TargetFormat, MaxFormatBytes, "conversion target format"); err != nil {
		return err
	}
	if err := validateSortedUniqueConversionList(c.DroppedFields, MaxConversionDropped, MaxFormatBytes, "dropped field"); err != nil {
		return err
	}
	return validateSortedUniqueConversionList(c.Warnings, MaxConversionWarnings, 256, "conversion warning")
}

func validateSortedUniqueConversionList(values []string, maxItems, maxBytes int, label string) error {
	if len(values) > maxItems {
		return fmt.Errorf("%w: %s limit %d exceeded", errs.ErrResourceExhausted, label, maxItems)
	}
	for i, value := range values {
		if strings.TrimSpace(value) == "" || value != strings.TrimSpace(value) || len(value) > maxBytes {
			return fmt.Errorf("%w: %s must be trimmed text of at most %d bytes", errs.ErrInvalidArgument, label, maxBytes)
		}
		if i > 0 && values[i-1] >= value {
			return fmt.Errorf("%w: %s list must be sorted ascending and unique", errs.ErrInvalidArgument, label)
		}
	}
	return nil
}
