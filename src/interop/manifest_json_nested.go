package interop

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

func (r *manifestReader) withRaw(raw json.RawMessage, what string, read func(*manifestReader) error) error {
	nested, err := newManifestReader(raw, r.limits)
	if err != nil {
		return fmt.Errorf("manifest %s: %w", what, err)
	}
	return read(nested)
}

func (r *manifestReader) readFieldObject(raw json.RawMessage, what string, allowed, required []string, assign func(string, json.RawMessage) error) error {
	allowedSet := make(map[string]struct{}, len(allowed))
	for _, field := range allowed {
		allowedSet[field] = struct{}{}
	}
	seen := make(map[string]struct{}, len(allowed))
	fields := 0
	return r.withRaw(raw, what, func(n *manifestReader) error {
		if err := n.startObject(what); err != nil {
			return err
		}
		for n.more() {
			key, err := n.key(allowedSet, seen, &fields, what)
			if err != nil {
				return err
			}
			value, err := n.raw(key)
			if err != nil {
				return err
			}
			if err := assign(key, value); err != nil {
				return err
			}
		}
		if err := n.endObject(what); err != nil {
			return err
		}
		if err := requireJSONEOF(n.dec); err != nil {
			return err
		}
		for _, field := range required {
			if _, ok := seen[field]; !ok {
				return fmt.Errorf("%w: manifest %s field %q is required", errs.ErrInvalidSerialization, what, field)
			}
		}
		return nil
	})
}

func (r *manifestReader) arrayLimit(max int) int {
	if r.limits.MaxArrayItems < max {
		return r.limits.MaxArrayItems
	}
	return max
}

func (r *manifestReader) readStringArray(raw json.RawMessage, what string, max int) ([]string, error) {
	max = r.arrayLimit(max)
	var result []string
	err := r.withRaw(raw, what, func(n *manifestReader) error {
		if err := n.startArray(what); err != nil {
			return err
		}
		count := 0
		for n.more() {
			count++
			if count > max {
				return resourceCountLimit("manifest_"+strings.ReplaceAll(what, " ", "_")+"_items", count, max)
			}
			value, err := n.raw(what + " item")
			if err != nil {
				return err
			}
			item, err := n.stringValue(value, what+" item")
			if err != nil {
				return err
			}
			result = append(result, item)
		}
		return n.endArray(what)
	})
	return result, err
}

func (r *manifestReader) readObjectArray(raw json.RawMessage, what string, max int, allowed, required []string, appendEntry func(any), assign func(*manifestReader, string, json.RawMessage, any) error, target any) error {
	max = r.arrayLimit(max)
	return r.withRaw(raw, what, func(n *manifestReader) error {
		if err := n.startArray(what); err != nil {
			return err
		}
		count := 0
		for n.more() {
			count++
			if count > max {
				return resourceCountLimit("manifest_"+strings.ReplaceAll(what, " ", "_"), count, max)
			}
			value, err := n.raw(what + " entry")
			if err != nil {
				return err
			}
			appendEntry(target)
			if err := n.readFieldObject(value, what, allowed, required, func(key string, field json.RawMessage) error {
				return assign(n, key, field, target)
			}); err != nil {
				return err
			}
		}
		return n.endArray(what)
	})
}

func (r *manifestReader) formatValue(raw json.RawMessage, field string) (Format, error) {
	value, err := r.stringValue(raw, field)
	if err != nil {
		return "", err
	}
	format := Format(value)
	if err := format.Validate(); err != nil {
		return "", fmt.Errorf("manifest %s: %w", field, err)
	}
	return format, nil
}

func (r *manifestReader) readConfig(raw json.RawMessage) (ManifestConfigArtifact, error) {
	var result ManifestConfigArtifact
	err := r.readFieldObject(raw, "config", []string{"format", "version"}, []string{"format", "version"}, func(key string, value json.RawMessage) error {
		switch key {
		case "format":
			format, err := r.formatValue(value, key)
			result.Format = format
			return err
		case "version":
			version, err := r.uint32Value(value, key)
			result.Version = version
			return err
		}
		return nil
	})
	return result, err
}

func (r *manifestReader) readTokenizer(raw json.RawMessage) (ManifestTokenizerArtifact, error) {
	var result ManifestTokenizerArtifact
	err := r.readFieldObject(raw, "tokenizer", []string{"format", "assets", "vocabulary_digest"}, []string{"format", "assets"}, func(key string, value json.RawMessage) error {
		switch key {
		case "format":
			format, err := r.formatValue(value, key)
			result.Format = format
			return err
		case "assets":
			assets, err := r.readStringArray(value, "asset", r.limits.MaxAssets)
			result.Assets = assets
			return err
		case "vocabulary_digest":
			digest, err := r.stringValue(value, key)
			result.VocabularyDigest = digest
			return err
		}
		return nil
	})
	return result, err
}

func (r *manifestReader) readWeights(raw json.RawMessage) (ManifestWeightsArtifact, error) {
	var result ManifestWeightsArtifact
	err := r.readFieldObject(raw, "weights", []string{"format", "layout", "index_version"}, []string{"format", "layout"}, func(key string, value json.RawMessage) error {
		switch key {
		case "format":
			format, err := r.formatValue(value, key)
			result.Format = format
			return err
		case "layout":
			layout, err := r.enumValue(value, key, manifestLayoutValues)
			result.Layout = ManifestLayout(layout)
			return err
		case "index_version":
			version, err := r.uint32Value(value, key)
			result.IndexVersion = version
			return err
		}
		return nil
	})
	return result, err
}

func (r *manifestReader) readDTypes(raw json.RawMessage) ([]ManifestDTypeEntry, error) {
	result := make([]ManifestDTypeEntry, 0)
	err := r.readObjectArray(raw, "dtypes", r.limits.MaxDTypes, []string{"format", "name"}, []string{"format", "name"},
		func(target any) {
			entries := target.(*[]ManifestDTypeEntry)
			*entries = append(*entries, ManifestDTypeEntry{})
		},
		func(n *manifestReader, key string, value json.RawMessage, target any) error {
			entries := target.(*[]ManifestDTypeEntry)
			entry := &(*entries)[len(*entries)-1]
			switch key {
			case "format":
				format, err := n.formatValue(value, key)
				entry.Format = format
				return err
			case "name":
				name, err := n.stringValue(value, key)
				entry.Name = name
				return err
			}
			return nil
		}, &result)
	return result, err
}

func (r *manifestReader) readOperations(raw json.RawMessage) ([]ManifestOperation, error) {
	result := make([]ManifestOperation, 0)
	err := r.readObjectArray(raw, "operations", r.limits.MaxOperations, []string{"name", "opset"}, []string{"name", "opset"},
		func(target any) {
			entries := target.(*[]ManifestOperation)
			*entries = append(*entries, ManifestOperation{})
		},
		func(n *manifestReader, key string, value json.RawMessage, target any) error {
			entries := target.(*[]ManifestOperation)
			entry := &(*entries)[len(*entries)-1]
			switch key {
			case "name":
				name, err := n.stringValue(value, key)
				entry.Name = name
				return err
			case "opset":
				opset, err := n.int64Value(value, key)
				entry.Opset = opset
				return err
			}
			return nil
		}, &result)
	return result, err
}

func (r *manifestReader) readParity(raw json.RawMessage) (ManifestParity, error) {
	var result ManifestParity
	err := r.readFieldObject(raw, "parity", []string{"config", "tokenizer", "weights", "dtype", "inference"},
		[]string{"config", "tokenizer", "weights", "dtype", "inference"}, func(key string, value json.RawMessage) error {
			flag, err := r.boolValue(value, key)
			if err != nil {
				return err
			}
			switch key {
			case "config":
				result.Config = flag
			case "tokenizer":
				result.Tokenizer = flag
			case "weights":
				result.Weights = flag
			case "dtype":
				result.DType = flag
			case "inference":
				result.Inference = flag
			}
			return nil
		})
	return result, err
}

func (r *manifestReader) readFixtures(raw json.RawMessage) ([]ManifestFixture, error) {
	result := make([]ManifestFixture, 0)
	err := r.readObjectArray(raw, "fixtures", r.limits.MaxFixtures, []string{"dimension", "path", "digest"},
		[]string{"dimension", "path", "digest"},
		func(target any) {
			entries := target.(*[]ManifestFixture)
			*entries = append(*entries, ManifestFixture{})
		},
		func(n *manifestReader, key string, value json.RawMessage, target any) error {
			entries := target.(*[]ManifestFixture)
			entry := &(*entries)[len(*entries)-1]
			switch key {
			case "dimension":
				dimension, err := n.enumValue(value, key, manifestDimensionValues)
				entry.Dimension = ManifestDimension(dimension)
				return err
			case "path":
				path, err := n.stringValue(value, key)
				entry.Path = path
				return err
			case "digest":
				digest, err := n.stringValue(value, key)
				entry.Digest = digest
				return err
			}
			return nil
		}, &result)
	return result, err
}
