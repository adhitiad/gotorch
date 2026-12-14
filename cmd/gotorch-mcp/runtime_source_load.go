// Package main — runtime_source_load.go memuat konfigurasi runtime tools dan
// registry model dari berkas operator untuk alat inspeksi MCP (TASK_46
// T46.1/T46.2). Pemuatan bersifat fail-closed: konfigurasi tidak aman, JSON
// tidak valid, atau registry tidak dapat dibaca mengembalikan error dan
// pemanggil tidak boleh mengekspos alat runtime.
package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"
	"time"

	"github.com/adhitiad/gotorch/src/registry"
)

// loadRuntimeTools membaca konfigurasi JSON runtime tools dan registry model
// opsional, lalu membangun policy dan sumber inspeksi.
func loadRuntimeTools(configPath, registryPath string) (*RuntimePolicy, RuntimeInspectionSource, error) {
	data, err := readBoundedRuntimeConfigFile(configPath)
	if err != nil {
		return nil, nil, err
	}
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.DisallowUnknownFields()
	var config RuntimeToolsConfig
	if err := decoder.Decode(&config); err != nil {
		return nil, nil, fmt.Errorf("decode runtime tools config: %w", err)
	}
	if err := decoder.Decode(&struct{}{}); !errors.Is(err, io.EOF) {
		return nil, nil, fmt.Errorf("runtime tools config has trailing JSON")
	}
	policy, err := NewRuntimePolicy(config)
	if err != nil {
		return nil, nil, err
	}
	var reg *registry.Registry
	if registryPath != "" {
		reg, err = registry.ReadFile(registryPath, registry.DefaultLimits())
		if err != nil {
			return nil, nil, fmt.Errorf("read model registry: %w", err)
		}
	}
	source := &RegistryRuntimeSource{Policy: policy, Registry: reg, BackendsFn: defaultAdapterBackends}
	return policy, source, nil
}

func readBoundedRuntimeConfigFile(path string) ([]byte, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("read runtime tools config: %w", err)
	}
	defer file.Close()
	data, err := io.ReadAll(io.LimitReader(file, maxRuntimeConfigBytes+1))
	if err != nil {
		return nil, fmt.Errorf("read runtime tools config: %w", err)
	}
	if int64(len(data)) > maxRuntimeConfigBytes {
		return nil, fmt.Errorf("runtime tools config exceeds %d bytes", maxRuntimeConfigBytes)
	}
	return data, nil
}

// UnmarshalJSON menerima durasi sebagai string ("30s") maupun bilangan
// nanodetik agar berkas konfigurasi operator dapat ditulis secara manusiawi.
func (c *TimeoutConfig) UnmarshalJSON(data []byte) error {
	var raw struct {
		MCPRequestTimeout json.RawMessage `json:"mcp_request_timeout,omitempty"`
		InferenceTimeout  json.RawMessage `json:"inference_timeout,omitempty"`
	}
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&raw); err != nil {
		return err
	}
	mcpTimeout, err := parseFlexibleDuration(raw.MCPRequestTimeout)
	if err != nil {
		return fmt.Errorf("mcp_request_timeout: %w", err)
	}
	inferenceTimeout, err := parseFlexibleDuration(raw.InferenceTimeout)
	if err != nil {
		return fmt.Errorf("inference_timeout: %w", err)
	}
	c.MCPRequestTimeout = mcpTimeout
	c.InferenceTimeout = inferenceTimeout
	return nil
}

// UnmarshalJSON menerima durasi TTL sebagai string maupun bilangan nanodetik.
func (c *RetentionConfig) UnmarshalJSON(data []byte) error {
	var raw struct {
		TTL                json.RawMessage `json:"ttl,omitempty"`
		MaxRetainedResults int             `json:"max_retained_results,omitempty"`
	}
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&raw); err != nil {
		return err
	}
	ttl, err := parseFlexibleDuration(raw.TTL)
	if err != nil {
		return fmt.Errorf("ttl: %w", err)
	}
	c.TTL = ttl
	c.MaxRetainedResults = raw.MaxRetainedResults
	return nil
}

func parseFlexibleDuration(raw json.RawMessage) (time.Duration, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return 0, nil
	}
	if trimmed[0] == '"' {
		var text string
		if err := json.Unmarshal(trimmed, &text); err != nil {
			return 0, err
		}
		if strings.TrimSpace(text) == "" {
			return 0, nil
		}
		return time.ParseDuration(text)
	}
	var nanos int64
	if err := json.Unmarshal(trimmed, &nanos); err != nil {
		return 0, err
	}
	return time.Duration(nanos), nil
}
