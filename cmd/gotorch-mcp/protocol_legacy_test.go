package main

import (
	"encoding/json"
	"strings"
	"testing"
)

// Jalur legacy diuji terpisah dari jalur modern. Server hanya mengklaim
// 2025-03-26; versi lain dinegosiasikan turun ke versi itu, bukan di-echo.
func TestLegacyInitializeNegotiatesOnlySupportedVersion(t *testing.T) {
	server := NewServer(testCatalog(t))
	for _, requested := range []string{"2025-03-26", "2025-01-01", "1900-01-01", "2026-07-28"} {
		request := `{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"` + requested + `"}}`
		resp := callRPC(t, server, request)
		if resp.Error != nil {
			t.Fatalf("requested %s: error=%+v", requested, resp.Error)
		}
		var result struct {
			ProtocolVersion string `json:"protocolVersion"`
			ResultType      string `json:"resultType"`
		}
		if err := json.Unmarshal(resp.Result, &result); err != nil {
			t.Fatal(err)
		}
		if result.ProtocolVersion != legacyProtocol {
			t.Fatalf("requested %s: protocolVersion=%q want %q", requested, result.ProtocolVersion, legacyProtocol)
		}
		if result.ResultType != "" {
			t.Fatalf("requested %s: legacy result must not carry resultType", requested)
		}
	}
}

func TestLegacyInitializeRejectsMissingVersion(t *testing.T) {
	server := NewServer(testCatalog(t))
	for _, params := range []string{`{}`, `{"protocolVersion":5}`, `null`} {
		request := `{"jsonrpc":"2.0","id":2,"method":"initialize","params":` + params + `}`
		resp := callRPC(t, server, request)
		if resp.Error == nil || resp.Error.Code != codeInvalidParams {
			t.Fatalf("params %s: resp=%+v want %d", params, resp, codeInvalidParams)
		}
	}
}

func TestLegacyPathHasNoModernFields(t *testing.T) {
	server := NewServer(testCatalog(t))
	list := callRPC(t, server, `{"jsonrpc":"2.0","id":3,"method":"tools/list"}`)
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(list.Result, &raw); err != nil {
		t.Fatal(err)
	}
	for _, field := range []string{"resultType", "ttlMs", "cacheScope", "_meta"} {
		if _, ok := raw[field]; ok {
			t.Fatalf("legacy tools/list must not carry %s: %s", field, list.Result)
		}
	}
	if !strings.Contains(string(list.Result), `"tools"`) {
		t.Fatalf("legacy tools/list result=%s", list.Result)
	}

	ping := callRPC(t, server, `{"jsonrpc":"2.0","id":4,"method":"ping"}`)
	if ping.Error != nil {
		t.Fatalf("legacy ping error=%+v", ping.Error)
	}

	call := callRPC(t, server, `{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"get_package_docs","arguments":{"name":"storage","language":"en"}}}`)
	if call.Error != nil || !strings.Contains(string(call.Result), "Hello storage docs") {
		t.Fatalf("legacy tools/call result=%s error=%+v", call.Result, call.Error)
	}

	// Probe stdio modern tanpa _meta harus jatuh ke jalur legacy yang tidak
	// mengenal server/discover, sehingga klien tahu server ini legacy-capable.
	probe := callRPC(t, server, `{"jsonrpc":"2.0","id":7,"method":"server/discover"}`)
	if probe.Error == nil || probe.Error.Code != codeMethodNotFound {
		t.Fatalf("discover without _meta resp=%+v want %d", probe, codeMethodNotFound)
	}

	unknown := callRPCReply(t, server, `{"jsonrpc":"2.0","id":5,"method":"resources/list"}`)
	parsed := parseRPCReply(t, unknown)
	// T45.2 menyelaraskan status method tak dikenal dengan transport: 404.
	if unknown.status != 404 {
		t.Fatalf("legacy unknown method status=%d want 404", unknown.status)
	}
	if parsed.Error == nil || parsed.Error.Code != codeMethodNotFound {
		t.Fatalf("legacy unknown method resp=%+v want %d", parsed, codeMethodNotFound)
	}
}
