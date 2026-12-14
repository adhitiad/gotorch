package main

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"
)

func modernRequest(id, method, version, capabilities string) string {
	return fmt.Sprintf(
		`{"jsonrpc":"2.0","id":%s,"method":%q,"params":{"_meta":{"%s":%q,"%s":%s}}}`,
		id, method, metaProtocolVersionKey, version, metaClientCapabilitiesKey, capabilities,
	)
}

func TestModernDiscoverCapabilitiesMatchImplementation(t *testing.T) {
	server := NewServer(testCatalog(t))
	reply := callRPCReply(t, server, modernRequest(`"d1"`, "server/discover", modernProtocol, `{}`))
	if reply.status != 200 {
		t.Fatalf("discover status=%d want 200", reply.status)
	}
	parsed := parseRPCReply(t, reply)
	var result struct {
		ResultType        string                     `json:"resultType"`
		SupportedVersions []string                   `json:"supportedVersions"`
		Capabilities      map[string]json.RawMessage `json:"capabilities"`
		Instructions      string                     `json:"instructions"`
		TTLMs             *int                       `json:"ttlMs"`
		CacheScope        string                     `json:"cacheScope"`
		Meta              map[string]struct {
			Name    string `json:"name"`
			Version string `json:"version"`
		} `json:"_meta"`
	}
	if err := json.Unmarshal(parsed.Result, &result); err != nil {
		t.Fatal(err)
	}
	if result.ResultType != "complete" {
		t.Fatalf("resultType=%q want complete", result.ResultType)
	}
	if len(result.SupportedVersions) != 2 || result.SupportedVersions[0] != modernProtocol || result.SupportedVersions[1] != legacyProtocol {
		t.Fatalf("supportedVersions=%v want [%s %s]", result.SupportedVersions, modernProtocol, legacyProtocol)
	}
	if len(result.Capabilities) != 3 {
		t.Fatalf("capabilities=%v want tools, resources and prompts", result.Capabilities)
	}
	if _, ok := result.Capabilities["tools"]; !ok {
		t.Fatalf("capabilities=%v missing tools", result.Capabilities)
	}
	if _, ok := result.Capabilities["resources"]; !ok {
		t.Fatalf("capabilities=%v missing resources", result.Capabilities)
	}
	if _, ok := result.Capabilities["prompts"]; !ok {
		t.Fatalf("capabilities=%v missing prompts", result.Capabilities)
	}
	for _, absent := range []string{"logging", "extensions"} {
		if _, ok := result.Capabilities[absent]; ok {
			t.Fatalf("capabilities must not advertise %s before implementation", absent)
		}
	}
	if result.TTLMs == nil || *result.TTLMs != 0 {
		t.Fatalf("ttlMs=%v want 0 (live filesystem catalog)", result.TTLMs)
	}
	if result.CacheScope != "public" {
		t.Fatalf("cacheScope=%q want public", result.CacheScope)
	}
	info := result.Meta[metaServerInfoKey]
	if info.Name != serverName || info.Version != serverVersion {
		t.Fatalf("serverInfo=%+v want %s %s", info, serverName, serverVersion)
	}
	if result.Instructions == "" {
		t.Fatal("instructions must not be empty")
	}
}

func TestModernRejectsUnsupportedVersion(t *testing.T) {
	server := NewServer(testCatalog(t))
	reply := callRPCReply(t, server, modernRequest(`"d2"`, "server/discover", legacyProtocol, `{}`))
	if reply.status != 400 {
		t.Fatalf("status=%d want 400", reply.status)
	}
	parsed := parseRPCReply(t, reply)
	if parsed.Error == nil || parsed.Error.Code != codeUnsupportedVersion {
		t.Fatalf("error=%+v want %d", parsed.Error, codeUnsupportedVersion)
	}
	dataBytes, ok := parsed.Error.Data.(json.RawMessage)
	if !ok {
		dataBytes, ok = parsed.Error.Data.([]byte)
		if !ok {
			t.Fatalf("Error.Data is %T, want json.RawMessage or []byte", parsed.Error.Data)
		}
	}
	var data struct {
		Supported []string `json:"supported"`
		Requested string   `json:"requested"`
	}
	if err := json.Unmarshal(dataBytes, &data); err != nil {
		t.Fatal(err)
	}
	if len(data.Supported) != 2 || data.Supported[0] != modernProtocol || data.Supported[1] != legacyProtocol {
		t.Fatalf("supported=%v want [%s %s]", data.Supported, modernProtocol, legacyProtocol)
	}
	if data.Requested != legacyProtocol {
		t.Fatalf("requested=%q want %q", data.Requested, legacyProtocol)
	}
}

func TestModernRejectsMissingOrInvalidMeta(t *testing.T) {
	server := NewServer(testCatalog(t))
	cases := []struct {
		name string
		meta string
	}{
		{"missing clientCapabilities", `{"` + metaProtocolVersionKey + `":"` + modernProtocol + `"}`},
		{"missing protocolVersion", `{"` + metaClientCapabilitiesKey + `":{}}`},
		{"version not string", `{"` + metaProtocolVersionKey + `":20260728,"` + metaClientCapabilitiesKey + `":{}}`},
		{"capabilities not object", `{"` + metaProtocolVersionKey + `":"` + modernProtocol + `","` + metaClientCapabilitiesKey + `":[]}`},
		{"clientInfo not object", `{"` + metaProtocolVersionKey + `":"` + modernProtocol + `","` + metaClientCapabilitiesKey + `":{},"` + metaClientInfoKey + `":[]}`},
		{"clientInfo field not string", `{"` + metaProtocolVersionKey + `":"` + modernProtocol + `","` + metaClientCapabilitiesKey + `":{},"` + metaClientInfoKey + `":{"name":5}}`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			request := fmt.Sprintf(`{"jsonrpc":"2.0","id":1,"method":"server/discover","params":{"_meta":%s}}`, tc.meta)
			reply := callRPCReply(t, server, request)
			if reply.status != 400 {
				t.Fatalf("status=%d want 400", reply.status)
			}
			parsed := parseRPCReply(t, reply)
			if parsed.Error == nil || parsed.Error.Code != codeInvalidParams {
				t.Fatalf("error=%+v want %d", parsed.Error, codeInvalidParams)
			}
		})
	}
}

func TestModernLifecycleRequiresNoHandshake(t *testing.T) {
	server := NewServer(testCatalog(t))

	list := callRPC(t, server, modernRequest("1", "tools/list", modernProtocol, `{}`))
	var listResult struct {
		ResultType string `json:"resultType"`
		Tools      []struct {
			Name string `json:"name"`
		} `json:"tools"`
		TTLMs      *int   `json:"ttlMs"`
		CacheScope string `json:"cacheScope"`
	}
	if err := json.Unmarshal(list.Result, &listResult); err != nil {
		t.Fatal(err)
	}
	if listResult.ResultType != "complete" || len(listResult.Tools) != 5 {
		t.Fatalf("tools/list=%+v want complete with 5 tools", listResult)
	}
	if listResult.TTLMs == nil || *listResult.TTLMs != 0 || listResult.CacheScope != "public" {
		t.Fatalf("tools/list cache hints=%v/%q", listResult.TTLMs, listResult.CacheScope)
	}

	call := fmt.Sprintf(
		`{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"get_package_docs","arguments":{"name":"storage","language":"en"},"_meta":{"%s":"%s","%s":{}}}}`,
		metaProtocolVersionKey, modernProtocol, metaClientCapabilitiesKey,
	)
	callResp := callRPC(t, server, call)
	var callResult struct {
		ResultType string `json:"resultType"`
		Content    []struct {
			Text string `json:"text"`
		} `json:"content"`
		Meta map[string]json.RawMessage `json:"_meta"`
	}
	if err := json.Unmarshal(callResp.Result, &callResult); err != nil {
		t.Fatal(err)
	}
	if callResult.ResultType != "complete" || len(callResult.Content) != 1 {
		t.Fatalf("tools/call=%+v", callResult)
	}
	if !strings.Contains(callResult.Content[0].Text, "Hello storage docs") {
		t.Fatalf("tools/call text=%q", callResult.Content[0].Text)
	}
	if _, ok := callResult.Meta[metaServerInfoKey]; !ok {
		t.Fatalf("tools/call _meta missing serverInfo: %v", callResult.Meta)
	}
}

func TestModernRemovedMethodsReturnMethodNotFound(t *testing.T) {
	server := NewServer(testCatalog(t))
	for _, method := range []string{"ping", "initialize", "logging/setLevel"} {
		reply := callRPCReply(t, server, modernRequest("1", method, modernProtocol, `{}`))
		parsed := parseRPCReply(t, reply)
		if reply.status != 404 {
			t.Fatalf("%s status=%d want 404", method, reply.status)
		}
		if parsed.Error == nil || parsed.Error.Code != codeMethodNotFound {
			t.Fatalf("%s error=%+v want %d", method, parsed.Error, codeMethodNotFound)
		}
	}
}

func TestModernAcceptsStringAndIntegerIDs(t *testing.T) {
	server := NewServer(testCatalog(t))
	for _, id := range []string{`1`, `"abc"`} {
		reply := callRPCReply(t, server, modernRequest(id, "server/discover", modernProtocol, `{}`))
		var envelope struct {
			ID json.RawMessage `json:"id"`
		}
		if err := json.Unmarshal(reply.body, &envelope); err != nil {
			t.Fatal(err)
		}
		if string(envelope.ID) != id {
			t.Fatalf("id=%s echoed as %s", id, envelope.ID)
		}
	}
}

func TestModernResourcesList(t *testing.T) {
	server := NewServer(testCatalog(t))
	reply := callRPCReply(t, server, modernRequest("1", "resources/list", modernProtocol, `{}`))
	parsed := parseRPCReply(t, reply)
	if reply.status != 200 {
		t.Fatalf("resources/list status=%d want 200 body=%s", reply.status, reply.body)
	}
	if parsed.Error != nil {
		t.Fatalf("resources/list error=%+v want nil", parsed.Error)
	}
	var result struct {
		Resources []struct {
			URI  string `json:"uri"`
			Name string `json:"name"`
			MIME string `json:"mimeType"`
			Size int64  `json:"size"`
		} `json:"resources"`
	}
	if err := json.Unmarshal(parsed.Result, &result); err != nil {
		t.Fatal(err)
	}
	if len(result.Resources) == 0 {
		t.Fatal("resources/list returned no resources")
	}
	seenStorage := false
	for _, r := range result.Resources {
		if !strings.HasPrefix(r.URI, "gotorch-docs://") {
			t.Fatalf("URI %q does not use approved scheme", r.URI)
		}
		if r.MIME == "" {
			t.Fatalf("resource %q missing mimeType", r.Name)
		}
		if r.Name == "storage" {
			seenStorage = true
		}
	}
	if !seenStorage {
		t.Fatalf("resources/list missing storage resource, got %+v", result.Resources)
	}
}

func TestModernResourcesRead(t *testing.T) {
	server := NewServer(testCatalog(t))
	uri := "gotorch-docs://docs/public/usage/en/storage.md"
	read := fmt.Sprintf(
		`{"jsonrpc":"2.0","id":1,"method":"resources/read","params":{"uri":%q,"_meta":{"%s":"%s","%s":{}}}}`,
		uri, metaProtocolVersionKey, modernProtocol, metaClientCapabilitiesKey,
	)
	reply := callRPCReply(t, server, read)
	parsed := parseRPCReply(t, reply)
	if reply.status != 200 {
		t.Fatalf("resources/read status=%d want 200 body=%s", reply.status, reply.body)
	}
	if parsed.Error != nil {
		t.Fatalf("resources/read error=%+v want nil", parsed.Error)
	}
	var result struct {
		Contents []struct {
			URI      string `json:"uri"`
			MIMEType string `json:"mimeType"`
			Text     string `json:"text"`
		} `json:"contents"`
	}
	if err := json.Unmarshal(parsed.Result, &result); err != nil {
		t.Fatal(err)
	}
	if len(result.Contents) != 1 {
		t.Fatalf("resources/read contents=%+v want 1", result.Contents)
	}
	if result.Contents[0].URI != uri {
		t.Fatalf("content uri=%q want %q", result.Contents[0].URI, uri)
	}
	if !strings.HasPrefix(result.Contents[0].MIMEType, "text/markdown") {
		t.Fatalf("content mimeType=%q want text/markdown*", result.Contents[0].MIMEType)
	}
	if !strings.Contains(result.Contents[0].Text, "Hello storage docs") {
		t.Fatalf("content text=%q missing expected docs", result.Contents[0].Text)
	}
}

func TestModernResourcesReadRejectsTraversal(t *testing.T) {
	server := NewServer(testCatalog(t))
	cases := []string{
		"gotorch-docs://docs/public/usage/en/../id/storage.md",
		"gotorch-docs://docs/public/usage/en/../../../etc/passwd",
		"file:///etc/passwd",
		"http://example.com/x",
		"gotorch-docs://docs/public/usage/en/.hidden",
	}
	for _, uri := range cases {
		read := fmt.Sprintf(
			`{"jsonrpc":"2.0","id":1,"method":"resources/read","params":{"uri":%q,"_meta":{"%s":"%s","%s":{}}}}`,
			uri, metaProtocolVersionKey, modernProtocol, metaClientCapabilitiesKey,
		)
		reply := callRPCReply(t, server, read)
		parsed := parseRPCReply(t, reply)
		if reply.status != 200 {
			t.Fatalf("URI %q status=%d want 200 body=%s", uri, reply.status, reply.body)
		}
		var result struct {
			IsError bool `json:"isError"`
			Content []struct {
				Text string `json:"text"`
			} `json:"content"`
		}
		if err := json.Unmarshal(parsed.Result, &result); err != nil {
			t.Fatalf("URI %q unmarshal=%v", uri, err)
		}
		if !result.IsError || len(result.Content) == 0 {
			t.Fatalf("URI %q result=%+v want error", uri, result)
		}
	}
}

func TestModernPromptsList(t *testing.T) {
	server := NewServer(testCatalog(t))
	reply := callRPCReply(t, server, modernRequest("1", "prompts/list", modernProtocol, `{}`))
	parsed := parseRPCReply(t, reply)
	if reply.status != 200 {
		t.Fatalf("prompts/list status=%d want 200 body=%s", reply.status, reply.body)
	}
	if parsed.Error != nil {
		t.Fatalf("prompts/list error=%+v want nil", parsed.Error)
	}
	var result struct {
		Prompts []struct {
			Name        string `json:"name"`
			Description string `json:"description"`
		} `json:"prompts"`
	}
	if err := json.Unmarshal(parsed.Result, &result); err != nil {
		t.Fatal(err)
	}
	if len(result.Prompts) != 3 {
		t.Fatalf("prompts/list=%d prompts want 3", len(result.Prompts))
	}
	want := map[string]bool{"package-orientation": false, "contributor-onboarding": false, "reproducible-benchmark-planning": false}
	for _, p := range result.Prompts {
		if _, ok := want[p.Name]; !ok {
			t.Fatalf("prompts/list unexpected prompt %q", p.Name)
		}
		want[p.Name] = true
		if p.Description == "" {
			t.Fatalf("prompt %q missing description", p.Name)
		}
	}
	for _, p := range want {
		if !p {
			t.Fatalf("prompts/list missing a curated prompt")
		}
	}
}

func TestModernPromptsGet(t *testing.T) {
	server := NewServer(testCatalog(t))
	get := fmt.Sprintf(
		`{"jsonrpc":"2.0","id":1,"method":"prompts/get","params":{"name":"package-orientation","arguments":{"name":"storage","language":"en"},"_meta":{"%s":"%s","%s":{}}}}`,
		metaProtocolVersionKey, modernProtocol, metaClientCapabilitiesKey,
	)
	reply := callRPCReply(t, server, get)
	parsed := parseRPCReply(t, reply)
	if reply.status != 200 {
		t.Fatalf("prompts/get status=%d want 200 body=%s", reply.status, reply.body)
	}
	if parsed.Error != nil {
		t.Fatalf("prompts/get error=%+v want nil", parsed.Error)
	}
	var result struct {
		Description string `json:"description"`
		Messages    []struct {
			Role    string `json:"role"`
			Content struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"content"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(parsed.Result, &result); err != nil {
		t.Fatal(err)
	}
	if result.Description == "" {
		t.Fatal("prompts/get missing description")
	}
	if len(result.Messages) != 1 || result.Messages[0].Role != "user" {
		t.Fatalf("prompts/get messages=%+v want one user message", result.Messages)
	}
	if !strings.Contains(result.Messages[0].Content.Text, "storage") {
		t.Fatalf("prompts/get text=%q missing package name", result.Messages[0].Content.Text)
	}
	if !strings.Contains(result.Messages[0].Content.Text, "get_package_docs") {
		t.Fatalf("prompts/get text=%q missing suggested tool", result.Messages[0].Content.Text)
	}
}

func TestModernPromptsGetRejectsUnknown(t *testing.T) {
	server := NewServer(testCatalog(t))
	get := fmt.Sprintf(
		`{"jsonrpc":"2.0","id":1,"method":"prompts/get","params":{"name":"does-not-exist","_meta":{"%s":"%s","%s":{}}}}`,
		metaProtocolVersionKey, modernProtocol, metaClientCapabilitiesKey,
	)
	reply := callRPCReply(t, server, get)
	parsed := parseRPCReply(t, reply)
	if reply.status != 200 {
		t.Fatalf("prompts/get unknown status=%d want 200 body=%s", reply.status, reply.body)
	}
	if parsed.Error != nil {
		t.Fatalf("prompts/get unknown error=%+v want nil (error carried in result)", parsed.Error)
	}
	var result struct {
		IsError bool `json:"isError"`
	}
	if err := json.Unmarshal(parsed.Result, &result); err != nil {
		t.Fatal(err)
	}
	if !result.IsError {
		t.Fatal("prompts/get unknown prompt should be an error result")
	}
}

func TestModernPromptsGetRejectsMissingRequired(t *testing.T) {
	server := NewServer(testCatalog(t))
	get := fmt.Sprintf(
		`{"jsonrpc":"2.0","id":1,"method":"prompts/get","params":{"name":"package-orientation","_meta":{"%s":"%s","%s":{}}}}`,
		metaProtocolVersionKey, modernProtocol, metaClientCapabilitiesKey,
	)
	reply := callRPCReply(t, server, get)
	parsed := parseRPCReply(t, reply)
	if parsed.Error != nil {
		t.Fatalf("prompts/get missing arg error=%+v want nil (error carried in result)", parsed.Error)
	}
	var result struct {
		IsError bool `json:"isError"`
	}
	if err := json.Unmarshal(parsed.Result, &result); err != nil {
		t.Fatal(err)
	}
	if !result.IsError {
		t.Fatal("prompts/get missing required arg should be an error result")
	}
}
