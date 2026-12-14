package main

import (
	"strings"
	"testing"
)

func TestEnvelopeRejectsInvalidRequests(t *testing.T) {
	server := NewServer(testCatalog(t))
	cases := []struct {
		name    string
		request string
		code    int
		status  int
	}{
		{"invalid json", `{`, codeParseError, 400},
		{"trailing data", `{"jsonrpc":"2.0","id":1,"method":"ping"} x`, codeParseError, 400},
		{"batch array", `[]`, codeInvalidRequest, 400},
		{"null body", `null`, codeInvalidRequest, 400},
		{"wrong jsonrpc", `{"jsonrpc":"1.0","id":1,"method":"ping"}`, codeInvalidRequest, 400},
		{"missing jsonrpc", `{"id":1,"method":"ping"}`, codeInvalidRequest, 400},
		{"null id", `{"jsonrpc":"2.0","id":null,"method":"ping"}`, codeInvalidRequest, 400},
		{"fractional id", `{"jsonrpc":"2.0","id":1.5,"method":"ping"}`, codeInvalidRequest, 400},
		{"object id", `{"jsonrpc":"2.0","id":{},"method":"ping"}`, codeInvalidRequest, 400},
		{"missing method", `{"jsonrpc":"2.0","id":1}`, codeInvalidRequest, 400},
		{"non-string method", `{"jsonrpc":"2.0","id":1,"method":5}`, codeInvalidRequest, 400},
		{"empty method", `{"jsonrpc":"2.0","id":1,"method":""}`, codeInvalidRequest, 400},
		{"oversized method", `{"jsonrpc":"2.0","id":1,"method":"` + strings.Repeat("a", maxMethodBytes+1) + `"}`, codeInvalidRequest, 400},
		{"params not object", `{"jsonrpc":"2.0","id":1,"method":"ping","params":"x"}`, codeInvalidParams, 400},
		{"params null", `{"jsonrpc":"2.0","id":1,"method":"ping","params":null}`, codeInvalidParams, 400},
		{"meta not object", `{"jsonrpc":"2.0","id":1,"method":"ping","params":{"_meta":[]}}`, codeInvalidParams, 400},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			reply := callRPCReply(t, server, tc.request)
			if reply == nil {
				t.Fatal("expected error reply, got notification")
			}
			if reply.status != tc.status {
				t.Fatalf("status=%d want %d", reply.status, tc.status)
			}
			parsed := parseRPCReply(t, reply)
			if parsed.Error == nil || parsed.Error.Code != tc.code {
				t.Fatalf("resp=%+v want code %d", parsed, tc.code)
			}
		})
	}
}

func TestNotificationsAreNeverAnswered(t *testing.T) {
	server := NewServer(testCatalog(t))
	requests := []string{
		`{"jsonrpc":"2.0","method":"notifications/initialized"}`,
		`{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":1}}`,
		`{"jsonrpc":"2.0","method":"notifications/roots/list_changed"}`,
		`{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"_meta":{"` + metaProtocolVersionKey + `":"` + modernProtocol + `","` + metaClientCapabilitiesKey + `":{}}}}`,
		`{"jsonrpc":"1.0","method":"notifications/x"}`,
		`{"jsonrpc":"2.0","method":"notifications/x","params":"not-an-object"}`,
	}
	for _, request := range requests {
		reply := callRPCReply(t, server, request)
		if reply != nil {
			t.Fatalf("notification %s must not be answered, got %s", request, reply.body)
		}
	}

	// Body tanpa id dan tanpa method bukan notifikasi: klien tidak boleh
	// mengirim respons JSON-RPC ke server.
	invalid := callRPC(t, server, `{"jsonrpc":"2.0"}`)
	if invalid.Error == nil || invalid.Error.Code != codeInvalidRequest {
		t.Fatalf("id-less non-notification resp=%+v want %d", invalid, codeInvalidRequest)
	}
}

func TestParseRequestMetaTreatsLegacyMetaAsLegacy(t *testing.T) {
	// _meta dengan progressToken adalah pola legacy; tidak boleh memicu jalur
	// modern yang mewajibkan protocolVersion.
	server := NewServer(testCatalog(t))
	reply := callRPCReply(t, server, `{"jsonrpc":"2.0","id":1,"method":"ping","params":{"_meta":{"progressToken":"p1"}}}`)
	if reply == nil || reply.status != 200 {
		t.Fatalf("legacy ping with progressToken reply=%+v", reply)
	}
	parsed := parseRPCReply(t, reply)
	if parsed.Error != nil {
		t.Fatalf("legacy ping error=%+v", parsed.Error)
	}
}
