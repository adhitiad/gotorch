package workflow

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/url"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/adhitiad/gotorch/src/errs"
)

// DefaultHTTPToolMaxResponseBytes adalah batas badan respons default
// adapter HTTP bila pemanggil tidak menetapkan batas sendiri.
const DefaultHTTPToolMaxResponseBytes = 1 << 20

// defaultHTTPToolTimeout membatasi satu panggilan HTTP tool bila client
// pemanggil tidak menetapkan Timeout sendiri; tanpa ini server yang
// slow-drip dapat membekukan node tanpa batas.
const defaultHTTPToolTimeout = 30 * time.Second

func hostAllowed(host string, allowed []string) bool {
	for _, candidate := range allowed {
		if strings.EqualFold(candidate, host) {
			return true
		}
	}
	return false
}

// HTTPToolHandler membuat handler tool HTTP yang aman secara default:
// hanya skema https, hanya host yang di-allowlist (termasuk setiap lompatan
// redirect), dan badan respons dibatasi ukurannya. Handler menerima input
// nil (tanpa body), []byte, string, atau nilai yang di-encode JSON.
// Respons teks valid UTF-8 dikembalikan sebagai string; lainnya sebagai
// []byte. Status HTTP >= 400 adalah error.
func HTTPToolHandler(client *http.Client, method, rawURL string, headers map[string]string, allowedHosts []string, maxResponseBytes int64) (ToolFunc, error) {
	if client == nil {
		client = http.DefaultClient
	}
	method = strings.ToUpper(strings.TrimSpace(method))
	switch method {
	case http.MethodGet, http.MethodPost, http.MethodPut, http.MethodPatch, http.MethodDelete, http.MethodHead:
	default:
		return nil, fmt.Errorf("%w: unsupported HTTP tool method %q", errs.ErrInvalidArgument, method)
	}
	parsed, err := url.Parse(rawURL)
	if err != nil {
		return nil, fmt.Errorf("%w: invalid HTTP tool URL: %v", errs.ErrInvalidArgument, err)
	}
	if parsed.Scheme != "https" {
		return nil, fmt.Errorf("%w: HTTP tool requires https URL", errs.ErrInvalidArgument)
	}
	if parsed.Host == "" || !hostAllowed(parsed.Host, allowedHosts) {
		return nil, fmt.Errorf("%w: HTTP tool host %q is not allowlisted", errs.ErrInvalidArgument, parsed.Host)
	}
	if maxResponseBytes < 0 {
		return nil, fmt.Errorf("%w: HTTP tool max response bytes must be non-negative", errs.ErrInvalidArgument)
	}
	if maxResponseBytes == 0 {
		maxResponseBytes = DefaultHTTPToolMaxResponseBytes
	}
	headerCopy := make(map[string]string, len(headers))
	for k, v := range headers {
		headerCopy[k] = v
	}
	hostsCopy := append([]string(nil), allowedHosts...)

	// Kloning client agar kebijakan redirect hanya berlaku untuk handler
	// ini, bukan memutasi client milik pemanggil yang dibagikan.
	httpClient := *client
	if httpClient.Timeout == 0 {
		httpClient.Timeout = defaultHTTPToolTimeout
	}
	inner := client
	httpClient.CheckRedirect = func(req *http.Request, via []*http.Request) error {
		if len(via) >= 5 {
			return fmt.Errorf("too many HTTP tool redirects")
		}
		if req.URL.Scheme != "https" || !hostAllowed(req.URL.Host, hostsCopy) {
			return fmt.Errorf("HTTP tool redirect to non-allowlisted host %q", req.URL.Host)
		}
		if inner.CheckRedirect != nil {
			return inner.CheckRedirect(req, via)
		}
		return nil
	}

	handler := func(ctx context.Context, call ToolCall) (any, error) {
		var body io.Reader
		switch input := call.Input.(type) {
		case nil:
		case []byte:
			body = bytes.NewReader(input)
		case string:
			body = strings.NewReader(input)
		default:
			encoded, err := json.Marshal(input)
			if err != nil {
				return nil, fmt.Errorf("%w: marshal HTTP tool input: %v", errs.ErrInvalidArgument, err)
			}
			body = bytes.NewReader(encoded)
		}
		req, err := http.NewRequestWithContext(ctx, method, rawURL, body)
		if err != nil {
			return nil, fmt.Errorf("%w: build HTTP tool request: %v", errs.ErrInvalidArgument, err)
		}
		for k, v := range headerCopy {
			req.Header.Set(k, v)
		}
		if call.Input != nil && req.Header.Get("Content-Type") == "" {
			if _, isBytes := call.Input.([]byte); !isBytes {
				if _, isString := call.Input.(string); !isString {
					req.Header.Set("Content-Type", "application/json")
				}
			}
		}
		resp, err := httpClient.Do(req)
		if err != nil {
			return nil, fmt.Errorf("HTTP tool request failed: %w", err)
		}
		defer resp.Body.Close()
		readLimit := maxResponseBytes
		if readLimit < math.MaxInt64 {
			readLimit++
		}
		data, err := io.ReadAll(io.LimitReader(resp.Body, readLimit))
		if err != nil {
			return nil, fmt.Errorf("read HTTP tool response: %w", err)
		}
		if int64(len(data)) > maxResponseBytes {
			return nil, fmt.Errorf("%w: HTTP tool response exceeds %d bytes", errs.ErrResourceExhausted, maxResponseBytes)
		}
		if resp.StatusCode >= 400 {
			return nil, fmt.Errorf("HTTP tool failed with status %s", resp.Status)
		}
		if utf8.Valid(data) {
			return string(data), nil
		}
		return data, nil
	}
	return handler, nil
}
