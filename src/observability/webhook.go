package observability

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// DefaultWebhookMaxBytes adalah batas payload default exporter webhook.
const DefaultWebhookMaxBytes = 1 << 20

const hardMaxWebhookBytes = 16 << 20

// WebhookExporter mengirim snapshot metrik sebagai JSON POST ke URL
// milik aplikasi. Ini jalur push opsional untuk deployment remote;
// mode pull tetap tersedia lewat PrometheusExporter. Client (termasuk
// TLS, autentikasi transport, dan timeout) adalah milik aplikasi;
// paket ini tidak membaca environment dan tidak pernah mencatat header
// yang dikonfigurasi (yang dapat membawa kredensial).
type WebhookExporter struct {
	URL      string
	Client   *http.Client
	Headers  map[string]string
	MaxBytes int64
}

// Export mengimplementasikan Exporter.
func (e WebhookExporter) Export(ctx context.Context, snap Snapshot) error {
	if ctx == nil {
		return fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	parsed, err := url.Parse(e.URL)
	if err != nil || parsed.Host == "" || (parsed.Scheme != "http" && parsed.Scheme != "https") {
		return fmt.Errorf("%w: invalid webhook exporter URL", errs.ErrInvalidArgument)
	}
	maxBytes := e.MaxBytes
	if maxBytes == 0 {
		maxBytes = DefaultWebhookMaxBytes
	}
	if maxBytes < 0 || maxBytes > hardMaxWebhookBytes {
		return fmt.Errorf("%w: webhook max bytes out of range", errs.ErrInvalidArgument)
	}
	for name, value := range e.Headers {
		if !validHeaderName(name) || strings.ContainsAny(value, "\r\n") {
			return fmt.Errorf("%w: invalid webhook header", errs.ErrInvalidArgument)
		}
	}
	payload, err := json.Marshal(snap)
	if err != nil {
		return fmt.Errorf("marshal webhook snapshot: %w", err)
	}
	if int64(len(payload)) > maxBytes {
		return fmt.Errorf("%w: %w: webhook payload exceeds configured limit", errs.ErrResourceExhausted, errs.ErrInvalidArgument)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, e.URL, bytes.NewReader(payload))
	if err != nil {
		return fmt.Errorf("%w: build webhook request", errs.ErrInvalidArgument)
	}
	for name, value := range e.Headers {
		req.Header.Set(name, value)
	}
	req.Header.Set("Content-Type", "application/json")
	client := e.Client
	if client == nil {
		client = http.DefaultClient
	}
	resp, err := client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return fmt.Errorf("%w: webhook exporter status %d", errs.ErrInternal, resp.StatusCode)
	}
	return nil
}

func validHeaderName(name string) bool {
	if name == "" || len(name) > 128 {
		return false
	}
	for i := 0; i < len(name); i++ {
		c := name[i]
		isToken := c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' ||
			strings.IndexByte("!#$%&'*+-.^_`|~", c) >= 0
		if !isToken {
			return false
		}
	}
	return true
}

var _ Exporter = WebhookExporter{}
