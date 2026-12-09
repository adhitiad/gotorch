// Command fleetctl adalah operator CLI untuk control-plane fleet
// HTTP API (fleet.ControlPlane.Handler). CLI hanya berbicara ke API
// terautentikasi tersebut: tidak ada eksekusi perintah pada host
// remote, tidak ada akses shell, dan tidak ada mode tanpa autentikasi
// selain healthz publik. Token bearer dibaca dari environment (nama
// variabel dari -token-env) agar rahasia tidak pernah lewat argv.
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"
)

// maxFleetResponseBytes membatasi badan respons server yang dibaca CLI.
const maxFleetResponseBytes = 4 << 20

// Client adalah klien HTTP tipis untuk fleet control-plane API.
type Client struct {
	BaseURL string
	Token   string
	HTTP    *http.Client
}

// NewClient membuat klien dengan validasi base URL http/https.
func NewClient(baseURL, token string, httpClient *http.Client) (*Client, error) {
	parsed, err := url.Parse(baseURL)
	if err != nil || parsed.Host == "" || (parsed.Scheme != "http" && parsed.Scheme != "https") {
		return nil, fmt.Errorf("invalid server URL %q", baseURL)
	}
	if httpClient == nil {
		httpClient = &http.Client{Timeout: 30 * time.Second}
	}
	return &Client{BaseURL: strings.TrimRight(baseURL, "/"), Token: token, HTTP: httpClient}, nil
}

// DoJSON mengirim permintaan ber-body JSON (atau tanpa body bila nil)
// dan mengembalikan status serta badan respons mentah. Status HTTP
// error bukan error Go: pemanggil yang memutuskan cara menampilkannya.
func (c *Client) DoJSON(ctx context.Context, method, path string, body any) (int, []byte, error) {
	var raw []byte
	if body != nil {
		encoded, err := json.Marshal(body)
		if err != nil {
			return 0, nil, err
		}
		raw = encoded
	}
	return c.DoRaw(ctx, method, path, raw)
}

// DoRaw mengirim permintaan dengan badan mentah (nil untuk tanpa body).
func (c *Client) DoRaw(ctx context.Context, method, path string, raw []byte) (int, []byte, error) {
	var reader io.Reader
	if raw != nil {
		reader = bytes.NewReader(raw)
	}
	req, err := http.NewRequestWithContext(ctx, method, c.BaseURL+path, reader)
	if err != nil {
		return 0, nil, err
	}
	if raw != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	if c.Token != "" {
		req.Header.Set("Authorization", "Bearer "+c.Token)
	}
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return 0, nil, err
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, maxFleetResponseBytes+1))
	if err != nil {
		return 0, nil, err
	}
	if len(body) > maxFleetResponseBytes {
		return 0, nil, fmt.Errorf("response exceeds %d bytes", maxFleetResponseBytes)
	}
	return resp.StatusCode, body, nil
}
