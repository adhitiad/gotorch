// Command gotorch-mcp menyajikan dokumentasi GoTorch per package dan
// skill repo sebagai MCP server baca-saja.
//
// Transport stdio (default) ditujukan untuk agent lokal/offline yang
// menjalankan proses ini sebagai subprocess. Transport HTTP (-http)
// ditujukan untuk agent remote/online; bila GOTORCH_MCP_TOKEN (atau -token)
// diisi, endpoint mewajibkan Authorization: Bearer <token>. Browser hanya
// diizinkan dari origin loopback atau origin yang didaftarkan lewat
// -allow-origin.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"
)

// originsFlag mengumpulkan -allow-origin yang dapat diulang.
type originsFlag []string

func (o *originsFlag) String() string { return strings.Join(*o, ",") }

func (o *originsFlag) Set(value string) error {
	value = strings.TrimSpace(value)
	if value == "" {
		return errors.New("origin must not be empty")
	}
	*o = append(*o, value)
	return nil
}

func main() {
	rootFlag := flag.String("root", "", "repository root containing docs/public/usage (default: GOTORCH_DOCS_ROOT or current directory)")
	httpAddr := flag.String("http", "", "listen address for HTTP transport, e.g. 127.0.0.1:8080 (empty = stdio; port-only binds loopback)")
	tokenFlag := flag.String("token", "", "bearer token for HTTP transport (default: GOTORCH_MCP_TOKEN)")
	var allowedOrigins originsFlag
	flag.Var(&allowedOrigins, "allow-origin", "browser Origin allowed to call the HTTP endpoint, e.g. https://app.example.com (repeatable; loopback origins are always allowed)")
	showVersion := flag.Bool("version", false, "print server version and exit")
	flag.Parse()

	if *showVersion {
		fmt.Printf("%s %s\n", serverName, serverVersion)
		return
	}
	root := *rootFlag
	if root == "" {
		root = os.Getenv("GOTORCH_DOCS_ROOT")
	}
	if root == "" {
		root = "."
	}
	catalog, err := NewCatalog(root)
	if err != nil {
		log.Fatalf("gotorch-mcp: %v", err)
	}
	server := NewServer(catalog)
	ctx := context.Background()

	if *httpAddr != "" {
		addr := normalizeHTTPAddr(*httpAddr)
		token := strings.TrimSpace(*tokenFlag)
		if token == "" {
			token = strings.TrimSpace(os.Getenv("GOTORCH_MCP_TOKEN"))
		}
		// Transport HTTP tanpa token hanya aman di loopback.
		if err := validateHTTPListen(addr, token); err != nil {
			log.Fatalf("gotorch-mcp: %v", err)
		}
		handler, err := server.StreamableHTTPHandler(HTTPOptions{Token: token, AllowedOrigins: allowedOrigins})
		if err != nil {
			log.Fatalf("gotorch-mcp: %v", err)
		}
		if !isLoopbackAddr(addr) {
			log.Printf("gotorch-mcp: WARNING: listening on non-loopback address %s; terminate TLS at a trusted reverse proxy and do not trust forwarded headers", addr)
		}
		log.Printf("gotorch-mcp: serving docs from %s on http://%s/mcp", catalog.Root, addr)
		srv := &http.Server{
			Addr:              addr,
			Handler:           handler,
			ReadHeaderTimeout: 10 * time.Second,
			ReadTimeout:       30 * time.Second,
			WriteTimeout:      60 * time.Second,
			IdleTimeout:       60 * time.Second,
			MaxHeaderBytes:    64 << 10,
		}
		runHTTP(srv)
		return
	}
	if err := server.ServeStdio(ctx, os.Stdin, os.Stdout); err != nil {
		log.Fatalf("gotorch-mcp: stdio serve: %v", err)
	}
}

// runHTTP menyajikan sampai sinyal interrupt/terminate, lalu menutup listener
// dan menunggu request in-flight selesai dengan batas 10 detik.
func runHTTP(srv *http.Server) {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	errCh := make(chan error, 1)
	go func() { errCh <- srv.ListenAndServe() }()

	select {
	case err := <-errCh:
		if err != nil && !errors.Is(err, http.ErrServerClosed) {
			log.Fatalf("gotorch-mcp: http serve: %v", err)
		}
	case <-ctx.Done():
		log.Printf("gotorch-mcp: shutdown requested")
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		if err := srv.Shutdown(shutdownCtx); err != nil {
			log.Printf("gotorch-mcp: shutdown: %v", err)
		}
	}
}
