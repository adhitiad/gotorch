// Command gotorch-mcp menyajikan dokumentasi GoTorch per package dan
// skill repo sebagai MCP server baca-saja.
//
// Transport stdio (default) ditujukan untuk agent lokal/offline yang
// menjalankan proses ini sebagai subprocess. Transport HTTP (-http)
// ditujukan untuk agent remote/online yang terhubung ke endpoint yang
// sama; bila GOTORCH_MCP_TOKEN (atau -token) diisi, endpoint mewajibkan
// Authorization: Bearer <token>.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"strings"
)

func main() {
	rootFlag := flag.String("root", "", "repository root containing docs/public/usage (default: GOTORCH_DOCS_ROOT or current directory)")
	httpAddr := flag.String("http", "", "listen address for HTTP transport, e.g. 127.0.0.1:8080 (empty = stdio)")
	tokenFlag := flag.String("token", "", "bearer token for HTTP transport (default: GOTORCH_MCP_TOKEN)")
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
		token := strings.TrimSpace(*tokenFlag)
		if token == "" {
			token = strings.TrimSpace(os.Getenv("GOTORCH_MCP_TOKEN"))
		}
		log.Printf("gotorch-mcp: serving docs from %s on http://%s/mcp", catalog.Root, *httpAddr)
		if err := http.ListenAndServe(*httpAddr, server.HTTPHandler(token)); err != nil {
			log.Fatalf("gotorch-mcp: http serve: %v", err)
		}
		return
	}
	if err := server.ServeStdio(ctx, os.Stdin, os.Stdout); err != nil {
		log.Fatalf("gotorch-mcp: stdio serve: %v", err)
	}
}
