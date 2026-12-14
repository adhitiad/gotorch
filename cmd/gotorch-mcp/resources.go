package main

import (
	"errors"
	"fmt"
	"io"
	"mime"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"unicode/utf8"
)

// Resource URI scheme approved for MCP resources. Only this scheme is
// resolved; all others (file://, http://, etc.) are rejected at the scheme
// boundary so arbitrary repository content is never exposed.
const resourceScheme = "gotorch-docs"

// Approved resource roots, all under docs/public/usage. These are the only
// filesystem locations the MCP resource catalog may resolve.
var approvedResourceRoots = []string{
	"docs/public/usage/en",
	"docs/public/usage/id",
	"docs/public/usage/jp",
	"docs/public/usage/zh",
}

// maxResourceFileBytes membatasi ukuran satu berkas sumber daya yang
// dibaca. Batas ini lebih ketat dari batas katalog umum (4 MiB) karena
// konten dokumen biasanya jauh lebih kecil dan pembacaan berulang tidak
// boleh menumpuk memori.
const maxResourceFileBytes = 1 << 20

// Resource adalah satu entri katalog sumber daya MCP.
type Resource struct {
	URI         string `json:"uri"`
	Name        string `json:"name"`
	Description string `json:"description,omitempty"`
	MIMEType    string `json:"mimeType"`
	Size        int64  `json:"size,omitempty"`
	Language    string `json:"language"`
}

// ResourceRead adalah hasil resources/read.
type ResourceRead struct {
	Contents []ResourceContent `json:"contents"`
}

// ResourceContent adalah satu bagian isi sumber daya.
type ResourceContent struct {
	URI      string `json:"uri"`
	MIMEType string `json:"mimeType"`
	Text     string `json:"text,omitempty"`
}

// normalizeURI memastikan URI sumber daya valid, relatif, dan berada di
// bawah root yang disetujui. Root diawali "/" untuk kepentingan penanganan
// path yang sederhana.
func normalizeURI(root, rel string) (string, error) {
	clean := filepath.ToSlash(filepath.Clean(rel))
	if strings.Contains(clean, "..") {
		return "", errors.New("URI contains path traversal")
	}
	return resourceScheme + "://" + root + "/" + clean, nil
}

// parseResourceURI memecah URI sumber daya menjadi root dan path relatif.
// URI yang tidak sesuai skema atau berada di luar root yang disetujui
// ditolak.
func parseResourceURI(uri string) (root, rel string, err error) {
	if !strings.HasPrefix(uri, resourceScheme+"://") {
		return "", "", fmt.Errorf("unsupported resource URI %q (want %q scheme)", uri, resourceScheme+"://")
	}
	rest := strings.TrimPrefix(uri, resourceScheme+"://")
	if strings.Contains(rest, "/") == false {
		return "", "", errors.New("resource URI path must be absolute")
	}
	if strings.ContainsAny(rest, "?#@") {
		return "", "", errors.New("resource URI must not contain query, fragment, or authority")
	}
	path := rest // already starts with root since scheme://root/...
	if !strings.HasPrefix(path, "/") {
		// scheme://root/... rest is "root/..."; ensure leading slash for prefix matching
		path = "/" + path
	}
	var bestRoot, bestRel string
	for _, candidate := range approvedResourceRoots {
		prefix := candidate + "/"
		if strings.HasPrefix(path, "/"+prefix) {
			if len(candidate) > len(bestRoot) {
				bestRoot = candidate
				bestRel = strings.TrimPrefix(path, "/"+prefix)
			}
		} else if path == "/"+candidate {
			if len(candidate) > len(bestRoot) {
				bestRoot = candidate
				bestRel = ""
			}
		}
	}
	if bestRoot == "" {
		return "", "", fmt.Errorf("resource root is not approved")
	}
	if strings.Contains(bestRel, "..") {
		return "", "", errors.New("URI contains path traversal")
	}
	return bestRoot, bestRel, nil
}

// validateResourcePath memastikan path relatif tidak mengandung traversal,
// file tersembunyi, atau karakter yang tidak aman.
func validateResourcePath(rel string) error {
	if rel == "" {
		return errors.New("resource path is required")
	}
	clean := filepath.ToSlash(filepath.Clean(rel))
	if clean == "." || strings.Contains(clean, "..") {
		return errors.New("resource path traversal detected")
	}
	for _, part := range strings.Split(clean, "/") {
		if part == ".." || part == "." || part == "" || strings.HasPrefix(part, ".") {
			return errors.New("invalid resource path segment")
		}
	}
	return nil
}

// readBoundedResourceFile membaca satu berkas sumber daya dengan batas ukuran
// dan validasi UTF-8. Simbolik link ditolak untuk mencegah lompatan keluar
// dari root sumber daya yang disetujui.
func readBoundedResourceFile(root, rel string) ([]byte, error) {
	if err := validateResourcePath(rel); err != nil {
		return nil, err
	}
	path := filepath.Join(root, rel)
	// Reject symlinks to prevent escaping the approved resource root.
	info, err := os.Lstat(path)
	if err != nil {
		return nil, err
	}
	if info.Mode()&os.ModeSymlink != 0 {
		return nil, errors.New("resource path is a symlink")
	}
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	data, err := io.ReadAll(io.LimitReader(file, maxResourceFileBytes+1))
	if err != nil {
		return nil, err
	}
	if int64(len(data)) > maxResourceFileBytes {
		return nil, fmt.Errorf("resource file exceeds %d bytes", maxResourceFileBytes)
	}
	if !utf8.Valid(data) {
		return nil, errors.New("resource file is not valid UTF-8")
	}
	return data, nil
}

// resourceMIME menentukan tipe MIME dari ekstensi berkas, dengan fallback
// teks biasa bila tidak diketahui.
func resourceMIME(path string) string {
	ext := strings.ToLower(filepath.Ext(path))
	switch ext {
	case ".md":
		return "text/markdown; charset=utf-8"
	case ".txt":
		return "text/plain; charset=utf-8"
	}
	if mt := mime.TypeByExtension(ext); mt != "" {
		return mt
	}
	return "text/plain; charset=utf-8"
}

// resourceCatalog mengembalikan daftar sumber daya yang tersedia, terurut
// secara deterministik (root, bahasa, nama berkas).
func resourceCatalog(c *Catalog) ([]Resource, error) {
	var resources []Resource
	for _, root := range approvedResourceRoots {
		dir := filepath.Join(c.Root, root)
		entries, err := os.ReadDir(dir)
		if err != nil {
			if os.IsNotExist(err) {
				continue
			}
			return nil, err
		}
		language := strings.TrimPrefix(root, "docs/public/usage/")
		for _, entry := range entries {
			if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".md") {
				continue
			}
			name := strings.TrimSuffix(entry.Name(), ".md")
			uri, err := normalizeURI(root, name+".md")
			if err != nil {
				continue
			}
			data, err := readBoundedResourceFile(filepath.Join(c.Root, root), name+".md")
			if err != nil {
				continue
			}
			resources = append(resources, Resource{
				URI:         uri,
				Name:        name,
				Description: "Usage documentation for " + name + " (" + language + ")",
				MIMEType:    resourceMIME(entry.Name()),
				Size:        int64(len(data)),
				Language:    language,
			})
		}
	}
	sort.Slice(resources, func(i, j int) bool {
		if resources[i].URI != resources[j].URI {
			return resources[i].URI < resources[j].URI
		}
		return resources[i].Name < resources[j].Name
	})
	return resources, nil
}
