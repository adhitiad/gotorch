// Katalog dokumentasi GoTorch: membaca halaman usage per package dan
// skill repo langsung dari filesystem root yang diberikan, sehingga
// server dapat melayani dokumentasi yang sama secara offline/local
// (stdio) maupun online/remote (HTTP) tanpa dependensi eksternal.
package main

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

var docLanguages = []string{"en", "id", "jp", "zh"}

// Catalog adalah akses baca-saja ke pohon dokumentasi repo.
type Catalog struct {
	Root string
}

// NewCatalog membuat katalog dari root repo (direktori yang berisi
// docs/public/usage). Error bila pohon dokumentasi tidak ditemukan.
func NewCatalog(root string) (*Catalog, error) {
	abs, err := filepath.Abs(root)
	if err != nil {
		return nil, fmt.Errorf("resolve docs root: %w", err)
	}
	usageDir := filepath.Join(abs, "docs", "public", "usage", "en")
	info, err := os.Stat(usageDir)
	if err != nil || !info.IsDir() {
		return nil, fmt.Errorf("docs root %q does not contain docs/public/usage/en", root)
	}
	return &Catalog{Root: abs}, nil
}

// PackageInfo mendeskripsikan satu halaman dokumentasi package/executable.
type PackageInfo struct {
	Name         string            `json:"name"`
	ImportPath   string            `json:"import_path,omitempty"`
	Languages    []string          `json:"languages"`
	DocPaths     map[string]string `json:"doc_paths"`
	Status       string            `json:"status,omitempty"`
	SourceExists bool              `json:"source_exists"`
}

// Packages mengembalikan gabungan halaman usage dan struktur sumber
// framework saat ini, terurut nama. Discovery dilakukan dari filesystem
// pada setiap panggilan (tanpa cache), sehingga package/executable baru
// di src/ atau cmd/ langsung muncul — dengan languages kosong bila halaman
// usage-nya belum ada — dan perubahan isi dokumen langsung terlihat oleh
// panggilan berikutnya tanpa restart server.
func (c *Catalog) Packages() ([]PackageInfo, error) {
	enDir := filepath.Join(c.Root, "docs", "public", "usage", "en")
	entries, err := os.ReadDir(enDir)
	if err != nil {
		return nil, err
	}
	byName := map[string]*PackageInfo{}
	add := func(info PackageInfo) {
		cp := info
		byName[info.Name] = &cp
	}
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".md") {
			continue
		}
		base := strings.TrimSuffix(entry.Name(), ".md")
		if base == "README" {
			continue
		}
		languages, docPaths := c.docLanguagesFor(base)
		info := PackageInfo{
			Name:      base,
			Languages: languages,
			DocPaths:  docPaths,
			Status:    c.docStatus(base),
		}
		switch {
		case base == "root":
			info.ImportPath = "github.com/adhitiad/gotorch"
			info.SourceExists = true
		case strings.HasPrefix(base, "cmd-"):
			info.ImportPath = "github.com/adhitiad/gotorch/cmd/" + strings.TrimPrefix(base, "cmd-")
			info.SourceExists = dirExists(filepath.Join(c.Root, "cmd", strings.TrimPrefix(base, "cmd-")))
		default:
			info.ImportPath = "github.com/adhitiad/gotorch/src/" + base
			info.SourceExists = dirExists(filepath.Join(c.Root, "src", base))
		}
		add(info)
	}

	// Direktori sumber tanpa halaman usage tetap terdaftar (undocumented),
	// agar penambahan package baru di framework langsung terlihat agent.
	for _, dirName := range c.sourceDirNames("src") {
		if _, seen := byName[dirName]; seen {
			continue
		}
		languages, docPaths := c.docLanguagesFor(dirName)
		add(PackageInfo{
			Name:         dirName,
			ImportPath:   "github.com/adhitiad/gotorch/src/" + dirName,
			Languages:    languages,
			DocPaths:     docPaths,
			SourceExists: true,
		})
	}
	for _, dirName := range c.sourceDirNames("cmd") {
		name := "cmd-" + dirName
		if _, seen := byName[name]; seen {
			continue
		}
		languages, docPaths := c.docLanguagesFor(name)
		add(PackageInfo{
			Name:         name,
			ImportPath:   "github.com/adhitiad/gotorch/cmd/" + dirName,
			Languages:    languages,
			DocPaths:     docPaths,
			SourceExists: true,
		})
	}
	if _, seen := byName["root"]; !seen {
		if _, err := os.Stat(filepath.Join(c.Root, "gotorch.go")); err == nil {
			languages, docPaths := c.docLanguagesFor("root")
			add(PackageInfo{
				Name:         "root",
				ImportPath:   "github.com/adhitiad/gotorch",
				Languages:    languages,
				DocPaths:     docPaths,
				Status:       c.docStatus("root"),
				SourceExists: true,
			})
		}
	}

	packages := make([]PackageInfo, 0, len(byName))
	for _, info := range byName {
		packages = append(packages, *info)
	}
	sort.Slice(packages, func(i, j int) bool { return packages[i].Name < packages[j].Name })
	return packages, nil
}

func (c *Catalog) docLanguagesFor(base string) ([]string, map[string]string) {
	languages := []string{}
	docPaths := map[string]string{}
	for _, lang := range docLanguages {
		rel := filepath.Join("docs", "public", "usage", lang, base+".md")
		if _, err := os.Stat(filepath.Join(c.Root, rel)); err == nil {
			languages = append(languages, lang)
			docPaths[lang] = filepath.ToSlash(rel)
		}
	}
	return languages, docPaths
}

// sourceDirNames mengembalikan nama subdirektori di bawah parent (src/cmd)
// yang berisi minimal satu file .go.
func (c *Catalog) sourceDirNames(parent string) []string {
	entries, err := os.ReadDir(filepath.Join(c.Root, parent))
	if err != nil {
		return nil
	}
	names := make([]string, 0, len(entries))
	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}
		if hasGoFiles(filepath.Join(c.Root, parent, entry.Name())) {
			names = append(names, entry.Name())
		}
	}
	sort.Strings(names)
	return names
}

func hasGoFiles(dir string) bool {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return false
	}
	for _, entry := range entries {
		if !entry.IsDir() && strings.HasSuffix(entry.Name(), ".go") {
			return true
		}
	}
	return false
}

func dirExists(path string) bool {
	info, err := os.Stat(path)
	return err == nil && info.IsDir()
}

// docStatus mengekstrak token status dari baris header halaman EN, bila ada.
func (c *Catalog) docStatus(name string) string {
	data, err := os.ReadFile(filepath.Join(c.Root, "docs", "public", "usage", "en", name+".md"))
	if err != nil {
		return ""
	}
	for _, line := range strings.Split(string(data), "\n") {
		if !strings.Contains(line, "Status") {
			continue
		}
		start := strings.Index(line, "`")
		if start < 0 {
			return ""
		}
		rest := line[start+1:]
		end := strings.Index(rest, "`")
		if end < 0 {
			return ""
		}
		return rest[:end]
	}
	return ""
}

// PackageDocs mengembalikan isi markdown satu halaman usage. Nama harus
// berupa nama halaman sederhana tanpa pemisah path.
func (c *Catalog) PackageDocs(name, lang string) (string, error) {
	if !isSimpleName(name) {
		return "", fmt.Errorf("invalid package name %q", name)
	}
	if lang == "" {
		lang = "en"
	}
	known := false
	for _, candidate := range docLanguages {
		if lang == candidate {
			known = true
			break
		}
	}
	if !known {
		return "", fmt.Errorf("unsupported language %q (want en, id, jp, or zh)", lang)
	}
	path := filepath.Join(c.Root, "docs", "public", "usage", lang, name+".md")
	data, err := os.ReadFile(path)
	if err != nil {
		return "", fmt.Errorf("package %q documentation not available in language %q", name, lang)
	}
	return string(data), nil
}

func isSimpleName(name string) bool {
	if name == "" || strings.Contains(name, "/") || strings.Contains(name, "\\") || strings.Contains(name, "..") {
		return false
	}
	return filepath.Base(name) == name
}

// SearchHit adalah satu kecocokan pencarian dokumentasi.
type SearchHit struct {
	Package  string `json:"package"`
	Language string `json:"language"`
	Line     int    `json:"line"`
	Snippet  string `json:"snippet"`
}

// SearchDocs mencari substring case-insensitive pada halaman usage satu
// bahasa (default en), dibatasi jumlah hasil.
func (c *Catalog) SearchDocs(query, lang string, limit int) ([]SearchHit, error) {
	query = strings.TrimSpace(query)
	if query == "" {
		return nil, fmt.Errorf("search query is required")
	}
	if lang == "" {
		lang = "en"
	}
	if limit <= 0 || limit > 50 {
		limit = 50
	}
	dir := filepath.Join(c.Root, "docs", "public", "usage", lang)
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	lowerQuery := strings.ToLower(query)
	hits := make([]SearchHit, 0)
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".md") {
			continue
		}
		data, err := os.ReadFile(filepath.Join(dir, entry.Name()))
		if err != nil {
			continue
		}
		for i, line := range strings.Split(string(data), "\n") {
			if !strings.Contains(strings.ToLower(line), lowerQuery) {
				continue
			}
			snippet := strings.TrimSpace(line)
			if len(snippet) > 200 {
				snippet = snippet[:200] + "..."
			}
			hits = append(hits, SearchHit{
				Package:  strings.TrimSuffix(entry.Name(), ".md"),
				Language: lang,
				Line:     i + 1,
				Snippet:  snippet,
			})
			if len(hits) >= limit {
				return hits, nil
			}
		}
	}
	return hits, nil
}

// SkillInfo mendeskripsikan satu skill repo (.agents/skills/<dir>/SKILL.md).
type SkillInfo struct {
	Name        string `json:"name"`
	Description string `json:"description,omitempty"`
	Path        string `json:"path"`
}

// Skills mengembalikan daftar skill repo terurut nama. Direktori skill
// yang hilang menghasilkan daftar kosong, bukan error (salinan terinstal
// tanpa pohon repo tetap dapat melayani dokumentasi package).
func (c *Catalog) Skills() ([]SkillInfo, error) {
	dir := filepath.Join(c.Root, ".agents", "skills")
	entries, err := os.ReadDir(dir)
	if err != nil {
		if os.IsNotExist(err) {
			return []SkillInfo{}, nil
		}
		return nil, err
	}
	skills := make([]SkillInfo, 0, len(entries))
	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}
		rel := filepath.Join(".agents", "skills", entry.Name(), "SKILL.md")
		data, err := os.ReadFile(filepath.Join(c.Root, rel))
		if err != nil {
			continue
		}
		name, description := parseSkillFrontmatter(string(data))
		if name == "" {
			name = entry.Name()
		}
		skills = append(skills, SkillInfo{
			Name:        name,
			Description: description,
			Path:        filepath.ToSlash(rel),
		})
	}
	sort.Slice(skills, func(i, j int) bool { return skills[i].Name < skills[j].Name })
	return skills, nil
}

func parseSkillFrontmatter(content string) (name, description string) {
	lines := strings.Split(content, "\n")
	inFrontmatter := false
	for _, line := range lines {
		trimmed := strings.TrimSpace(line)
		if trimmed == "---" {
			if !inFrontmatter {
				inFrontmatter = true
				continue
			}
			break
		}
		if !inFrontmatter {
			continue
		}
		if strings.HasPrefix(trimmed, "name:") {
			name = strings.TrimSpace(strings.TrimPrefix(trimmed, "name:"))
		}
		if strings.HasPrefix(trimmed, "description:") {
			description = strings.TrimSpace(strings.TrimPrefix(trimmed, "description:"))
		}
	}
	return name, description
}

// SkillDocs mengembalikan isi satu SKILL.md berdasarkan nama direktori skill.
func (c *Catalog) SkillDocs(name string) (string, error) {
	if !isSimpleName(name) {
		return "", fmt.Errorf("invalid skill name %q", name)
	}
	path := filepath.Join(c.Root, ".agents", "skills", name, "SKILL.md")
	data, err := os.ReadFile(path)
	if err != nil {
		return "", fmt.Errorf("skill %q not found", name)
	}
	return string(data), nil
}
