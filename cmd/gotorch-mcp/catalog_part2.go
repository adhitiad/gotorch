package main

import (
	"fmt"
	"path/filepath"
	"strings"
)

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
	data, err := readBoundedCatalogFile(path)
	if err != nil {
		return "", fmt.Errorf("skill %q not found", name)
	}
	return string(data), nil
}
