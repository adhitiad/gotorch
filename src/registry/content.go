package registry

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"sort"
)

// ContentID mengembalikan identitas konten deterministik dari entry.
// Nilai ini diturunkan dari metadata dan digest artefak; ini identitas integritas,
// bukan autentikasi identitas atau tanda tangan.
func (e Entry) ContentID() (string, error) {
	if err := e.Validate(); err != nil {
		return "", err
	}
	type art struct {
		Path   string `json:"path"`
		Digest string `json:"digest"`
	}
	arts := make([]art, 0, len(e.Artifacts))
	for _, a := range e.Artifacts {
		arts = append(arts, art{Path: a.Path, Digest: a.Digest})
	}
	sort.Slice(arts, func(i, j int) bool {
		if arts[i].Path == arts[j].Path {
			return arts[i].Digest < arts[j].Digest
		}
		return arts[i].Path < arts[j].Path
	})
	payload := struct {
		Name      string `json:"name"`
		Version   string `json:"version"`
		Revision  string `json:"revision,omitempty"`
		Manifest  string `json:"manifest,omitempty"`
		Artifacts []art  `json:"artifacts"`
	}{Name: e.Name, Version: e.Version, Revision: e.Revision, Manifest: e.Manifest, Artifacts: arts}
	b, err := json.Marshal(payload)
	if err != nil {
		return "", fmt.Errorf("encode content id: %w", err)
	}
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:]), nil
}
