package cli

import (
	"fmt"
	"sort"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

const (
	// GroupCore memuat perintah umum seperti version dan help.
	GroupCore = "core"
	// GroupData memuat perintah data engine seperti tokenize.
	GroupData = "data"
	// GroupInspect memuat perintah diagnostics lingkungan dan model.
	GroupInspect = "inspect"
	// GroupRegistry memuat perintah registry model lokal.
	GroupRegistry = "registry"
	// GroupProfile memuat perintah profil execution plan dan metrik operasi.
	GroupProfile = "profile"

	// MaxGroups membatasi jumlah grup dalam satu registry.
	MaxGroups = 16
	// MaxCommands membatasi jumlah perintah dalam satu registry.
	MaxCommands = 64
)

// Command adalah metadata satu perintah. Registry tidak menyimpan handler;
// executable memetakan nama ke handler secara statis.
type Command struct {
	Name        string `json:"name"`
	Group       string `json:"group"`
	Description string `json:"description"`
}

// Validate memeriksa nama, grup dan deskripsi perintah.
func (c Command) Validate() error {
	if err := validateName(c.Name, "command name"); err != nil {
		return err
	}
	if err := validateName(c.Group, "command group"); err != nil {
		return err
	}
	if c.Description == "" || len(c.Description) > MaxDescriptionBytes {
		return fmt.Errorf("%w: description must be between 1 and %d bytes", errs.ErrInvalidArgument, MaxDescriptionBytes)
	}
	return nil
}

// Group merangkum perintah yang terdaftar dalam satu grup.
type Group struct {
	Name     string    `json:"name"`
	Commands []Command `json:"commands"`
}

// Registry menyimpan metadata perintah dengan akses aman untuk banyak goroutine.
type Registry struct {
	mu       sync.RWMutex
	commands map[string]Command
	groups   map[string]struct{}
}

// NewRegistry membuat registry kosong.
func NewRegistry() *Registry {
	return &Registry{commands: make(map[string]Command), groups: make(map[string]struct{})}
}

// Register menambahkan perintah. Nama duplikat ditolak dan jumlah grup serta
// perintah dibatasi agar bantuan tidak tumbuh tanpa batas.
func (r *Registry) Register(cmd Command) error {
	if r == nil {
		return fmt.Errorf("%w: nil CLI registry", errs.ErrInvalidArgument)
	}
	if err := cmd.Validate(); err != nil {
		return err
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if _, exists := r.commands[cmd.Name]; exists {
		return fmt.Errorf("%w: duplicate CLI command %q", errs.ErrInvalidArgument, cmd.Name)
	}
	if _, known := r.groups[cmd.Group]; !known && len(r.groups) >= MaxGroups {
		return fmt.Errorf("%w: CLI group limit %d exceeded", errs.ErrInvalidArgument, MaxGroups)
	}
	if len(r.commands) >= MaxCommands {
		return fmt.Errorf("%w: CLI command limit %d exceeded", errs.ErrInvalidArgument, MaxCommands)
	}
	r.commands[cmd.Name] = cmd
	r.groups[cmd.Group] = struct{}{}
	return nil
}

// Lookup mengembalikan salinan metadata perintah berdasarkan nama.
func (r *Registry) Lookup(name string) (Command, bool) {
	if r == nil {
		return Command{}, false
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	cmd, ok := r.commands[name]
	return cmd, ok
}

// CommandNames mengembalikan semua nama perintah dalam urutan terurut.
func (r *Registry) CommandNames() []string {
	if r == nil {
		return nil
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	return commandNamesLocked(r.commands)
}

// Groups mengembalikan grup beserta perintahnya dalam urutan terurut.
func (r *Registry) Groups() []Group {
	if r == nil {
		return nil
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	groupNames := make([]string, 0, len(r.groups))
	for name := range r.groups {
		groupNames = append(groupNames, name)
	}
	sort.Strings(groupNames)
	groups := make([]Group, 0, len(groupNames))
	for _, name := range groupNames {
		groups = append(groups, Group{Name: name, Commands: []Command{}})
	}
	for _, name := range commandNamesLocked(r.commands) {
		cmd := r.commands[name]
		for i := range groups {
			if groups[i].Name == cmd.Group {
				groups[i].Commands = append(groups[i].Commands, cmd)
				break
			}
		}
	}
	return groups
}

func commandNamesLocked(commands map[string]Command) []string {
	names := make([]string, 0, len(commands))
	for name := range commands {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}
