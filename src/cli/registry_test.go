package cli_test

import (
	"errors"
	"fmt"
	"testing"

	"github.com/adhitiad/gotorch/src/cli"
	"github.com/adhitiad/gotorch/src/errs"
)

func newTestRegistry(t *testing.T) *cli.Registry {
	t.Helper()
	reg := cli.NewRegistry()
	for _, cmd := range []cli.Command{
		{Name: "version", Group: cli.GroupCore, Description: "Show version"},
		{Name: "tokenize", Group: cli.GroupData, Description: "Encode text"},
		{Name: "help", Group: cli.GroupCore, Description: "Show help"},
	} {
		if err := reg.Register(cmd); err != nil {
			t.Fatal(err)
		}
	}
	return reg
}

func TestRegistryLookupAndOrder(t *testing.T) {
	reg := newTestRegistry(t)
	if names := reg.CommandNames(); fmt.Sprint(names) != "[help tokenize version]" {
		t.Fatalf("CommandNames = %v", names)
	}
	cmd, ok := reg.Lookup("version")
	if !ok || cmd.Group != cli.GroupCore {
		t.Fatalf("Lookup(version) = %+v, %v", cmd, ok)
	}
	cmd.Name = "changed"
	again, _ := reg.Lookup("version")
	if again.Name != "version" {
		t.Fatal("Lookup returned an aliased command")
	}
	if _, ok := reg.Lookup("missing"); ok {
		t.Fatal("unknown command was found")
	}
}

func TestRegistryGroups(t *testing.T) {
	groups := newTestRegistry(t).Groups()
	if len(groups) != 2 || groups[0].Name != cli.GroupCore || groups[1].Name != cli.GroupData {
		t.Fatalf("Groups = %+v", groups)
	}
	if len(groups[0].Commands) != 2 || groups[0].Commands[0].Name != "help" {
		t.Fatalf("core commands = %+v", groups[0].Commands)
	}
	groups[0].Commands[0].Name = "changed"
	if again := newTestRegistry(t).Groups(); again[0].Commands[0].Name != "help" {
		t.Fatal("Groups returned an aliased command")
	}
}

func TestRegistryRejectsBadCommands(t *testing.T) {
	reg := cli.NewRegistry()
	cases := []cli.Command{
		{Name: "", Group: cli.GroupCore, Description: "x"},
		{Name: "Bad", Group: cli.GroupCore, Description: "x"},
		{Name: "ok", Group: "", Description: "x"},
		{Name: "ok", Group: cli.GroupCore, Description: ""},
	}
	for _, cmd := range cases {
		if err := reg.Register(cmd); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("Register(%+v) error = %v; want ErrInvalidArgument", cmd, err)
		}
	}
	if err := reg.Register(cli.Command{Name: "ok", Group: cli.GroupCore, Description: "x"}); err != nil {
		t.Fatal(err)
	}
	if err := reg.Register(cli.Command{Name: "ok", Group: cli.GroupCore, Description: "duplicate"}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("duplicate Register error = %v; want ErrInvalidArgument", err)
	}
}

func TestRegistryLimits(t *testing.T) {
	reg := cli.NewRegistry()
	for i := 0; i < cli.MaxCommands; i++ {
		name := fmt.Sprintf("cmd-%02d", i)
		if err := reg.Register(cli.Command{Name: name, Group: cli.GroupCore, Description: "x"}); err != nil {
			t.Fatalf("Register(%q): %v", name, err)
		}
	}
	if err := reg.Register(cli.Command{Name: "extra", Group: cli.GroupCore, Description: "x"}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("limit error = %v; want ErrInvalidArgument", err)
	}
	groupReg := cli.NewRegistry()
	for i := 0; i < cli.MaxGroups; i++ {
		name := fmt.Sprintf("group-%02d", i)
		if err := groupReg.Register(cli.Command{Name: fmt.Sprintf("cmd-%02d", i), Group: name, Description: "x"}); err != nil {
			t.Fatalf("Register group %q: %v", name, err)
		}
	}
	if err := groupReg.Register(cli.Command{Name: "extra", Group: "too-many", Description: "x"}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("group limit error = %v; want ErrInvalidArgument", err)
	}
}

func TestNilRegistry(t *testing.T) {
	var reg *cli.Registry
	if err := reg.Register(cli.Command{Name: "ok", Group: cli.GroupCore, Description: "x"}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil Register error = %v; want ErrInvalidArgument", err)
	}
	if _, ok := reg.Lookup("ok"); ok {
		t.Fatal("nil registry returned a command")
	}
	if names := reg.CommandNames(); names != nil {
		t.Fatalf("nil registry names = %v; want nil", names)
	}
	if groups := reg.Groups(); groups != nil {
		t.Fatalf("nil registry groups = %v; want nil", groups)
	}
}

func ExampleNewRegistry() {
	reg := cli.NewRegistry()
	if err := reg.Register(cli.Command{Name: "version", Group: cli.GroupCore, Description: "Show version"}); err != nil {
		panic(err)
	}
	fmt.Println(reg.CommandNames())
	// Output: [version]
}
