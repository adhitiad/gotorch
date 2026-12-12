package cli

import (
	"encoding/json"
	"fmt"
	"io"

	"github.com/adhitiad/gotorch/src/errs"
)

// Write menulis envelope ke w dalam format yang diminta. Keluaran JSON selalu
// satu baris diakhiri newline; keluaran text memakai baris ringkas diikuti blok
// JSON untuk data. Tidak ada penulisan parsial sebelum validasi selesai.
func Write(w io.Writer, format Format, env Envelope) error {
	if w == nil {
		return fmt.Errorf("%w: nil output writer", errs.ErrInvalidArgument)
	}
	if err := format.Validate(); err != nil {
		return err
	}
	// Kanonikase format: Validate menerima varian huruf besar (“JSON”)
	// lewat ParseFormat, tetapi perbandingan format harus memakai bentuk
	// kanonik agar tidak jatuh senyap ke jalur teks.
	canonical, err := ParseFormat(string(format))
	if err != nil {
		return err
	}
	format = canonical
	if err := env.Validate(); err != nil {
		return err
	}
	if format == JSONFormat {
		return writeJSON(w, env)
	}
	if env.Data != nil {
		if _, err := json.Marshal(env.Data); err != nil {
			return fmt.Errorf("%w: cannot encode CLI data: %v", errs.ErrInvalidArgument, err)
		}
	}
	return writeText(w, env)
}

func writeJSON(w io.Writer, env Envelope) error {
	encoded, err := json.Marshal(env)
	if err != nil {
		return fmt.Errorf("%w: cannot encode CLI envelope: %v", errs.ErrInvalidArgument, err)
	}
	if _, err := fmt.Fprintf(w, "%s\n", encoded); err != nil {
		return fmt.Errorf("%w: cannot write CLI envelope: %v", errs.ErrInvalidArgument, err)
	}
	return nil
}

func writeText(w io.Writer, env Envelope) error {
	if _, err := fmt.Fprintf(w, "schema_version: %d\ncommand: %s\nstatus: %s\n",
		env.SchemaVersion, env.Command, env.Status); err != nil {
		return fmt.Errorf("%w: cannot write CLI envelope: %v", errs.ErrInvalidArgument, err)
	}
	if env.Error != nil {
		if _, err := fmt.Fprintf(w, "error.code: %s\nerror.message: %s\n",
			env.Error.Code, env.Error.Message); err != nil {
			return fmt.Errorf("%w: cannot write CLI error: %v", errs.ErrInvalidArgument, err)
		}
	}
	if env.Data == nil {
		return nil
	}
	encoded, err := json.MarshalIndent(env.Data, "", "  ")
	if err != nil {
		return fmt.Errorf("%w: cannot encode CLI data: %v", errs.ErrInvalidArgument, err)
	}
	if _, err := fmt.Fprintf(w, "data:\n%s\n", encoded); err != nil {
		return fmt.Errorf("%w: cannot write CLI data: %v", errs.ErrInvalidArgument, err)
	}
	return nil
}
