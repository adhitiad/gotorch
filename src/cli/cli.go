// Package cli mendefinisikan kontrak keluaran dan grup perintah yang stabil
// untuk executable GoTorch. Paket ini tidak menjalankan perintah dan tidak
// memuat kode dari luar biner.
package cli

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

const (
	// SchemaVersion adalah versi envelope keluaran. Perubahan field wajib
	// menaikkan nilai ini dan memperbarui kontrak di docs/CLI_CONTRACT.md.
	SchemaVersion = 1

	// FormatText dan FormatJSON adalah dua format keluaran yang didukung.
	FormatText = "text"
	FormatJSON = "json"

	// MaxCommandBytes membatasi panjang nama perintah dan grup.
	MaxCommandBytes = 64
	// MaxDescriptionBytes membatasi panjang deskripsi perintah.
	MaxDescriptionBytes = 256

	// ExitOK, ExitError dan ExitUsage adalah kode keluar proses.
	ExitOK    = 0
	ExitError = 1
	ExitUsage = 2
)

// Format menentukan penyajian keluaran perintah.
type Format string

const (
	// TextFormat menyajikan envelope sebagai baris ringkas dan blok JSON.
	TextFormat Format = FormatText
	// JSONFormat menyajikan envelope sebagai satu baris JSON yang deterministik.
	JSONFormat Format = FormatJSON
)

// ParseFormat mengubah nama format menjadi Format. Nama tidak peka huruf besar.
func ParseFormat(name string) (Format, error) {
	switch lowerASCII(name) {
	case FormatText:
		return TextFormat, nil
	case FormatJSON:
		return JSONFormat, nil
	default:
		return "", fmt.Errorf("%w: unknown output format %q", errs.ErrInvalidArgument, name)
	}
}

// Validate memeriksa apakah format termasuk himpunan yang didukung.
func (f Format) Validate() error {
	_, err := ParseFormat(string(f))
	return err
}

// String mengembalikan nama format kanonik.
func (f Format) String() string { return string(f) }

// Status menyatakan hasil eksekusi sebuah perintah.
type Status string

const (
	// StatusOK menandakan perintah berhasil dan Error harus kosong.
	StatusOK Status = "ok"
	// StatusError menandakan perintah gagal dan Error wajib diisi.
	StatusError Status = "error"
)

// Validate memeriksa apakah status termasuk himpunan yang didukung.
func (s Status) Validate() error {
	switch s {
	case StatusOK, StatusError:
		return nil
	default:
		return fmt.Errorf("%w: unknown status %q", errs.ErrInvalidArgument, s)
	}
}

// ErrorCode adalah penggolong kesalahan yang stabil untuk konsumen JSON.
type ErrorCode string

const (
	// CodeInvalidArgument menandakan argumen atau format salah.
	CodeInvalidArgument ErrorCode = "invalid_argument"
	// CodeUnknownCommand menandakan nama perintah tidak terdaftar.
	CodeUnknownCommand ErrorCode = "unknown_command"
	// CodeExecution menandakan kegagalan saat perintah dijalankan.
	CodeExecution ErrorCode = "execution_failed"
)

// Validate memeriksa apakah kode kesalahan termasuk himpunan yang didukung.
func (c ErrorCode) Validate() error {
	switch c {
	case CodeInvalidArgument, CodeUnknownCommand, CodeExecution:
		return nil
	default:
		return fmt.Errorf("%w: unknown error code %q", errs.ErrInvalidArgument, c)
	}
}

// Error adalah detail kesalahan yang ikut dikirim dalam envelope.
type Error struct {
	Code    ErrorCode `json:"code"`
	Message string    `json:"message"`
}

// Validate memeriksa kode dan pesan kesalahan.
func (e Error) Validate() error {
	if err := e.Code.Validate(); err != nil {
		return err
	}
	if e.Message == "" || len(e.Message) > MaxDescriptionBytes {
		return fmt.Errorf("%w: error message must be between 1 and %d bytes", errs.ErrInvalidArgument, MaxDescriptionBytes)
	}
	return nil
}

// Envelope adalah pembungkus keluaran bersama untuk semua perintah.
type Envelope struct {
	SchemaVersion int    `json:"schema_version"`
	Command       string `json:"command"`
	Status        Status `json:"status"`
	Data          any    `json:"data,omitempty"`
	Error         *Error `json:"error,omitempty"`
}

// NewEnvelope membuat envelope hasil sukses untuk sebuah perintah.
func NewEnvelope(command string, data any) (Envelope, error) {
	env := Envelope{SchemaVersion: SchemaVersion, Command: command, Status: StatusOK, Data: data}
	return env, env.Validate()
}

// NewErrorEnvelope membuat envelope hasil gagal untuk sebuah perintah.
func NewErrorEnvelope(command string, code ErrorCode, message string) (Envelope, error) {
	env := Envelope{
		SchemaVersion: SchemaVersion,
		Command:       command,
		Status:        StatusError,
		Error:         &Error{Code: code, Message: message},
	}
	return env, env.Validate()
}

// Validate memeriksa versi, nama perintah, status dan isi envelope.
func (e Envelope) Validate() error {
	if e.SchemaVersion != SchemaVersion {
		return fmt.Errorf("%w: unsupported CLI schema version %d", errs.ErrUnsupportedSerializationVersion, e.SchemaVersion)
	}
	if err := validateName(e.Command, "command"); err != nil {
		return err
	}
	if err := e.Status.Validate(); err != nil {
		return err
	}
	switch e.Status {
	case StatusOK:
		if e.Error != nil {
			return fmt.Errorf("%w: successful envelope must not carry an error", errs.ErrInvalidArgument)
		}
	case StatusError:
		if e.Error == nil {
			return fmt.Errorf("%w: failed envelope requires an error", errs.ErrInvalidArgument)
		}
		if err := e.Error.Validate(); err != nil {
			return err
		}
		if e.Data != nil {
			return fmt.Errorf("%w: failed envelope must not carry data", errs.ErrInvalidArgument)
		}
	}
	return nil
}

// ExitCode memetakan envelope ke kode keluar proses. Envelope yang tidak
// valid (termasuk gagal tanpa Error) tidak pernah dipetakan ke ExitOK.
func ExitCode(e Envelope) int {
	if err := e.Validate(); err != nil {
		return ExitError
	}
	if e.Status != StatusError || e.Error == nil {
		return ExitOK
	}
	switch e.Error.Code {
	case CodeInvalidArgument, CodeUnknownCommand:
		return ExitUsage
	default:
		return ExitError
	}
}

func lowerASCII(value string) string {
	buf := []byte(value)
	for i := range buf {
		if buf[i] >= 'A' && buf[i] <= 'Z' {
			buf[i] += 'a' - 'A'
		}
	}
	return string(buf)
}

func validateName(name, field string) error {
	if name == "" || len(name) > MaxCommandBytes {
		return fmt.Errorf("%w: %s must be between 1 and %d bytes", errs.ErrInvalidArgument, field, MaxCommandBytes)
	}
	for i := 0; i < len(name); i++ {
		c := name[i]
		letter := c >= 'a' && c <= 'z'
		digit := c >= '0' && c <= '9'
		if !letter && !digit && c != '-' {
			return fmt.Errorf("%w: %s %q contains an invalid character", errs.ErrInvalidArgument, field, name)
		}
	}
	if name[0] < 'a' || name[0] > 'z' {
		return fmt.Errorf("%w: %s %q must start with a letter", errs.ErrInvalidArgument, field, name)
	}
	return nil
}
