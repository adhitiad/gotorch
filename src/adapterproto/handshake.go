package adapterproto

import (
	"fmt"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/polyglot"
)

func advertisementToWire(adv polyglot.Advertisement) *advertisementWire {
	ops := make([]operationWire, 0, len(adv.Operations))
	for _, op := range adv.Operations {
		ops = append(ops, operationWire{Name: op.Name, Level: string(op.Level)})
	}
	return &advertisementWire{
		AdapterID:             adv.AdapterID,
		Language:              string(adv.Language),
		ProtocolVersion:       adv.ProtocolVersion,
		ImplementationVersion: adv.ImplementationVersion,
		Operations:            ops,
	}
}

func advertisementFromWire(wire *advertisementWire) (polyglot.Advertisement, error) {
	if wire == nil {
		return polyglot.Advertisement{}, fmt.Errorf("%w: missing advertisement", errs.ErrInvalidArgument)
	}
	ops := make([]polyglot.OperationCapability, 0, len(wire.Operations))
	for _, op := range wire.Operations {
		ops = append(ops, polyglot.OperationCapability{Name: op.Name, Level: polyglot.IntegrationLevel(op.Level)})
	}
	return polyglot.Advertisement{
		AdapterID:             wire.AdapterID,
		Language:              polyglot.Language(wire.Language),
		ProtocolVersion:       wire.ProtocolVersion,
		ImplementationVersion: wire.ImplementationVersion,
		Operations:            ops,
	}, nil
}

// validPropagationID memeriksa tenant/correlation ID propagasi dengan
// aturan yang sama seperti observability.Validate (UTF-8 valid, tanpa
// spasi di tepi, tanpa karakter kontrol, ≤128 byte) — bukan charset
// token protokol. Tenant ID sah menurut identity.TenantID dapat
// mengandung '/', ':' , spasi internal, atau huruf non-ASCII, dan
// propagasi tidak boleh menolaknya.
func validPropagationID(value string) bool {
	if value == "" || len(value) > 128 {
		return false
	}
	if !utf8.ValidString(value) || strings.TrimSpace(value) != value {
		return false
	}
	for _, r := range value {
		if unicode.IsControl(r) {
			return false
		}
	}
	return true
}

// validRequestID memeriksa identitas idempotensi panggilan: token
// berbatas 1..128 byte.
func validRequestID(id string) bool {
	if id == "" || len(id) > 128 {
		return false
	}
	for i := 0; i < len(id); i++ {
		c := id[i]
		ok := c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' || c == '.' || c == '_' || c == '-'
		if !ok {
			return false
		}
	}
	return true
}
