package shader

import (
	"encoding/binary"
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

// ValidateSPIRV memeriksa struktur biner SPIR-V hasil emitter: header, batas
// instruksi, entry point "main" GLCompute, LocalSize, dan dekorasi
// descriptor set/binding. Ini bukan validasi semantik lengkap pengganti
// spirv-val; driver Vulkan tetap memvalidasi modul saat pembuatan pipeline.
func ValidateSPIRV(data []byte) error {
	if len(data) < 20 {
		return fmt.Errorf("%w: SPIR-V module shorter than header", errs.ErrInvalidArgument)
	}
	if len(data)%4 != 0 {
		return fmt.Errorf("%w: SPIR-V module size %d is not a word multiple", errs.ErrInvalidArgument, len(data))
	}
	words := make([]uint32, len(data)/4)
	for i := range words {
		words[i] = binary.LittleEndian.Uint32(data[i*4:])
	}
	if words[0] != spvMagic {
		return fmt.Errorf("%w: bad SPIR-V magic 0x%08x", errs.ErrInvalidArgument, words[0])
	}
	if words[1] != spvVersion {
		return fmt.Errorf("%w: unexpected SPIR-V version 0x%08x", errs.ErrInvalidArgument, words[1])
	}
	bound := words[3]
	if bound == 0 || bound == 1 {
		return fmt.Errorf("%w: invalid SPIR-V bound %d", errs.ErrInvalidArgument, bound)
	}

	var (
		hasCapability  bool
		hasMemoryModel bool
		hasMain        bool
		hasLocalSize   bool
		hasFunction    bool
		hasBinding     bool
		localSize      [3]uint32
	)
	for i := 5; i < len(words); {
		head := words[i]
		wordCount := int(head >> 16)
		opcode := uint16(head & 0xffff)
		if wordCount == 0 {
			return fmt.Errorf("%w: zero word count at word %d", errs.ErrInvalidArgument, i)
		}
		if i+wordCount > len(words) {
			return fmt.Errorf("%w: instruction at word %d overruns module", errs.ErrInvalidArgument, i)
		}
		ops := words[i+1 : i+wordCount]
		switch opcode {
		case spvOpCapability:
			hasCapability = true
		case spvOpMemoryModel:
			if len(ops) != 2 {
				return fmt.Errorf("%w: malformed OpMemoryModel", errs.ErrInvalidArgument)
			}
			hasMemoryModel = true
		case spvOpEntryPoint:
			// Operand: <exec model> <entry id> <name...> <interface...>.
			if len(ops) < 3 {
				return fmt.Errorf("%w: malformed OpEntryPoint", errs.ErrInvalidArgument)
			}
			name, consumed, err := decodeSPVString(ops[2:])
			if err != nil {
				return err
			}
			if ops[0] == spvExecModelGLCompute && name == "main" && consumed <= len(ops)-2 {
				hasMain = true
			}
		case spvOpExecutionMode:
			if len(ops) >= 5 && ops[1] == spvExecModeLocalSize {
				localSize = [3]uint32{ops[2], ops[3], ops[4]}
				if localSize[0] == 0 || localSize[1] == 0 || localSize[2] == 0 {
					return fmt.Errorf("%w: zero LocalSize dimension", errs.ErrInvalidArgument)
				}
				hasLocalSize = true
			}
		case spvOpFunction:
			hasFunction = true
		case spvOpDecorate:
			if len(ops) >= 2 && (ops[1] == spvDecBinding || ops[1] == spvDecDescriptorSet) {
				hasBinding = true
			}
		}
		i += wordCount
	}
	if !hasCapability {
		return fmt.Errorf("%w: SPIR-V module has no OpCapability", errs.ErrInvalidArgument)
	}
	if !hasMemoryModel {
		return fmt.Errorf("%w: SPIR-V module has no OpMemoryModel", errs.ErrInvalidArgument)
	}
	if !hasMain {
		return fmt.Errorf("%w: SPIR-V module has no GLCompute entry point \"main\"", errs.ErrInvalidArgument)
	}
	if !hasLocalSize {
		return fmt.Errorf("%w: SPIR-V module has no LocalSize execution mode", errs.ErrInvalidArgument)
	}
	if !hasFunction {
		return fmt.Errorf("%w: SPIR-V module has no function", errs.ErrInvalidArgument)
	}
	if !hasBinding {
		return fmt.Errorf("%w: SPIR-V module has no buffer binding decorations", errs.ErrInvalidArgument)
	}
	return nil
}

func decodeSPVString(words []uint32) (string, int, error) {
	raw := make([]byte, 0, len(words)*4)
	for _, w := range words {
		for shift := 0; shift < 32; shift += 8 {
			b := byte(w >> uint(shift))
			if b == 0 {
				return string(raw), len(raw)/4 + 1, nil
			}
			raw = append(raw, b)
		}
	}
	return "", 0, fmt.Errorf("%w: unterminated SPIR-V string literal", errs.ErrInvalidArgument)
}

// SPIRVLocalSize mengekstrak LocalSize dari modul yang sudah divalidasi.
func SPIRVLocalSize(data []byte) ([3]uint32, error) {
	if err := ValidateSPIRV(data); err != nil {
		return [3]uint32{}, err
	}
	words := make([]uint32, len(data)/4)
	for i := range words {
		words[i] = binary.LittleEndian.Uint32(data[i*4:])
	}
	for i := 5; i < len(words); {
		head := words[i]
		wordCount := int(head >> 16)
		opcode := uint16(head & 0xffff)
		if opcode == spvOpExecutionMode && wordCount >= 6 && words[i+2] == spvExecModeLocalSize {
			return [3]uint32{words[i+3], words[i+4], words[i+5]}, nil
		}
		i += wordCount
	}
	return [3]uint32{}, fmt.Errorf("%w: LocalSize not found", errs.ErrInvalidArgument)
}
