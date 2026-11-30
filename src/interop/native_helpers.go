package interop

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/training"
)

// NativeStatePayloadVersion adalah versi skema pembungkus untuk payload
// nn.StateDict. Format biner StateDict itu sendiri tetap tidak berubah.
const NativeStatePayloadVersion uint32 = 1

// MarshalNativeState membungkus StateDict dalam kontainer native berversi.
func MarshalNativeState(state *nn.StateDict, metadata map[string]string, limits NativeLimits) ([]byte, error) {
	if err := limits.Validate(); err != nil {
		return nil, err
	}
	if state == nil {
		return nil, fmt.Errorf("%w: nil state dict", errs.ErrInvalidArgument)
	}
	payload, err := state.MarshalBinary()
	if err != nil {
		return nil, err
	}
	return MarshalNative(NativeKindState, NativeStatePayloadVersion, payload, metadata, limits)
}

// WriteNativeStateFile menulis StateDict sebagai kontainer native secara atomik.
func WriteNativeStateFile(path string, state *nn.StateDict, metadata map[string]string, limits NativeLimits) error {
	data, err := MarshalNativeState(state, metadata, limits)
	if err != nil {
		return err
	}
	return writeNativeBytes(path, data)
}

// StateDict membongkar payload menjadi StateDict setelah memeriksa jenis dan
// versi skema pembungkus.
func (f *NativeFile) StateDict() (*nn.StateDict, error) {
	if f == nil {
		return nil, fmt.Errorf("%w: nil native file", errs.ErrInvalidArgument)
	}
	if f.Kind != NativeKindState {
		return nil, fmt.Errorf("%w: native kind %q is not a state dict", errs.ErrInvalidArgument, f.Kind)
	}
	if f.PayloadVersion != NativeStatePayloadVersion {
		return nil, fmt.Errorf("%w: state payload version %d, want %d", errs.ErrUnsupportedSerializationVersion, f.PayloadVersion, NativeStatePayloadVersion)
	}
	state := new(nn.StateDict)
	if err := state.UnmarshalBinary(f.Payload()); err != nil {
		_ = state.Close()
		return nil, err
	}
	return state, nil
}

// MarshalNativeCheckpoint membungkus training.Checkpoint dan mencatat versi
// payload yang sudah dideklarasikan checkpoint itu sendiri.
func MarshalNativeCheckpoint(checkpoint *training.Checkpoint, metadata map[string]string, limits NativeLimits) ([]byte, error) {
	if err := limits.Validate(); err != nil {
		return nil, err
	}
	if checkpoint == nil {
		return nil, fmt.Errorf("%w: nil checkpoint", errs.ErrInvalidArgument)
	}
	if checkpoint.Version == 0 {
		return nil, fmt.Errorf("%w: checkpoint payload version must be positive", errs.ErrInvalidArgument)
	}
	payload, err := checkpoint.MarshalBinary()
	if err != nil {
		return nil, err
	}
	return MarshalNative(NativeKindCheckpoint, checkpoint.Version, payload, metadata, limits)
}

// WriteNativeCheckpointFile menulis checkpoint sebagai kontainer native secara atomik.
func WriteNativeCheckpointFile(path string, checkpoint *training.Checkpoint, metadata map[string]string, limits NativeLimits) error {
	data, err := MarshalNativeCheckpoint(checkpoint, metadata, limits)
	if err != nil {
		return err
	}
	return writeNativeBytes(path, data)
}

// Checkpoint membongkar payload menjadi training.Checkpoint dan memeriksa bahwa
// versi pada header sama dengan versi di dalam payload.
func (f *NativeFile) Checkpoint() (*training.Checkpoint, error) {
	if f == nil {
		return nil, fmt.Errorf("%w: nil native file", errs.ErrInvalidArgument)
	}
	if f.Kind != NativeKindCheckpoint {
		return nil, fmt.Errorf("%w: native kind %q is not a checkpoint", errs.ErrInvalidArgument, f.Kind)
	}
	checkpoint := new(training.Checkpoint)
	if err := checkpoint.UnmarshalBinary(f.Payload()); err != nil {
		return nil, err
	}
	if checkpoint.Version != f.PayloadVersion {
		return nil, fmt.Errorf("%w: checkpoint wrapper version %d, payload version %d", errs.ErrUnsupportedSerializationVersion, f.PayloadVersion, checkpoint.Version)
	}
	return checkpoint, nil
}
