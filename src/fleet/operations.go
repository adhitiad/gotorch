package fleet

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

func validPayloadDigest(digest string) bool {
	hexPart := strings.TrimPrefix(digest, "sha256:")
	if len(hexPart) != 64 {
		return false
	}
	for _, r := range hexPart {
		if !(r >= '0' && r <= '9' || r >= 'a' && r <= 'f') {
			return false
		}
	}
	return true
}

func operationFingerprint(instanceKey, operationKind, payloadDigest string) string {
	sum := sha256.Sum256([]byte(instanceKey + "|" + operationKind + "|" + payloadDigest))
	return hex.EncodeToString(sum[:])
}

func (c *FailureCoordinator) evictCompletedLocked() bool {
	for i, operationID := range c.opOrder {
		record := c.operations[operationID]
		if record != nil && record.completed {
			delete(c.operations, operationID)
			c.opOrder = append(c.opOrder[:i], c.opOrder[i+1:]...)
			return true
		}
	}
	return false
}

// BeginOperation mendaftarkan satu operasi idempoten. Penelpon pertama
// menerima Execute; panggilan ulang dengan operationID+payload sama
// menerima Duplicate=true dan tidak boleh mengeksekusi efek samping
// lagi. operationID yang sama dengan payload berbeda adalah konflik.
func (c *FailureCoordinator) BeginOperation(ctx context.Context, clusterID, groupID, instanceID, operationID, operationKind, payloadDigest string) (OperationPermit, error) {
	if err := checkContext(ctx); err != nil {
		return OperationPermit{}, err
	}
	if !validID(clusterID) || !validID(groupID) || !validID(instanceID) || !validID(operationID) {
		return OperationPermit{}, fmt.Errorf("%w: invalid cluster, group, instance, or operation id", errs.ErrInvalidArgument)
	}
	if !validCapabilityToken(operationKind, 64) {
		return OperationPermit{}, fmt.Errorf("%w: invalid operation kind %q", errs.ErrInvalidArgument, operationKind)
	}
	if !validPayloadDigest(payloadDigest) {
		return OperationPermit{}, fmt.Errorf("%w: payload digest must be sha256 hex", errs.ErrInvalidArgument)
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.beginOperationLocked(clusterID, groupID, instanceID, operationID, operationKind, payloadDigest)
}

func (c *FailureCoordinator) beginOperationLocked(clusterID, groupID, instanceID, operationID, operationKind, payloadDigest string) (OperationPermit, error) {
	instanceKey := enrollmentKey(clusterID, groupID, instanceID)
	fingerprint := operationFingerprint(instanceKey, operationKind, payloadDigest)
	if existing, ok := c.operations[operationID]; ok {
		if existing.fingerprint != fingerprint {
			return OperationPermit{}, fmt.Errorf("%w: operation %q reused with different payload", ErrOperationConflict, operationID)
		}
		return OperationPermit{
			OperationID: operationID, Duplicate: true,
			Completed: existing.completed, ResultDigest: existing.resultDigest,
		}, nil
	}
	if len(c.operations) >= c.maxOperations {
		if !c.evictCompletedLocked() {
			return OperationPermit{}, fmt.Errorf("%w: operation ledger full with in-progress operations", errs.ErrResourceExhausted)
		}
	}
	c.operations[operationID] = &operationRecord{fingerprint: fingerprint, instanceKey: instanceKey}
	c.opOrder = append(c.opOrder, operationID)
	return OperationPermit{OperationID: operationID}, nil
}

// CompleteOperation menandai operasi selesai dengan digest hasilnya.
// Panggilan ulang dengan hasil sama bersifat idempoten; hasil berbeda
// untuk operationID yang sama adalah konflik.
func (c *FailureCoordinator) CompleteOperation(ctx context.Context, operationID, resultDigest string) (OperationPermit, error) {
	if err := checkContext(ctx); err != nil {
		return OperationPermit{}, err
	}
	if !validID(operationID) || !validPayloadDigest(resultDigest) {
		return OperationPermit{}, fmt.Errorf("%w: invalid operation id or result digest", errs.ErrInvalidArgument)
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	permit, err := c.completeOperationLocked(operationID, resultDigest)
	if err != nil {
		return OperationPermit{}, err
	}
	return permit, nil
}

func (c *FailureCoordinator) completeOperationLocked(operationID, resultDigest string) (OperationPermit, error) {
	record, ok := c.operations[operationID]
	if !ok {
		return OperationPermit{}, fmt.Errorf("%w: operation %q", ErrOperationNotFound, operationID)
	}
	if record.completed {
		if record.resultDigest != resultDigest {
			return OperationPermit{}, fmt.Errorf("%w: operation %q already completed with different result", ErrOperationConflict, operationID)
		}
		return OperationPermit{OperationID: operationID, Duplicate: true, Completed: true, ResultDigest: resultDigest}, nil
	}
	record.completed = true
	record.resultDigest = resultDigest
	return OperationPermit{OperationID: operationID, Completed: true, ResultDigest: resultDigest}, nil
}
