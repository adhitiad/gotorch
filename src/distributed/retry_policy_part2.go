package distributed

import (
	"errors"
)

// EnsureRetryBudget memastikan budget retry tersedia untuk kunci tertentu.
func EnsureRetryBudget(budget *RetryBudget, key IdempotencyKey) error {
	if budget == nil {
		return nil
	}
	if !budget.CanRetry(key) {
		return errors.New("retry budget exhausted")
	}
	return nil
}

// ConsumeRetryBudget mengonsumsi satu budget retry untuk kunci tertentu.
func ConsumeRetryBudget(budget *RetryBudget, key IdempotencyKey) bool {
	if budget == nil {
		return true
	}
	return budget.Consume(key)
}

// RetryResultFromError membuat RetryResult dari error.
func RetryResultFromError(attempt int, err error) RetryResult {
	return RetryResult{
		Attempt:   attempt,
		Err:       err,
		Retryable: isRetryable(err),
	}
}

// ResetRetryBudget mengatur ulang budget retry untuk kunci tertentu.
func ResetRetryBudget(budget *RetryBudget, key IdempotencyKey) {
	if budget != nil {
		budget.Reset(key)
	}
}

// RemainingRetryBudget mengembalikan budget retry yang tersisa untuk kunci tertentu.
func RemainingRetryBudget(budget *RetryBudget, key IdempotencyKey) int {
	if budget == nil {
		return 0
	}
	return budget.Remaining(key)
}
