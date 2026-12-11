package observability

import (
	"context"
	"errors"
)

func (s *Span) finish(err error, category ErrorCategory, useCategory bool) {
	if s == nil || !s.ended.CompareAndSwap(false, true) {
		return
	}
	if s.noop || !s.stage.Valid() {
		return
	}
	if s.tracer == nil || s.tracer.Recorder == nil {
		return
	}
	effective := err
	if effective == nil && s.ctx != nil {
		effective = s.ctx.Err()
	}
	endedAt := s.tracer.now()
	if endedAt.Before(s.startedAt) {
		endedAt = s.startedAt
	}
	record := SpanRecord{
		Stage:       s.stage,
		Trace:       s.trace,
		Correlation: s.correlation,
		StartedAt:   s.startedAt,
		EndedAt:     endedAt,
		HasDeadline: s.hasDeadline,
		Deadline:    s.deadline,
	}
	if d := endedAt.Sub(s.startedAt); d > 0 {
		record.Duration = d
	}
	switch {
	case effective == nil:
		record.Phase = PhaseFinish
		record.ErrorCategory = ErrorCategoryNone
	case errors.Is(effective, context.Canceled):
		record.Phase = PhaseCancelled
		record.ErrorCategory = ErrorCategoryCancelled
		if useCategory {
			record.ErrorCategory = category
		}
	default:
		record.Phase = PhaseError
		record.ErrorCategory = Classify(effective)
		if useCategory {
			record.ErrorCategory = category
		}
		if errors.Is(effective, context.DeadlineExceeded) {
			record.DeadlineExceeded = true
		}
	}
	s.record(record)
}

// record memanggil recorder dengan pengaman panic terhitung.
func (s *Span) record(rec SpanRecord) {
	defer func() {
		if recover() != nil {
			s.tracer.panics.Add(1)
		}
	}()
	s.tracer.Recorder.RecordSpan(rec)
}
