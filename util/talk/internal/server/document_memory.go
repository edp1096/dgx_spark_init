package server

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"time"

	"sparktalk/internal/llm"
	"sparktalk/internal/workflows"
)

var errDocumentMemory = errors.New("모델 서버의 추론 메모리가 부족합니다. 출력 예약과 처리 묶음을 줄여도 처리할 수 없어 일시 중지했습니다. 완료된 결과는 보존됩니다. 다른 작업의 메모리가 확보된 뒤 재개할 수 있습니다")

type documentMemoryKey struct{}
type documentMemoryReservation struct{ cap, requested, maximum int }

func documentNoGeneratedOutput(result llm.StreamResult) bool {
	return result.Content == "" && result.Reasoning == "" && len(result.ToolCalls) == 0 && result.Usage.CompletionTokens == 0
}

func documentMemoryError(err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, errDocumentMemory) {
		return true
	}
	text := strings.ToLower(err.Error())
	return strings.Contains(text, `"noroom"`) || strings.Contains(text, "cuda out of memory") || strings.Contains(text, "cuda_error_out_of_memory")
}

// Shrink reservations after pre-output admission failures. A term-stage length
// failure can restore capacity up to its original request ceiling; a learned
// low-memory cap must not permanently prevent a larger decision from finishing.
// Each request is accounted for, and a reservation is never tried twice here.
func (s *Server) requestReviewedStage(ctx context.Context, run *workflows.Run, requestRun workflows.Run, u workflows.DocumentUnit, p workflows.DocumentProfile, stage string, started time.Time, baseElapsed int, custom ...documentStageRequest) (llm.StreamResult, *workflows.DocumentRequestAttempt, error) {
	floor := documentReviewReasoningReserve(requestRun) + 1024
	reservation := &documentMemoryReservation{cap: run.Document.MemoryOutputLimit}
	if reservation.cap > 0 {
		reservation.cap = max(reservation.cap, floor)
	}
	tried := map[int]bool{}
	for retry := 0; ; retry++ {
		if err := ctx.Err(); err != nil {
			return llm.StreamResult{}, nil, err
		}
		result, attempt, err := s.requestReviewedStageOnce(context.WithValue(ctx, documentMemoryKey{}, reservation), run, requestRun, u, p, stage, started, baseElapsed, custom...)
		memoryFailure := documentMemoryError(err)
		lengthFailure := len(custom) > 0 && errors.Is(err, llm.ErrOutputLimit) && result.FinishReason == "length"
		if (!memoryFailure && !lengthFailure) || attempt == nil {
			return result, attempt, err
		}
		tried[reservation.requested] = true
		next := min(reservation.maximum, reservation.requested*2)
		attempt.FailureKind = "output_reservation"
		if memoryFailure {
			attempt.FailureKind = "memory_capacity"
			next = max(floor, reservation.requested/2)
		}
		if retry >= 4 || next == reservation.requested || tried[next] || memoryFailure && (next >= reservation.requested || !documentNoGeneratedOutput(result)) || ctx.Err() != nil {
			if memoryFailure {
				return result, attempt, fmt.Errorf("%w: %w", errDocumentMemory, err)
			}
			return result, attempt, err
		}
		// Persist before another request; a crash/resume must retain both the
		// reduced reservation and the actual number of attempted calls.
		run.Document.MemoryOutputLimit = next
		if saveErr := s.db.SaveDocumentReviewProgress(run, attempt, nil, nil); saveErr != nil {
			return result, nil, saveErr
		}
		if run.Document.Calls >= run.Document.MaxCalls || run.Document.OutputTokens >= run.Document.MaxOutputTokens || baseElapsed+int(time.Since(started).Seconds()) >= run.Document.MaxSeconds {
			return result, nil, fmt.Errorf("task execution budget reached")
		}
		reservation.cap = next
	}
}
