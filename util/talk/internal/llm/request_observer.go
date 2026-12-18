package llm

import "context"

type requestObserverKey struct{}

// WithRequestObserver observes the serialized request body, excluding transport
// credentials. The observer receives a copy and cannot alter the sent payload.
func WithRequestObserver(ctx context.Context, observer func([]byte)) context.Context {
	return context.WithValue(ctx, requestObserverKey{}, observer)
}

type tokenObserverKey struct{}

// WithTokenObserver enables early loop detection on the pinned TensorFold
// DeepSeek server, which can defer text chunks while still emitting token IDs.
// Token events aren't text, and must never be included in the transcript.
func WithTokenObserver(ctx context.Context, observer func([]uint32) error) context.Context {
	return context.WithValue(ctx, tokenObserverKey{}, observer)
}
