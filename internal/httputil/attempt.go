package httputil

import (
	"context"
	"net/http"
	"sync"
	"time"

	semconv "go.opentelemetry.io/otel/semconv/v1.43.0"
)

// The kinds of upstream attempt (aar.attempt.kind).
const (
	// AttemptFirst is the first send of a request.
	AttemptFirst = "first"
	// AttemptRetry is a send to the next credential after one failed.
	AttemptRetry = "retry"
	// AttemptFallback is a send to a fallback credential.
	AttemptFallback = "fallback"
)

type Attempts struct {
	mu         sync.Mutex
	nextKind   string
	nextReason string
	attempts   []attempt
}

type attempt struct {
	credential  string
	kind        string
	reason      string
	began       time.Time
	tunnel      tunnel // the way of the connection it was sent on
	reused      *bool  // that connection was a pooled one
	connWait    *time.Duration
	ttfb        *time.Duration
	status      int    // the provider's HTTP status, 0 without a response
	requestID   string // the provider's id of the request
	errType     string // the type of the error that left it without a response
	errText     string // that error's text
	retryReason string // why the next attempt followed it
	// throttleKind is the subtype of the provider's 429 this attempt ended
	// on -- what the failure was about (a per-minute window, a daily quota,
	// an exhausted budget), read from the response body by the caller. It
	// is a plain string here on purpose: this package does not own the
	// vocabulary (the router's classifier does), and "" means the attempt
	// ended on anything but a 429.
	throttleKind string
	// throttleCode and throttleMessage are the provider's own words from
	// the same body: its error code and message, kept beside the kind. They
	// are what a recovered 429 leaves behind -- a request a retry saved has
	// no saved body, so without them the history would say only "per_minute"
	// and lose what the provider actually said.
	throttleCode    string
	throttleMessage string
}

// Attempt is what a spend row keeps of one attempt.
type Attempt struct {
	Credential        string
	Exit              string
	Kind              string
	RetryReason       string
	Status            int
	UpstreamRequestID string
	ErrorType         string
	ErrorMessage      string
	// ThrottleKind is the subtype of the provider's 429 this attempt ended
	// on -- "per_minute", "daily_quota", "billing_cap" and the rest of the
	// classifier's vocabulary. It is "" for an attempt that ended on
	// anything else, and for a 429 whose body said nothing a rule
	// recognizes ("unknown" is the classifier's own value for that, and it
	// is kept as it is: a 429 nobody could classify is still a 429).
	ThrottleKind string
	// ThrottleCode and ThrottleMessage are the provider's own error code and
	// message for that 429, as the classifier read them. They are evidence
	// beside the kind, not a vocabulary: a provider may change them, and
	// they are what makes a recovered 429's row say what happened even
	// though its body was never saved.
	ThrottleCode    string
	ThrottleMessage string
	Began           time.Time
	Duration        time.Duration
	TTFB            *time.Duration
	Reused          *bool
	IsFinal         bool
}

// Stages is how a request's time divided around one of its attempts.
type Stages struct {
	// Retry is the first attempt's send to this one's: what the ones before it cost.
	Retry time.Duration
	// ConnWait is asking for a connection to having one.
	ConnWait *time.Duration
	// Reused is whether that connection was a pooled one.
	Reused *bool
	// TTFB is the request written to the first byte of the response.
	TTFB *time.Duration
	// ExitRTT and ExitConnect are the round trip to the exit and the exit's
	// connect to the provider, measured when the connection was opened.
	ExitRTT     *time.Duration
	ExitConnect *time.Duration
}

type attemptsKey struct{}

// WithAttempts returns ctx carrying a new, empty Attempts.
func WithAttempts(ctx context.Context) context.Context {
	return context.WithValue(ctx, attemptsKey{}, &Attempts{})
}

// AttemptsFrom returns the Attempts ctx carries, nil without one.
func AttemptsFrom(ctx context.Context) *Attempts {
	a, _ := ctx.Value(attemptsKey{}).(*Attempts)
	return a
}

// Next says why the attempt that follows happens: its kind (AttemptRetry or
// AttemptFallback) and the reason the one before it failed.
func (a *Attempts) Next(kind, reason string) {
	if a == nil {
		return
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	a.nextKind, a.nextReason = kind, reason
	if n := len(a.attempts); n > 0 && a.attempts[n-1].retryReason == "" {
		a.attempts[n-1].retryReason = reason
	}
}

// Begin records that an attempt is being sent to credential and returns its
// number from 1 (0 when there is nothing to number). Without a Next before
// it, the first is AttemptFirst and a later one AttemptRetry.
//
// The number is the attempt's address: it is what the transport writes the
// round trip to, and what the caller of a later report names, so an outcome
// is put on the attempt it belongs to by construction rather than by looking
// the attempt up afterwards.
func (a *Attempts) Begin(credential string) int {
	return a.begin(credential, true)
}

// Resend records an attempt that continues an earlier one to the same
// credential: a loop-gate restart, a Gemini long-decode follow-up. It returns
// the new attempt's number.
//
// The resend is an upstream call of its own, so it is an attempt of its own:
// its answer, and a 429 it carries, belong to it and are recorded on it. It
// is not the cascade's next attempt, though -- the kind and the reason Next
// is holding belong to the credential the cascade moves on to -- so this
// attempt does not take them.
func (a *Attempts) Resend(credential string) int {
	return a.begin(credential, false)
}

// begin records an attempt and returns its number. takeNext says whether the
// attempt takes the kind and the reason Next is holding.
func (a *Attempts) begin(credential string, takeNext bool) int {
	if a == nil {
		return 0
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	kind, reason := a.nextKind, a.nextReason
	if !takeNext {
		kind, reason = "", ""
	}
	if kind == "" {
		kind = AttemptFirst
		if len(a.attempts) > 0 {
			kind = AttemptRetry
		}
	}
	a.attempts = append(a.attempts, attempt{credential: credential, kind: kind, reason: reason, began: time.Now()})
	if takeNext {
		a.nextKind, a.nextReason = "", ""
	}
	return len(a.attempts)
}

// Count is the number of attempts sent.
func (a *Attempts) Count() int {
	if a == nil {
		return 0
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	return len(a.attempts)
}

// Exit is the exit of the last attempt sent to credential, "" without one.
func (a *Attempts) Exit(credential string) string {
	if a == nil {
		return ""
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	for i := len(a.attempts) - 1; i >= 0; i-- {
		if a.attempts[i].credential == credential {
			return a.attempts[i].tunnel.exit
		}
	}
	return ""
}

// Stages is the stages of the last attempt sent to credential, false without one.
func (a *Attempts) Stages(credential string) (Stages, bool) {
	if a == nil {
		return Stages{}, false
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	for i := len(a.attempts) - 1; i >= 0; i-- {
		if at := a.attempts[i]; at.credential == credential {
			return Stages{
				Retry:       at.began.Sub(a.attempts[0].began),
				ConnWait:    at.connWait,
				Reused:      at.reused,
				TTFB:        at.ttfb,
				ExitRTT:     at.tunnel.exitRTT,
				ExitConnect: at.tunnel.exitConnect,
			}, true
		}
	}
	return Stages{}, false
}

// List is every attempt in the order sent. The request ended at end, and
// credential is the one that served it.
func (a *Attempts) List(credential string, end time.Time) []Attempt {
	if a == nil {
		return nil
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	final := -1
	for i, at := range a.attempts {
		if at.credential == credential {
			final = i
		}
	}
	list := make([]Attempt, 0, len(a.attempts))
	for i, at := range a.attempts {
		until := end
		if i+1 < len(a.attempts) {
			until = a.attempts[i+1].began
		}
		list = append(list, Attempt{
			Credential:        at.credential,
			Exit:              at.tunnel.exit,
			Kind:              at.kind,
			RetryReason:       at.retryReason,
			Status:            at.status,
			UpstreamRequestID: at.requestID,
			ErrorType:         at.errType,
			ErrorMessage:      at.errText,
			ThrottleKind:      at.throttleKind,
			ThrottleCode:      at.throttleCode,
			ThrottleMessage:   at.throttleMessage,
			Began:             at.began,
			Duration:          max(until.Sub(at.began), 0),
			TTFB:              at.ttfb,
			Reused:            at.reused,
			IsFinal:           i == final,
		})
	}
	return list
}

// Throttle records what the provider's 429 on the attempt with that number
// said: the subtype that decides the ban, and the provider's own code and
// message from the same body (the router's 429 classifier). The code and
// message are kept beside the kind because a recovered 429 leaves no saved
// body -- the row still has to say what the provider actually said.
//
// The attempt is named by its number, the number Begin gave it: the caller
// knows which attempt it is reporting, and says so. Nothing here looks the
// attempt up by credential and nothing here checks the attempt's status --
// the caller has the 429 in hand, and the attempt it names is the one that
// carried it. A status check would drop the case this is here for: a
// provider that hides a rate limit in the body of a 200 (a stream that says
// "too many tokens per minute" after a 200) is a 429 the router read out of
// the body, and the attempt's status stays the 200 the provider answered.
//
// A kind on an attempt that carried no 429 would be a lie in the spend row,
// so the decision is the caller's: it only calls this for a 429 it
// classified. The classifier's own "unknown" is a kind of a 429 (a body
// nobody could read), not of a 502, and it is kept as it is.
func (a *Attempts) Throttle(number int, kind, code, message string) {
	if a == nil || kind == "" {
		return
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if number < 1 || number > len(a.attempts) {
		return
	}
	attempt := &a.attempts[number-1]
	attempt.throttleKind = kind
	attempt.throttleCode = code
	attempt.throttleMessage = message
}

// current is the attempt in flight and its number from 1, 0 before the first Begin.
func (a *Attempts) current() (int, attempt) {
	if a == nil {
		return 0, attempt{}
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if len(a.attempts) == 0 {
		return 0, attempt{}
	}
	return len(a.attempts), a.attempts[len(a.attempts)-1]
}

// observed adds what a round trip of attempt number learned. Of several
// round trips (an embeddings fan-out) the first measured values stay.
func (a *Attempts) observed(number int, way tunnel, reused *bool, connWait, ttfb *time.Duration) {
	if a == nil {
		return
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if number < 1 || number > len(a.attempts) {
		return
	}
	at := &a.attempts[number-1]
	if way != (tunnel{}) {
		at.tunnel = way
	}
	if at.reused == nil {
		at.reused = reused
	}
	if at.connWait == nil {
		at.connWait = connWait
	}
	if at.ttfb == nil {
		at.ttfb = ttfb
	}
}

// result adds how a round trip of attempt number ended. Of several round
// trips a failed one stays.
func (a *Attempts) result(number int, resp *http.Response, err error) {
	if a == nil {
		return
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if number < 1 || number > len(a.attempts) {
		return
	}
	at := &a.attempts[number-1]
	if at.errType != "" || at.status >= http.StatusBadRequest {
		return
	}
	switch {
	case err != nil:
		at.status, at.requestID = 0, ""
		at.errType, at.errText = semconv.ErrorType(err).Value.AsString(), bounded(err.Error(), maxErrorMessage)
	case resp != nil:
		at.status, at.requestID = resp.StatusCode, upstreamRequestID(resp)
	}
}
