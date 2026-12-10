package httputil

import (
	"context"
	"errors"
	"net/http"
	"strconv"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// said is what an attempt says of itself, without when it was sent.
func said(a attempt) attempt {
	return attempt{credential: a.credential, kind: a.kind, reason: a.reason, tunnel: tunnel{exit: a.tunnel.exit}}
}

func TestAttempts_KindsReasonsAndExits(t *testing.T) {
	ctx := WithAttempts(context.Background())
	attempts := AttemptsFrom(ctx)
	number, _ := attempts.current()
	assert.Zero(t, number, "nothing sent yet")
	assert.Zero(t, attempts.Count())

	attempts.Begin("cred-a")
	number, current := attempts.current()
	assert.Equal(t, 1, number)
	assert.Equal(t, attempt{credential: "cred-a", kind: AttemptFirst}, said(current))
	attempts.observed(number, tunnel{exit: "exit-a"}, nil, nil, nil)

	attempts.Next(AttemptRetry, "rate_limit")
	attempts.Begin("cred-b")
	number, current = attempts.current()
	assert.Equal(t, 2, number)
	assert.Equal(t, attempt{credential: "cred-b", kind: AttemptRetry, reason: "rate_limit"}, said(current))

	attempts.Begin("cred-c")
	_, current = attempts.current()
	assert.Equal(t, attempt{credential: "cred-c", kind: AttemptRetry}, said(current), "a later attempt without a Next is a retry, and the reason is not carried over")

	attempts.Next(AttemptFallback, "server_error")
	attempts.Begin("cred-a")
	number, current = attempts.current()
	assert.Equal(t, attempt{credential: "cred-a", kind: AttemptFallback, reason: "server_error"}, said(current))
	attempts.observed(number, tunnel{exit: "exit-z"}, nil, nil, nil)
	attempts.observed(number, tunnel{}, nil, nil, nil)
	attempts.observed(99, tunnel{exit: "nowhere"}, nil, nil, nil)

	assert.Equal(t, 4, attempts.Count())
	assert.Equal(t, "exit-z", attempts.Exit("cred-a"), "the last attempt on the credential")
	assert.Empty(t, attempts.Exit("cred-b"), "it named no exit")
	assert.Empty(t, attempts.Exit("never-tried"))
}

func TestAttempts_Stages(t *testing.T) {
	attempts := AttemptsFrom(WithAttempts(context.Background()))
	_, ok := attempts.Stages("cred-a")
	assert.False(t, ok, "nothing sent yet")

	attempts.Begin("cred-a")
	time.Sleep(15 * time.Millisecond)
	attempts.Next(AttemptRetry, "server_error")
	attempts.Begin("cred-b")

	first, ok := attempts.Stages("cred-a")
	require.True(t, ok)
	assert.Zero(t, first.Retry, "nothing before the first attempt")
	assert.Nil(t, first.ConnWait)
	assert.Nil(t, first.Reused)
	assert.Nil(t, first.TTFB)
	assert.Nil(t, first.ExitRTT)
	assert.Nil(t, first.ExitConnect)

	wait, firstByte, later := 3*time.Millisecond, 40*time.Millisecond, time.Second
	pooled, dialed, rtt, connect := true, false, 50*time.Millisecond, 9*time.Millisecond
	attempts.observed(2, tunnel{exit: "exit-a", exitRTT: &rtt, exitConnect: &connect}, &pooled, &wait, &firstByte)
	attempts.observed(2, tunnel{}, &dialed, &later, &later)
	second, ok := attempts.Stages("cred-b")
	require.True(t, ok)
	assert.GreaterOrEqual(t, second.Retry, 15*time.Millisecond, "what the first attempt cost")
	assert.Equal(t, &wait, second.ConnWait, "an attempt of several round trips keeps the first's times")
	assert.Equal(t, &firstByte, second.TTFB)
	assert.Equal(t, &pooled, second.Reused)
	assert.Equal(t, &rtt, second.ExitRTT, "a round trip that says nothing of the way leaves it")
	assert.Equal(t, &connect, second.ExitConnect)

	_, ok = attempts.Stages("never-tried")
	assert.False(t, ok)
}

func TestAttempts_List(t *testing.T) {
	attempts := AttemptsFrom(WithAttempts(context.Background()))
	assert.Empty(t, attempts.List("cred-a", time.Now()), "nothing sent yet")
	answer := func(status int) *http.Response {
		return &http.Response{StatusCode: status, Header: http.Header{"X-Request-Id": {"req-" + strconv.Itoa(status)}}}
	}

	attempts.Begin("cred-a")
	attempts.result(1, answer(http.StatusTooManyRequests), nil)
	time.Sleep(15 * time.Millisecond)
	attempts.Next(AttemptRetry, "rate_limit")
	attempts.Next(AttemptRetry, "auth_error")
	attempts.Begin("cred-b")
	attempts.result(2, nil, errors.New("no answer"))
	attempts.result(2, answer(http.StatusOK), nil)
	attempts.Next(AttemptFallback, "network_error")
	attempts.Begin("cred-a")
	firstByte, pooled := 40*time.Millisecond, true
	attempts.observed(3, tunnel{exit: "exit-a"}, &pooled, nil, &firstByte)
	attempts.result(3, answer(http.StatusOK), nil)
	attempts.result(3, answer(http.StatusBadGateway), nil)
	attempts.result(3, answer(http.StatusOK), nil)
	attempts.result(99, answer(http.StatusOK), nil)

	began := func(n int) time.Time { return attempts.attempts[n].began }
	end := began(2).Add(time.Second)
	list := attempts.List("cred-a", end)
	require.Len(t, list, 3)
	assert.Equal(t, Attempt{
		Credential: "cred-a", Kind: AttemptFirst, RetryReason: "rate_limit", Status: http.StatusTooManyRequests,
		UpstreamRequestID: "req-429", Began: began(0), Duration: began(1).Sub(began(0)),
	}, list[0], "the reason it was first left for stays")
	assert.GreaterOrEqual(t, list[0].Duration, 15*time.Millisecond, "until the next attempt was sent")
	assert.Equal(t, Attempt{
		Credential: "cred-b", Kind: AttemptRetry, RetryReason: "network_error",
		ErrorType: "*errors.errorString", ErrorMessage: "no answer",
		Began: began(1), Duration: began(2).Sub(began(1)),
	}, list[1], "no answer, and a later round trip's does not replace that")
	assert.Equal(t, Attempt{
		Credential: "cred-a", Exit: "exit-a", Kind: AttemptFallback, Status: http.StatusBadGateway, UpstreamRequestID: "req-502",
		Began: began(2), Duration: time.Second, TTFB: &firstByte, Reused: &pooled, IsFinal: true,
	}, list[2], "the last attempt on the serving credential; of its round trips the failed one stays")

	for _, at := range attempts.List("never-tried", began(0)) {
		assert.False(t, at.IsFinal)
		assert.GreaterOrEqual(t, at.Duration, time.Duration(0), "an end before the attempt is no negative time")
	}
}

func TestAttempts_NilRecordsNothing(t *testing.T) {
	attempts := AttemptsFrom(context.Background())
	assert.Nil(t, attempts)
	attempts.Next(AttemptRetry, "rate_limit")
	attempts.Begin("cred-a")
	attempts.observed(1, tunnel{exit: "exit-a"}, nil, nil, nil)
	attempts.result(1, &http.Response{StatusCode: http.StatusOK}, nil)
	assert.Nil(t, attempts.List("cred-a", time.Now()))
	number, _ := attempts.current()
	assert.Zero(t, number)
	assert.Zero(t, attempts.Count())
	assert.Empty(t, attempts.Exit("cred-a"))
	_, ok := attempts.Stages("cred-a")
	assert.False(t, ok)
}

// The 429's kind belongs to the attempt that carried the 429: the spend row
// keeps one row an attempt, and the attempt is what tells a per-minute window
// from a daily quota in the history -- the status alone cannot, they are both
// a 429.
//
// The attempt is named by its number, the one Begin gave it: the caller
// knows which attempt it is reporting, so the kind lands there by
// construction and not by a lookup that could find another attempt.
func TestAttempts_ThrottleKindLandsOnTheNamedAttempt(t *testing.T) {
	attempts := AttemptsFrom(WithAttempts(context.Background()))
	first := attempts.Begin("cred-a")
	attempts.result(first, &http.Response{StatusCode: http.StatusTooManyRequests, Header: http.Header{}}, nil)
	attempts.Next(AttemptRetry, "rate_limit")
	second := attempts.Begin("cred-b")
	attempts.result(second, &http.Response{StatusCode: http.StatusOK, Header: http.Header{}}, nil)

	attempts.Throttle(first, "daily_quota", "QuotaExceeded", "Too many tokens per day")

	list := attempts.List("cred-b", time.Now())
	require.Len(t, list, 2)
	assert.Equal(t, "daily_quota", list[0].ThrottleKind, "the attempt that carried the 429")
	assert.Equal(t, "QuotaExceeded", list[0].ThrottleCode, "the provider's code travels with the kind")
	assert.Equal(t, "Too many tokens per day", list[0].ThrottleMessage, "and so does its message")
	assert.Empty(t, list[1].ThrottleKind, "the attempt that did not")
	assert.Empty(t, list[1].ThrottleCode)
	assert.Empty(t, list[1].ThrottleMessage)
}

// A 429 the router read out of the body of a 200 -- a stream that says "too
// many tokens per minute" after a 200 -- belongs to the attempt that
// answered 200: the kind is put on the attempt the caller names, and the
// attempt's status stays the 200 the provider answered.
func TestAttempts_ThrottleKindOnAnAttemptThatAnswered200(t *testing.T) {
	attempts := AttemptsFrom(WithAttempts(context.Background()))
	number := attempts.Begin("cred-a")
	attempts.result(number, &http.Response{StatusCode: http.StatusOK, Header: http.Header{}}, nil)

	attempts.Throttle(number, "per_minute", "", "")

	list := attempts.List("cred-a", time.Now())
	require.Len(t, list, 1)
	assert.Equal(t, http.StatusOK, list[0].Status, "the provider's own status stays")
	assert.Equal(t, "per_minute", list[0].ThrottleKind, "the kind the router read out of the body")
}

// A kind for an attempt that does not exist is not put on another one, and an
// empty kind is not a kind.
func TestAttempts_ThrottleKindNeedsAnAttempt(t *testing.T) {
	attempts := AttemptsFrom(WithAttempts(context.Background()))
	number := attempts.Begin("cred-a")
	attempts.result(number, &http.Response{StatusCode: http.StatusTooManyRequests, Header: http.Header{}}, nil)

	attempts.Throttle(0, "per_minute", "", "")
	attempts.Throttle(99, "per_minute", "", "")
	attempts.Throttle(number, "", "code", "message")

	list := attempts.List("cred-a", time.Now())
	require.Len(t, list, 1)
	assert.Empty(t, list[0].ThrottleKind)
	assert.Empty(t, list[0].ThrottleCode)
	assert.Empty(t, list[0].ThrottleMessage)
}

// A resend continues an earlier attempt to the same credential: it is an
// attempt of its own, with a number of its own, and it does not take the kind
// and the reason the cascade is holding for the credential it moves on to.
func TestAttempts_ResendIsAnAttemptOfItsOwn(t *testing.T) {
	attempts := AttemptsFrom(WithAttempts(context.Background()))
	attempts.Begin("cred-a")
	attempts.Next(AttemptRetry, "rate_limit")

	resent := attempts.Resend("cred-a")

	assert.Equal(t, 2, resent)
	_, current := attempts.current()
	assert.Equal(t, attempt{credential: "cred-a", kind: AttemptRetry}, said(current),
		"the resend takes no kind and no reason of its own")

	// The cascade's next credential still takes the held kind and reason.
	assert.Equal(t, 3, attempts.Begin("cred-b"))
	_, current = attempts.current()
	assert.Equal(t, attempt{credential: "cred-b", kind: AttemptRetry, reason: "rate_limit"}, said(current))
}
