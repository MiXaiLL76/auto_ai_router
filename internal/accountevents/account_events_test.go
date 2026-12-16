package accountevents

import (
	"bytes"
	"context"
	"encoding/json"
	"log/slog"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestEventKeyIsCredential(t *testing.T) {
	ev := &Event{Credential: "openai-prod-1"}
	assert.Equal(t, []byte("openai-prod-1"), ev.Key())
}

// No-broker smoke test: the publisher must construct, queue reports and
// shut down without panicking (delivery fails into the retry queue, which
// is the expected degradation when Kafka is down).
func TestPublisherConstructAndReportWithoutBroker(t *testing.T) {
	cfg := &config.AccountEventsConfig{Enabled: true, Topic: "account-events"}
	kafkaCfg := &config.KafkaConfig{
		Enabled:          true,
		Brokers:          []string{"127.0.0.1:1"},
		ClientID:         "test",
		LogQueueSize:     100,
		LogBatchSize:     10,
		LogFlushInterval: 50 * time.Millisecond,
		LogWorkers:       1,
	}
	p, err := New(cfg, kafkaCfg, slog.Default())
	require.NoError(t, err, "kafka client construction must not fail without a broker")

	for i := 0; i < 3; i++ {
		p.Report("cred-1", "openai", "gpt-4o", 429, 45, "status 429", 429, "per_minute")
	}
	p.Report("cred-2", "openai", "gpt-4o", 200, 0, "", 200, "")

	shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	// With no broker the flush may hit the shutdown deadline — that is the
	// expected degradation, not a construction failure.
	_ = p.Shutdown(shutdownCtx)
	_ = bytes.MinRead
}

// Contract lock with the worker's consumer: these JSON keys are what the
// healthcheck-service model.Report decodes. Changing a tag here breaks the
// wire format both sides must agree on.
func TestEventJSONContract(t *testing.T) {
	ev := &Event{
		Credential:        "openai-prod-1",
		Provider:          "openai",
		Model:             "gpt-4o",
		StatusCode:        429,
		RetryAfterSeconds: 45,
		Error:             "status 429",
		ThrottleKind:      "per_minute",
		EventID:           "ev-1",
		Timestamp:         1700000000,
	}
	raw, err := json.Marshal(ev)
	require.NoError(t, err)

	var decoded map[string]json.RawMessage
	require.NoError(t, json.Unmarshal(raw, &decoded))
	for _, k := range []string{"credential", "provider", "model", "status_code",
		"retry_after_seconds", "error", "throttle_kind", "event_id", "timestamp"} {
		_, ok := decoded[k]
		assert.True(t, ok, "event field %q must be present", k)
	}
	assert.Equal(t, "429", string(decoded["status_code"]))
	assert.Equal(t, `"per_minute"`, string(decoded["throttle_kind"]))
}

// ThrottleKind rides as an optional key: a worker that does not know it keeps
// decoding the event exactly as before, and an event without a kind (every
// non-429) must not grow the key at all -- an empty string would be one more
// case for the worker to distinguish from "absent".
func TestNewEventThrottleKind(t *testing.T) {
	withKind := NewEvent("cred", "bedrock", "claude", 429, 0, "", 429, "daily_quota")
	assert.Equal(t, "daily_quota", withKind.ThrottleKind)
	assert.NotEmpty(t, withKind.EventID)
	raw, err := json.Marshal(withKind)
	require.NoError(t, err)
	assert.Contains(t, string(raw), `"throttle_kind":"daily_quota"`)

	without := NewEvent("cred", "openai", "gpt-4o", 200, 0, "", 200, "")
	raw, err = json.Marshal(without)
	require.NoError(t, err)
	assert.NotContains(t, string(raw), "throttle_kind")
}

// A zero retry_after is "no hint supplied", not "ban for 0 seconds": omitempty
// keeps the key out of the wire format entirely. This is what lets an
// attempt_timeout event still be reported when attempt_timeout_ban opted the
// credential out locally, without the health worker reading a zero-length ban
// into it.
func TestNewEventRetryAfterOmittedWhenZero(t *testing.T) {
	optedOut := NewEvent("cred", "openai", "gpt-4o", 408, 0, "attempt_timeout", 408, "")
	raw, err := json.Marshal(optedOut)
	require.NoError(t, err)
	assert.NotContains(t, string(raw), `"retry_after_seconds"`)
	assert.Contains(t, string(raw), `"error":"attempt_timeout"`)

	withHint := NewEvent("cred", "openai", "gpt-4o", 408, 3, "attempt_timeout", 408, "")
	raw, err = json.Marshal(withHint)
	require.NoError(t, err)
	assert.Contains(t, string(raw), `"retry_after_seconds":3`)
}

func TestNewEventGroupFields(t *testing.T) {
	ev := NewEvent("cred", "openai", "gpt-4o", 408, 30, "attempt_timeout", 408, "",
		GroupInfo{
			Name:       "lithos",
			Members:    []GroupMember{{Credential: "cred", Provider: "openai"}, {Credential: "cred-2", Provider: "anthropic"}},
			BanAll:     true,
			BanSeconds: 300,
		})
	raw, err := json.Marshal(ev)
	require.NoError(t, err)
	for _, fragment := range []string{
		`"group":"lithos"`,
		`"group_members":[{"credential":"cred","provider":"openai"},{"credential":"cred-2","provider":"anthropic"}]`,
		`"group_ban_all":true`,
		`"group_attempt_timeout_ban_seconds":300`,
	} {
		assert.Contains(t, string(raw), fragment)
	}

	// An ungrouped event must not grow group keys: older workers ignore unknown
	// fields, but an empty group object would be a new case for them.
	plain := NewEvent("cred", "openai", "gpt-4o", 408, 30, "attempt_timeout", 408, "")
	raw, err = json.Marshal(plain)
	require.NoError(t, err)
	assert.NotContains(t, string(raw), "group")
}
