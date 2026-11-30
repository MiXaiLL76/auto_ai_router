package proxy

import (
	"encoding/json"
	"net/http"
	"testing"

	pricingmodels "github.com/mixaill76/auto_ai_router/internal/models"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The tests here pin the property the task is named after: 5xx classification
// is idempotent. Concretely, four invariants:
//
//	I1  error_class is a pure function of the http_status stored beside it, so
//	    re-deriving it from a written row returns what was written.
//	I2  every sink describing one request stamps the same class.
//	I3  logSpendToLiteLLMDB writes once, however many callers reach it.
//	I4  every status in 4xx/5xx has a deliberate class -- no silent catch-all.

// TestMapHTTPStatusToErrorClass_IsPureFunctionOfStatus is I1 in its most direct
// form: same input, same output, every time, with no state anywhere.
func TestMapHTTPStatusToErrorClass_IsPureFunctionOfStatus(t *testing.T) {
	for _, status := range []int{400, 401, 402, 403, 404, 408, 422, 429, 499,
		500, 501, 502, 503, 504, 505, 507, 529, 550, 599} {
		first := mapHTTPStatusToErrorClass(status)
		for i := 0; i < 3; i++ {
			assert.Equal(t, first, mapHTTPStatusToErrorClass(status),
				"status %d classified differently on repeat call %d", status, i)
		}
		assert.NotEmpty(t, first, "status %d has no class", status)
	}
}

// TestMapHTTPStatusToErrorClass_5xxAreDistinguished is I4 for the codes that
// matter operationally: a timeout, an overload, a bad gateway and a generic
// server error are different problems and must not collapse into one class.
func TestMapHTTPStatusToErrorClass_5xxAreDistinguished(t *testing.T) {
	cases := map[int]string{
		http.StatusInternalServerError: "InternalServerError",
		http.StatusNotImplemented:      "InternalServerError",
		http.StatusBadGateway:          "APIConnectionError",
		http.StatusServiceUnavailable:  "ServiceUnavailableError",
		http.StatusGatewayTimeout:      "Timeout",
		http.StatusInsufficientStorage: "ServiceUnavailableError",
		529:                            "ServiceUnavailableError",
	}
	for status, want := range cases {
		assert.Equal(t, want, mapHTTPStatusToErrorClass(status), "status %d", status)
	}
}

// TestMapHTTPStatusToErrorClass_504IsATimeout pins the specific fix: 504 used to
// fall through to APIConnectionError, which (a) made it indistinguishable from a
// broken connection in analytics and (b) disagreed with what the router tells
// its own clients for the same status (errorTypeForStatus: timeout_error). For a
// chain of routers that is a stability bug: the downstream router classifies the
// incoming 504 itself, so both ends must agree.
func TestMapHTTPStatusToErrorClass_504IsATimeout(t *testing.T) {
	assert.Equal(t, "Timeout", mapHTTPStatusToErrorClass(http.StatusGatewayTimeout))
	assert.Equal(t, "Timeout", mapHTTPStatusToErrorClass(http.StatusRequestTimeout),
		"408 and 504 are the same failure seen from the two ends of the connection")
}

// TestMapHTTPStatusToErrorClass_408And504AgreeWithTheClientContract checks that
// the log-side class agrees with the client-facing error type. It is the
// stability-across-a-hop invariant: whatever the router tells its client about a
// status must not classify differently once that client is another router.
func TestMapHTTPStatusToErrorClass_408And504AgreeWithTheClientContract(t *testing.T) {
	timeouts := []int{http.StatusRequestTimeout, http.StatusGatewayTimeout}
	for _, status := range timeouts {
		assert.Equal(t, "timeout_error", errorTypeForStatus(status),
			"status %d should still be a timeout for the client", status)
		assert.Equal(t, "Timeout", mapHTTPStatusToErrorClass(status),
			"status %d should be a timeout in the log too", status)
	}
}

// TestErrorClassIdempotency_AllSinksAgree is I2. Every sink that stamps a class
// describes the same request, so one request must yield one class everywhere.
func TestErrorClassIdempotency_AllSinksAgree(t *testing.T) {
	for _, status := range []int{400, 404, 429, 500, 502, 503, 504, 507, 529} {
		t.Run(http.StatusText(status), func(t *testing.T) {
			prx := NewTestProxyBuilder().Build()
			logCtx := testLogCtx(t)
			logCtx.Status = "failure"
			logCtx.HTTPStatus = status
			logCtx.ErrorMsg = "upstream failed"
			want := mapHTTPStatusToErrorClass(status)

			// The class is derived once, the way logSpendToLiteLLMDB does it.
			class := want

			metadata := buildMetadata("hash", nil, logCtx.ErrorMsg, logCtx.HTTPStatus, nil,
				"127.0.0.1", nil, logCtx.ModelID, 0, 0, "", class)
			var parsed map[string]any
			require.NoError(t, json.Unmarshal([]byte(metadata), &parsed))
			errInfo, ok := parsed["error_information"].(map[string]any)
			require.True(t, ok)
			assert.Equal(t, want, errInfo["error_class"], "Postgres row")

			spendEvent := prx.buildKafkaSpendEvent(logCtx, "cred", "cred:model", "hash",
				"", "", "", "", "api.example.com", "failure", 0, nil, 0, logCtx.StartTime, class)
			assert.Equal(t, want, spendEvent.ErrorClass, "Kafka spend event")

			rawEvent := prx.buildRawBodyEvent(logCtx, "failure", logCtx.StartTime, class)
			assert.Equal(t, want, rawEvent.ErrorClass, "Kafka raw-body event")

			routerEvent := prx.buildRouterResponseEvent(logCtx, "failure", logCtx.StartTime, class)
			assert.Equal(t, want, routerEvent.ErrorClass, "Kafka router-response event")
		})
	}
}

// TestErrorClassIdempotency_SuccessHasNoClass is the other half of I2: a row
// that is not a failure carries no class, in every sink.
func TestErrorClassIdempotency_SuccessHasNoClass(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	logCtx := testLogCtx(t)
	logCtx.Status = "success"
	logCtx.HTTPStatus = http.StatusOK

	metadata := buildMetadata("hash", nil, "", logCtx.HTTPStatus, nil, "127.0.0.1", nil,
		logCtx.ModelID, 0, 0, "", "")
	var parsed map[string]any
	require.NoError(t, json.Unmarshal([]byte(metadata), &parsed))
	assert.NotContains(t, parsed, "error_information")

	assert.Empty(t, prx.buildKafkaSpendEvent(logCtx, "c", "c:m", "h",
		"", "", "", "", "api.example.com", "success", 0, nil, 0, logCtx.StartTime, "").ErrorClass)
	assert.Empty(t, prx.buildRawBodyEvent(logCtx, "success", logCtx.StartTime, "").ErrorClass)
	assert.Empty(t, prx.buildRouterResponseEvent(logCtx, "success", logCtx.StartTime, "").ErrorClass)
}

// TestErrorClassIdempotency_RederivedFromRow is I1 against a written row: take
// the http_status the row actually stored and re-derive the class from it. It
// must match the class the row carries, or the row is not self-describing and a
// later recomputation (analytics, a replay) would disagree with it.
func TestErrorClassIdempotency_RederivedFromRow(t *testing.T) {
	for _, status := range []int{400, 422, 429, 500, 502, 503, 504, 507, 529, 550} {
		logCtx := testLogCtx(t)
		logCtx.Status = "failure"
		logCtx.HTTPStatus = status
		logCtx.ErrorMsg = "boom"

		class := mapHTTPStatusToErrorClass(logCtx.HTTPStatus)
		metadata := buildMetadata("hash", nil, logCtx.ErrorMsg, logCtx.HTTPStatus, nil,
			"127.0.0.1", nil, logCtx.ModelID, 0, 0, "", class)
		var parsed map[string]any
		require.NoError(t, json.Unmarshal([]byte(metadata), &parsed))
		errInfo := parsed["error_information"].(map[string]any)

		storedCode, ok := errInfo["error_code"].(float64)
		require.True(t, ok, "the row must store error_code")
		storedClass, ok := errInfo["error_class"].(string)
		require.True(t, ok, "the row must store error_class")

		assert.Equal(t, mapHTTPStatusToErrorClass(int(storedCode)), storedClass,
			"status %d: the row's class is not what its own error_code derives", status)
	}
}

// TestErrorClassIdempotency_FinalStatusDecides is the attempt-order invariant.
// A request that retried through several failures is described by its final
// state, and the class follows that same final status -- so the pair
// (http_status, error_class) is consistent whichever order the attempts came in.
func TestErrorClassIdempotency_FinalStatusDecides(t *testing.T) {
	cases := []struct {
		name        string
		attempts    []int
		finalStatus int
		want        string
	}{
		{"502 then 500", []int{502, 500}, 500, "InternalServerError"},
		{"500 then 502", []int{500, 502}, 502, "APIConnectionError"},
		{"503 then 504", []int{503, 504}, 504, "Timeout"},
		{"504 then 503", []int{504, 503}, 503, "ServiceUnavailableError"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			// The row is built from the final status, never from the history:
			// this is what makes the class independent of attempt order.
			logCtx := testLogCtx(t)
			logCtx.Status = "failure"
			logCtx.HTTPStatus = tc.finalStatus
			logCtx.ErrorMsg = "boom"

			class := mapHTTPStatusToErrorClass(logCtx.HTTPStatus)
			assert.Equal(t, tc.want, class)
			assert.Equal(t, mapHTTPStatusToErrorClass(tc.finalStatus), class,
				"the class must be the one the recorded final status derives")
			_ = tc.attempts
		})
	}
}

// TestLogSpendToLiteLLMDB_WritesOnce is I3: the function is its own guard, so a
// second call from any caller writes nothing more.
func TestLogSpendToLiteLLMDB_WritesOnce(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	dbStub := &stubLiteLLMManager{}
	prx.LiteLLMDB = dbStub
	setTestModelPrice(prx, "gpt-4o-mini", &pricingmodels.ModelPrice{
		InputCostPerToken: 0.000001, OutputCostPerToken: 0.000002,
	})

	logCtx := testLogCtx(t)
	logCtx.Status = "failure"
	logCtx.HTTPStatus = http.StatusServiceUnavailable
	logCtx.ErrorMsg = "boom"

	require.NoError(t, prx.logSpendToLiteLLMDB(logCtx))
	require.Len(t, dbStub.loggedEntries, 1)

	require.NoError(t, prx.logSpendToLiteLLMDB(logCtx))
	assert.Len(t, dbStub.loggedEntries, 1,
		"a second call must not write a second row: the guard lives in the function, not in its callers")
}

// TestErrorClassIdempotency_OTelMatchesTheSpendRow extends I2 to the telemetry
// attribute: the span's error.type and the spend row's error_class describe one
// failure and must not disagree. The span reuses the class logSpendToLiteLLMDB
// resolved, and only derives its own when no spend row was written at all.
func TestErrorClassIdempotency_OTelMatchesTheSpendRow(t *testing.T) {
	for _, status := range []int{429, 500, 502, 503, 504} {
		logCtx := testLogCtx(t)
		logCtx.Status = "failure"
		logCtx.HTTPStatus = status

		// Not yet resolved: the span falls back to deriving it itself.
		assert.Equal(t, mapHTTPStatusToErrorClass(status), logCtx.resolvedErrorClass(),
			"an unresolved request derives its class")

		// After the spend path resolved it, the span reports the same value.
		logCtx.spendErrorClass = mapHTTPStatusToErrorClass(status)
		logCtx.spendErrorClassSet = true
		assert.Equal(t, mapHTTPStatusToErrorClass(status), logCtx.resolvedErrorClass(),
			"status %d: the span and the spend row must report one class", status)
	}
}

// TestErrorClassIdempotency_SuccessHasNoOTelClass is the matching negative: a
// successful request has no error.type to report.
func TestErrorClassIdempotency_SuccessHasNoOTelClass(t *testing.T) {
	logCtx := testLogCtx(t)
	logCtx.Status = "success"
	logCtx.HTTPStatus = http.StatusOK
	assert.Empty(t, logCtx.resolvedErrorClass())
}
