package proxy

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/config"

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
				"", "", "", "", "api.example.com", testOutcome(logCtx, "failure"), 0, nil, 0, logCtx.StartTime)
			assert.Equal(t, want, spendEvent.ErrorClass, "Kafka spend event")

			rawEvent := prx.buildRawBodyEvent(logCtx, testOutcome(logCtx, "failure"), logCtx.StartTime)
			assert.Equal(t, want, rawEvent.ErrorClass, "Kafka raw-body event")

			routerEvent := prx.buildRouterResponseEvent(logCtx, testOutcome(logCtx, "failure"), logCtx.StartTime)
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
		"", "", "", "", "api.example.com", testOutcome(logCtx, "success"), 0, nil, 0, logCtx.StartTime).ErrorClass)
	assert.Empty(t, prx.buildRawBodyEvent(logCtx, testOutcome(logCtx, "success"), logCtx.StartTime).ErrorClass)
	assert.Empty(t, prx.buildRouterResponseEvent(logCtx, testOutcome(logCtx, "success"), logCtx.StartTime).ErrorClass)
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

// TestErrorClassIdempotency_FinalStatusDecides is the attempt-order invariant,
// exercised through a real retry rather than asserted on a single status: an
// upstream that answers 5xx twice makes the proxy fail over to a second
// credential, and the single spend row must describe the *final* attempt --
// its http_status and its error_class both come from that attempt, so the pair
// stays consistent whatever order the failures arrived in.
func TestErrorClassIdempotency_FinalStatusDecides(t *testing.T) {
	cases := []struct {
		name        string
		attempts    []int
		finalStatus int
	}{
		{"502 then 500", []int{502, 500}, 500},
		{"500 then 502", []int{500, 502}, 502},
		{"503 then 504", []int{503, 504}, 504},
		{"504 then 503", []int{504, 503}, 503},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var mu sync.Mutex
			served := 0
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				mu.Lock()
				status := tc.attempts[min(served, len(tc.attempts)-1)]
				served++
				mu.Unlock()
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(status)
				_, _ = w.Write([]byte(`{"error":{"message":"boom","type":"api_error"}}`))
			}))
			defer upstream.Close()

			first := config.CredentialConfig{Name: "first", Type: config.ProviderTypeOpenAI,
				BaseURL: upstream.URL, APIKey: "k1", RPM: 100, TPM: 100000}
			second := config.CredentialConfig{Name: "second", Type: config.ProviderTypeOpenAI,
				BaseURL: upstream.URL, APIKey: "k2", Priority: 1, RPM: 100, TPM: 100000}

			prx := NewTestProxyBuilder().WithCredentials(first, second).WithMasterKey("master-key").
				WithMaxProviderRetries(2).Build()
			dbStub := &stubLiteLLMManager{}
			prx.LiteLLMDB = dbStub
			prx.modelManager = pricingmodels.New(prx.logger, 50, []config.ModelRPMConfig{
				{Name: "m", Model: "m", Credential: "first"},
				{Name: "m", Model: "m", Credential: "second"},
			})
			prx.modelManager.LoadModelsFromConfig([]config.CredentialConfig{first, second})
			setTestModelPrice(prx, "m", &pricingmodels.ModelPrice{
				InputCostPerToken: 0.000001, OutputCostPerToken: 0.000002,
			})

			req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
				strings.NewReader(`{"model":"m","messages":[{"role":"user","content":"hi"}]}`))
			req.Header.Set("Authorization", "Bearer master-key")
			req.Header.Set("Content-Type", "application/json")
			prx.ProxyRequest(httptest.NewRecorder(), req)

			require.Len(t, dbStub.loggedEntries, 1, "one request writes one row")
			entry := dbStub.loggedEntries[0]
			var meta map[string]any
			require.NoError(t, json.Unmarshal([]byte(entry.Metadata), &meta))
			errInfo, ok := meta["error_information"].(map[string]any)
			require.True(t, ok, "a failed request carries error_information")

			storedCode, _ := errInfo["error_code"].(float64)
			storedClass, _ := errInfo["error_class"].(string)
			assert.Equal(t, tc.finalStatus, int(storedCode),
				"the row must record the final attempt's status")
			assert.Equal(t, mapHTTPStatusToErrorClass(int(storedCode)), storedClass,
				"the class must be the one the recorded status derives, whatever the attempt order")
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

// TestLogSpendToLiteLLMDB_GuardDoesNotFreezeOnAnUnloggableCall is the ordering
// invariant behind the write-once guard: it must be set only once the request
// is known to be loggable. If it were set first, a call with no credential
// would consume the guard and return, and a later legitimate call for the same
// request would find it set and write nothing -- the request silently missing
// from the spend log, with no error anywhere.
//
// No caller passes a credential-less request today; this pins the ordering so
// that the day one does, it degrades to "this call wrote nothing" rather than
// "this request is never logged".
func TestLogSpendToLiteLLMDB_GuardDoesNotFreezeOnAnUnloggableCall(t *testing.T) {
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

	// A call with no credential cannot write, and must not consume the guard.
	credential := logCtx.Credential
	logCtx.Credential = nil
	require.NoError(t, prx.logSpendToLiteLLMDB(logCtx))
	assert.Empty(t, dbStub.loggedEntries, "nothing can be written without a credential")
	assert.False(t, logCtx.spendRowWritten,
		"an unloggable call must not consume the write-once guard")

	// The same request, now loggable, must still get its row.
	logCtx.Credential = credential
	require.NoError(t, prx.logSpendToLiteLLMDB(logCtx))
	assert.Len(t, dbStub.loggedEntries, 1,
		"the row must still be written: an earlier unloggable call froze the guard")
}

// TestSpendOutcome_BindsStatusToItsClass is the structural half of the fix: a
// sink cannot receive the class without the status it was derived from, because
// they travel in one value. Concretely, if request state changes after the
// outcome was captured, the already-built events keep reporting the captured
// status -- not the live one -- so every sink for one request agrees.
func TestSpendOutcome_BindsStatusToItsClass(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	logCtx := testLogCtx(t)
	logCtx.Status = "failure"
	logCtx.HTTPStatus = http.StatusServiceUnavailable

	outcome := logCtx.newSpendOutcome()
	require.Equal(t, "ServiceUnavailableError", outcome.errorClass)
	require.Equal(t, http.StatusServiceUnavailable, outcome.httpStatus)

	// Mutating the request afterwards must not reach an event already built
	// from the captured outcome.
	logCtx.HTTPStatus = http.StatusBadRequest
	spendEvent := prx.buildKafkaSpendEvent(logCtx, "c", "c:m", "h",
		"", "", "", "", "api.example.com", outcome, 0, nil, 0, logCtx.StartTime)
	assert.Equal(t, http.StatusServiceUnavailable, spendEvent.HTTPStatus,
		"the event must report the captured status, not the live one")
	assert.Equal(t, "ServiceUnavailableError", spendEvent.ErrorClass,
		"the event's class must still be derived from the status it reports")

	rawEvent := prx.buildRawBodyEvent(logCtx, outcome, logCtx.StartTime)
	assert.Equal(t, http.StatusServiceUnavailable, rawEvent.HTTPStatus)
	assert.Equal(t, "ServiceUnavailableError", rawEvent.ErrorClass)

	routerEvent := prx.buildRouterResponseEvent(logCtx, outcome, logCtx.StartTime)
	assert.Equal(t, http.StatusServiceUnavailable, routerEvent.HTTPStatus)
	assert.Equal(t, "ServiceUnavailableError", routerEvent.ErrorClass)

	// A fresh capture reflects the new state, which is what a new request (or a
	// later, separate log attempt) should see.
	assert.Equal(t, "BadRequestError", logCtx.newSpendOutcome().errorClass)
}
