package proxy

import (
	"bytes"
	"context"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/httputil"
	"github.com/mixaill76/auto_ai_router/internal/utils"
)

const (
	bedrockDailyQuotaProviderError = "bedrock_daily_token_quota_exhausted"

	bedrockDailyQuotaPhaseRetryAfter  = "retry_after"
	bedrockDailyQuotaPhaseResetWindow = "reset_window"
	bedrockDailyQuotaPhaseBackoff     = "backoff"

	bedrockDailyQuotaDeadlineRetryAfter = "retry_after"
	bedrockDailyQuotaDeadlineHeuristic  = "heuristic"

	bedrockDailyQuotaBodyScanLimit = 8 * 1024
	bedrockDailyQuotaRetryAfterMax = 24 * time.Hour
)

var bedrockDailyQuotaResetHours = [...]int{4, 5, 6, 7, 8}

type bedrockDailyQuotaKey struct {
	credential string
	model      string
}

type bedrockDailyQuotaDecision struct {
	BanUntil time.Time
	Phase    string
	Source   string
	Attempt  int
}

type bedrockDailyQuotaState struct {
	decision       bedrockDailyQuotaDecision
	backoffAttempt int
}

type bedrockDailyQuotaTracker struct {
	mu     sync.Mutex
	states map[bedrockDailyQuotaKey]*bedrockDailyQuotaState
}

func newBedrockDailyQuotaTracker() *bedrockDailyQuotaTracker {
	return &bedrockDailyQuotaTracker{states: make(map[bedrockDailyQuotaKey]*bedrockDailyQuotaState)}
}

func isBedrockDailyTokenQuotaError(provider config.ProviderType, statusCode int, body []byte) bool {
	if provider != config.ProviderTypeBedrock || statusCode != http.StatusTooManyRequests || len(body) == 0 {
		return false
	}
	if len(body) > bedrockDailyQuotaBodyScanLimit {
		body = body[:bedrockDailyQuotaBodyScanLimit]
	}
	lowerBody := bytes.ToLower(body)
	return bytes.Contains(lowerBody, []byte("throttlingexception")) &&
		bytes.Contains(lowerBody, []byte("too many tokens per day"))
}

func parseRetryAfter(value string, now time.Time) (time.Time, bool) {
	value = strings.TrimSpace(value)
	if value == "" {
		return time.Time{}, false
	}

	if seconds, err := strconv.ParseInt(value, 10, 64); err == nil {
		if seconds <= 0 {
			return time.Time{}, false
		}
		maxSeconds := int64(bedrockDailyQuotaRetryAfterMax / time.Second)
		if seconds > maxSeconds {
			return now.UTC().Add(bedrockDailyQuotaRetryAfterMax), true
		}
		return capRetryAfterDeadline(now.UTC().Add(time.Duration(seconds)*time.Second), now), true
	}

	deadline, err := http.ParseTime(value)
	if err != nil {
		return time.Time{}, false
	}
	deadline = deadline.UTC()
	if !deadline.After(now.UTC()) {
		return time.Time{}, false
	}
	return capRetryAfterDeadline(deadline, now), true
}

func capRetryAfterDeadline(deadline, now time.Time) time.Time {
	maxDeadline := now.UTC().Add(bedrockDailyQuotaRetryAfterMax)
	if deadline.After(maxDeadline) {
		return maxDeadline
	}
	return deadline
}

func (t *bedrockDailyQuotaTracker) nextBan(credential, model string, now time.Time, retryAfter string) bedrockDailyQuotaDecision {
	now = now.UTC()
	key := bedrockDailyQuotaKey{credential: credential, model: model}

	t.mu.Lock()
	defer t.mu.Unlock()

	state, exists := t.states[key]
	if deadline, ok := parseRetryAfter(retryAfter, now); ok {
		if exists && state.decision.BanUntil.After(now) && !deadline.After(state.decision.BanUntil) {
			return state.decision
		}
		if !exists {
			state = &bedrockDailyQuotaState{}
			t.states[key] = state
		}
		state.decision = bedrockDailyQuotaDecision{
			BanUntil: deadline,
			Phase:    bedrockDailyQuotaPhaseRetryAfter,
			Source:   bedrockDailyQuotaDeadlineRetryAfter,
		}
		return state.decision
	}

	if exists && state.decision.BanUntil.After(now) {
		return state.decision
	}
	if !exists {
		state = &bedrockDailyQuotaState{}
		t.states[key] = state
	}

	if deadline, ok := nextBedrockDailyQuotaResetCheckpoint(now); ok {
		state.backoffAttempt = 0
		state.decision = bedrockDailyQuotaDecision{
			BanUntil: deadline,
			Phase:    bedrockDailyQuotaPhaseResetWindow,
			Source:   bedrockDailyQuotaDeadlineHeuristic,
		}
		return state.decision
	}

	if !exists {
		state.decision = bedrockDailyQuotaDecision{
			BanUntil: nextBedrockDailyQuotaUTCReset(now),
			Phase:    bedrockDailyQuotaPhaseResetWindow,
			Source:   bedrockDailyQuotaDeadlineHeuristic,
		}
		return state.decision
	}

	state.backoffAttempt++
	delay := time.Hour
	switch state.backoffAttempt {
	case 2:
		delay = 2 * time.Hour
	default:
		if state.backoffAttempt >= 3 {
			delay = 4 * time.Hour
		}
	}
	deadline := now.Add(delay)
	if nextUTCReset := nextBedrockDailyQuotaUTCReset(now); nextUTCReset.Before(deadline) {
		deadline = nextUTCReset
	}
	state.decision = bedrockDailyQuotaDecision{
		BanUntil: deadline,
		Phase:    bedrockDailyQuotaPhaseBackoff,
		Source:   bedrockDailyQuotaDeadlineHeuristic,
		Attempt:  state.backoffAttempt,
	}
	return state.decision
}

func (t *bedrockDailyQuotaTracker) reset(credential, model string) {
	t.mu.Lock()
	delete(t.states, bedrockDailyQuotaKey{credential: credential, model: model})
	t.mu.Unlock()
}

// recordProviderResponse records the provider's answer to one attempt: the
// ban signal, the health worker's report and the router's own long-ban
// bookkeeping for the Bedrock daily token quota.
//
// attempt is the number of the attempt the answer came on (see
// reportHealth): the 429's kind is put on that attempt by that number.
func (p *Proxy) recordProviderResponse(
	ctx context.Context,
	attempt int,
	credential *config.CredentialConfig,
	model string,
	providerModel string,
	statusCode int,
	headers http.Header,
	body []byte,
	providerStatusCode ...int,
) bool {
	if credential == nil {
		return false
	}

	// providerStatusCode states the status the provider itself answered with,
	// for a caller that already mapped it into the client-facing statusCode:
	// a content refusal behind a 403 is answered as a 400, and the event must
	// keep the provider's 403 beside it (see reportHealthStatus). Zero means
	// "the same as statusCode" -- the ordinary case.
	eventProviderStatus := 0
	if len(providerStatusCode) > 0 {
		eventProviderStatus = providerStatusCode[0]
	}

	classificationBody := body
	if len(body) > 0 && headers != nil {
		classificationBody = decodeResponseBodyPrefix(body, headers.Get("Content-Encoding"), bedrockDailyQuotaBodyScanLimit)
	}
	// Read Retry-After once: the daily-quota branch and the ordinary tail both
	// report the same header, and duplicating the parse was how the two copies
	// started to drift.
	retryAfterHeader := ""
	if headers != nil {
		retryAfterHeader = headers.Get("Retry-After")
	}
	retryAfterSeconds := httputil.RetryAfterSeconds(retryAfterHeader)
	if isBedrockDailyTokenQuotaError(credential.Type, statusCode, classificationBody) {
		providerKey := bedrockDailyQuotaProviderModelKey(model, providerModel)
		decision := p.bedrockDailyQuota.nextBan(credential.Name, providerKey, utils.NowUTC(), retryAfterHeader)
		bannedModels := p.bedrockDailyQuotaBanModels(credential.Name, model, providerKey)
		for _, bannedModel := range bannedModels {
			p.balancer.BanUntil(
				credential.Name,
				bannedModel,
				statusCode,
				decision.BanUntil,
				bedrockDailyQuotaProviderError,
			)
		}
		p.logger.ErrorContext(ctx, "Bedrock daily token quota exhausted; route banned",
			"error_code", statusCode,
			"credential", credential.Name,
			"provider", string(credential.Type),
			"model", model,
			"provider_model", providerKey,
			"banned_models", bannedModels,
			"provider_error", bedrockDailyQuotaProviderError,
			"recovery_phase", decision.Phase,
			"deadline_source", decision.Source,
			"retry_attempt", decision.Attempt,
			"ban_until", decision.BanUntil)

		// Report the outcome even though this function's job (the router's own
		// long ban) is already done. Returning before reportHealth is why the
		// health worker never saw a Bedrock daily quota through THIS path: it
		// is the one 429 whose ban duration the worker most needs (a
		// 30-second retry clears nothing here), and the only event that can
		// carry the daily_quota kind with the tracker's own decision. The
		// local ban stays unconditional for now -- it is the only long ban in
		// place until the worker applies kinds itself, and dropping it early
		// would turn this into a 30-second loop.
		//
		// The gate above only matches a body that also says
		// "ThrottlingException"; the bare {"message":"Too many tokens per
		// day..."} production shape does NOT enter this branch. It is still
		// reported, and still tagged daily_quota, by the general
		// reportHealth at the bottom of this function -- see
		// TestRecordProviderResponseReportsBedrockBareDailyQuota. What the
		// bare shape does not get is the tracker's long local ban; that gap
		// is pre-existing and separate from the worker contract.
		//
		// Publishing here is what lets the worker learn the kind, but it also
		// puts the pair in the worker's ban window; see the banreader guard in
		// reconcile, which must not lift this longer local ban when the
		// worker's short one expires.
		p.reportHealthStatus(ctx, attempt, credential, model, statusCode, eventProviderStatus, retryAfterSeconds, classificationBody)
		return true
	}

	if credential.Type == config.ProviderTypeBedrock && statusCode >= http.StatusOK && statusCode < http.StatusMultipleChoices {
		p.bedrockDailyQuota.reset(credential.Name, bedrockDailyQuotaProviderModelKey(model, providerModel))
	}
	p.recordBanSignal(credential, model, statusCode, classificationBody)
	p.reportHealthStatus(ctx, attempt, credential, model, statusCode, eventProviderStatus, retryAfterSeconds, classificationBody)
	return false
}

func bedrockDailyQuotaProviderModelKey(model, providerModel string) string {
	if providerModel != "" {
		return providerModel
	}
	return model
}

func (p *Proxy) bedrockDailyQuotaBanModels(credentialName, model, providerModel string) []string {
	banned := []string{model}
	seen := map[string]struct{}{model: {}}
	if p.modelManager == nil || providerModel == "" {
		return banned
	}
	for _, alias := range p.modelManager.GetAliasesForCredentialRealModel(credentialName, providerModel) {
		if _, ok := seen[alias]; ok {
			continue
		}
		seen[alias] = struct{}{}
		banned = append(banned, alias)
	}
	return banned
}

func nextBedrockDailyQuotaResetCheckpoint(now time.Time) (time.Time, bool) {
	now = now.UTC()
	startOfDay := time.Date(now.Year(), now.Month(), now.Day(), 0, 0, 0, 0, time.UTC)
	utcReset := startOfDay.Add(time.Minute)
	if now.Before(utcReset) {
		return utcReset, true
	}
	for _, hour := range bedrockDailyQuotaResetHours {
		checkpoint := startOfDay.Add(time.Duration(hour)*time.Hour + time.Minute)
		if now.Before(checkpoint) {
			return checkpoint, true
		}
	}
	return time.Time{}, false
}

func nextBedrockDailyQuotaUTCReset(now time.Time) time.Time {
	now = now.UTC()
	nextDay := time.Date(now.Year(), now.Month(), now.Day()+1, 0, 0, 0, 0, time.UTC)
	return nextDay.Add(time.Minute)
}
