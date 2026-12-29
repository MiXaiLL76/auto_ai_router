package proxy

// Realtime sessions: a long-lived WebSocket session between a client and a
// realtime model (Alibaba's live-translate, Google's Live API).
//
// A realtime session is not a request/response exchange. The client streams
// audio in and gets audio and transcripts out, for minutes, over one
// connection. That breaks the assumptions of the HTTP pipeline:
//
//   - the answer is not a body the router can price from the request, so
//     the cost of the session is only known while it runs;
//   - the session must survive the HTTP request lifecycle: the router has
//     to keep it alive, bound it, and close it deliberately;
//   - the provider reports usage in its own shape (cumulative for Qwen,
//     per turn for Gemini), so the router needs a mapper per protocol.
//
// The router relays the frames verbatim (the client's SDK speaks the
// provider's native protocol) and only touches three things: the upstream
// handshake, the model's name, and the usage events.

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"runtime/debug"
	"strings"
	"sync"
	"time"

	"github.com/gorilla/websocket"
	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter"
	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	"github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/requestid"
)

// realtimeUpgrader upgrades the client's connection to a session.
//
// The Origin header is not checked against a list of trusted origins: the
// client's credentials travel in the Authorization header, not in a cookie,
// so a browser cannot ride an existing session the way it could on a
// cookie-authenticated endpoint -- and the router's own key check happens
// before the upgrade.
var realtimeUpgrader = websocket.Upgrader{
	CheckOrigin:     func(_ *http.Request) bool { return true },
	ReadBufferSize:  4096,
	WriteBufferSize: 4096,
}

// errRealtimeMessageRateLimit is returned by the client relay when the
// client exceeds the session's message or byte rate limit.
var errRealtimeMessageRateLimit = errors.New("realtime message rate limit exceeded")

const (
	// realtimeBudgetInterval is how often a running session re-reserves
	// budget for the next interval of usage. One interval of overspend is
	// the documented worst case: the reservation covers the interval, and
	// the actual cost of the interval is reconciled against it.
	realtimeBudgetInterval = 60 * time.Second

	// realtimeTokensPerSecond is the audio token rate the budget
	// reservation assumes. It is the higher of the two providers' rates
	// (Gemini bills 25 audio tokens per second in, Qwen 7 in and 12.5 out),
	// applied to both directions, so the reservation covers a session that
	// talks and is billed for the answer.
	realtimeTokensPerSecond = 25

	// realtimeWriteTimeout bounds one write to either side of the session.
	realtimeWriteTimeout = 10 * time.Second

	// realtimeHandshakeTimeout bounds the upstream WebSocket handshake.
	realtimeHandshakeTimeout = 30 * time.Second

	// realtimePingInterval is how often the router pings both sides, so a
	// dead connection is noticed instead of hanging until the client
	// gives up.
	realtimePingInterval = 30 * time.Second

	// realtimeCloseGrace is how long the router waits for the provider's
	// last events after the client went away. Qwen needs
	// session.finish -> session.finished -> response.done: the last
	// response carries the usage of the final segment, and losing it
	// loses that money.
	realtimeCloseGrace = 15 * time.Second
)

// realtimeSession is one live realtime session.
type realtimeSession struct {
	proxy       *Proxy
	client      *websocket.Conn
	upstream    *websocket.Conn
	request     *http.Request
	log         *RequestLogContext
	credential  *config.CredentialConfig
	provider    *realtimeProvider
	protocol    string
	realModel   string
	targetURL   string
	sessionID   string
	maxDuration time.Duration

	// writeMu serializes writes to the client: the upstream relay and the
	// session's own close/ping paths both write there.
	writeMu sync.Mutex

	// upstreamWriteMu serializes writes to the provider. The client relay
	// and the session's finishing handshake (session.finish) both write
	// there, and gorilla/websocket allows only one writer at a time.
	upstreamWriteMu sync.Mutex

	// setupSent records that the client's setup message was already
	// rewritten with the provider's model name.
	setupSent bool

	// mu guards the usage and budget bookkeeping below, which the relay
	// goroutine and the session loop both touch.
	mu sync.Mutex
	// lastUsage is the provider's last cumulative usage report (Qwen
	// reports the session total every time).
	lastUsage *realtimeUsageSnapshot
	// reservedEntities are the budget levels the current interval is
	// reserved on, with the reserved amount per level.
	reservedEntities []reservedEntity
	// intervalActual is the cost accrued since the current reservation.
	intervalActual float64
	// totalActual is the cost of the whole session so far.
	totalActual float64
	// clientGone records that the client is no longer there.
	clientGone bool
	// finishSent records that the provider was already told to finish the
	// session.
	finishSent bool
	// closed guards the one-shot close path.
	closed bool
	// outcome is why the session ended ("client_closed", "upstream_closed",
	// "session_timeout", "budget_exceeded", "server_shutdown").
	outcome string
	// notified records that the client already got a notice. The client is
	// told once why its session ended: two paths can reach the same ending
	// (the shutdown path and the session's own loop), and the second notice
	// would only confuse it.
	notified bool
	// cancel stops the session's loop. It is set when the session starts
	// and used by the shutdown path.
	cancel context.CancelFunc
	// shutdownRequested records that the session must stop as soon as its
	// loop runs (the shutdown path can reach a session that has not
	// started yet).
	shutdownRequested bool
	// keyID is the identity whose per-key session slot the session holds
	// (empty for the master key, which is exempt from the per-key cap).
	keyID string
	// member is the session's unique lease member in the cluster store (the
	// request id).
	member string
	// clusterGlobal records that the global and per-key slots are held in
	// the cluster store rather than in the process-local registry.
	clusterGlobal bool
	// clusterCredential records that the credential slot is held in the
	// cluster store.
	clusterCredential bool
	// slotAcquired records that the session holds one of the credential's
	// concurrent-session slots. The slot is given back when the session is
	// closed, including on the paths that refuse the session before the
	// upgrade.
	slotAcquired bool
	// clientLimiter bounds the client-to-provider message and byte rate.
	clientLimiter *realtimeRateLimiter
	// bookingMu guards bookingCh/bookingClosed. Spend logging and TPM
	// consumption run on a per-session worker so a slow spend sink never
	// blocks the relay goroutine.
	bookingMu     sync.Mutex
	bookingCh     chan realtimeUsageBooking
	bookingClosed bool
	bookingWG     sync.WaitGroup
	// registered records that the session is in the registry of live
	// sessions: it is taken out of it when the session is closed.
	registered bool
}

// HandleRealtimeWebSocket serves GET /v1/realtime: a long-lived WebSocket
// session with a realtime model.
//
// Everything that can be refused is refused before the 101: an unknown
// client key, a model the organization may not use, a model that is not
// served over a realtime session, a model without a price, an exhausted
// budget, or a credential that is already at its session limit. The client
// then sees a plain HTTP error instead of a connection that dies right
// after the handshake.
func (p *Proxy) HandleRealtimeWebSocket(w http.ResponseWriter, r *http.Request) {
	model := strings.TrimSpace(r.URL.Query().Get("model"))
	logCtx := &RequestLogContext{
		RequestID: requestid.New(),
		EventID:   requestid.New(),
		StartTime: time.Now(),
		Request:   r,
		Status:    "unknown",
	}
	// The internal routing headers are captured before the request is
	// authenticated, exactly as on the HTTP path: their values are only
	// trusted once the master key has proved the caller is an internal
	// hop, and they must never reach the provider.
	markerPresent := r.Header.Get(HeaderAIRProxyClient) == "1" ||
		r.Header.Get(HeaderLegacyAIRProxyClient) == "1"
	r.Header.Del(HeaderAIRProxyClient)
	r.Header.Del(HeaderLegacyAIRProxyClient)
	r = captureCredentialDenylist(r, markerPresent)
	logCtx.Request = r

	if model == "" {
		p.rejectRealtime(w, r, logCtx, http.StatusBadRequest, "model query parameter is required")
		return
	}
	if !p.authenticateRequest(w, r, logCtx, p.isLiteLLMHealthy()) {
		return
	}
	// The organization's policy also carries the credential denylist the
	// session must respect, and a dangling organization is refused here.
	if _, ok := p.selectOrganizationPolicy(w, logCtx); !ok {
		return
	}

	// A trusted internal hop may narrow the credentials the session may
	// use. A malformed policy is refused here, before a provider is
	// contacted: on the HTTP path it is a bad request, and a realtime
	// session must not be more permissive than an HTTP request.
	trustedInternal := p.isMasterKey(logCtx.Token)
	inboundDenylist, err := trustedInboundCredentialDenylist(r.Context(), trustedInternal)
	if err != nil {
		p.rejectRealtime(w, r, logCtx, http.StatusBadRequest, "Invalid credential denylist")
		return
	}

	session, ok := p.prepareRealtimeSession(w, r, logCtx, model, inboundDenylist)
	if !ok {
		return
	}

	// close() releases the process-wide, per-key and per-credential slots as
	// soon as the sockets are closed, then drains the session's spend
	// bookings before taking it out of the registry. A slow spend sink must
	// not keep the session's admission slots occupied.
	defer func() {
		session.close()
		p.metrics.RecordRealtimeSession(session.credential.Name, logCtx.ModelID, session.outcome)
		p.metrics.RecordRealtimeSessionDuration(logCtx.ModelID, time.Since(logCtx.StartTime))
	}()

	conn, err := realtimeUpgrader.Upgrade(w, r, nil)
	if err != nil {
		p.logger.DebugContext(r.Context(), "realtime: upgrade failed", "error", err)
		session.setOutcome("upgrade_failed")
		p.rejectRealtime(w, r, logCtx, http.StatusBadRequest, "realtime requires a WebSocket upgrade")
		return
	}
	conn.SetReadLimit(p.realtimeReadLimit())
	session.client = conn

	p.logger.InfoContext(r.Context(), "Realtime session started",
		"model", logCtx.ModelID,
		"credential", session.credential.Name,
		"protocol", session.protocol,
		"session_id", session.sessionID,
	)
	session.run(r.Context())
}

// prepareRealtimeSession resolves the model, picks a credential, reserves
// the first budget interval and dials the provider. Every failure here
// happens before the WebSocket upgrade.
//
// A credential whose handshake fails is skipped and the next one is tried:
// the session has not started yet, so switching is allowed (after the
// handshake the session keeps its credential for its whole life).
func (p *Proxy) prepareRealtimeSession(
	w http.ResponseWriter,
	r *http.Request,
	logCtx *RequestLogContext,
	requestedModel string,
	inboundDenylist []string,
) (*realtimeSession, bool) {
	if p.modelManager == nil {
		p.rejectRealtime(w, r, logCtx, http.StatusServiceUnavailable, "realtime sessions are not available")
		return nil, false
	}

	publicModelID := requestedModel
	if logCtx.OrganizationPolicy.HasCustomPricing() {
		if !p.admitCustomOrganizationModel(w, r, publicModelID, logCtx) {
			return nil, false
		}
	} else {
		modelID := requestedModel

		// A trusted internal hop (LiteLLM -> AIR with the master key) may name
		// an exact configured backend; ordinary keys may only use the exposed
		// client model ids.
		trustedInternal := p.isMasterKey(logCtx.Token)
		trustedExact := trustedInternal && len(p.modelManager.GetCredentialsForModel(modelID)) > 0
		if !trustedExact {
			if !p.modelManager.IsClientModelIDRoutable(modelID) {
				p.rejectRealtime(w, r, logCtx, http.StatusNotFound,
					fmt.Sprintf("Model %s not found", requestedModel))
				return nil, false
			}
			canonical, isPublicAlias, err := p.modelManager.ResolvePublicModelAlias(modelID)
			if err != nil {
				p.rejectRealtime(w, r, logCtx, http.StatusNotFound,
					fmt.Sprintf("Model %s not found", requestedModel))
				return nil, false
			}
			if isPublicAlias {
				logCtx.PublicAliasID = modelID
				modelID = canonical
			}
		}
		if resolved, isAlias := p.modelManager.ResolveAlias(modelID); isAlias {
			modelID = resolved
		}

		logCtx.PublicModelID = publicModelID
		logCtx.CanonicalModelID = modelID
		logCtx.ModelID = modelID

		// Check the key against both the public and resolved names.
		if !p.isAnyModelAllowedForToken(logCtx.TokenInfo, []string{publicModelID, modelID}) {
			p.rejectRealtime(w, r, logCtx, http.StatusForbidden, "Model not allowed")
			return nil, false
		}
	}
	modelID := logCtx.ModelID
	protocol, ok := p.modelManager.RealtimeProtocol(modelID)
	if !ok {
		if p.modelManager.RealtimeProtocolConflict(modelID) {
			p.rejectRealtime(w, r, logCtx, http.StatusBadRequest,
				fmt.Sprintf("Model %s is served over different realtime protocols by its credentials", publicModelID))
			return nil, false
		}
		p.rejectRealtime(w, r, logCtx, http.StatusBadRequest,
			fmt.Sprintf("Model %s is not served over a realtime session", publicModelID))
		return nil, false
	}

	// The credential denylist of the organization and of a trusted inbound
	// routing policy keeps the session away from those credentials.
	exclusions := map[string]bool{}
	if logCtx.OrganizationPolicy != nil {
		for _, name := range logCtx.OrganizationPolicy.CredentialDenylist() {
			exclusions[p.balancer.CanonicalCredentialName(name)] = true
		}
	}
	for _, name := range inboundDenylist {
		exclusions[p.balancer.CanonicalCredentialName(name)] = true
	}

	// The identity's own metadata restricts the credentials as well: an
	// allowlist narrows the scope (the balancer honours it), a denylist
	// excludes the named credentials. A realtime session must not be a way
	// around a restriction the HTTP path applies.
	if logCtx.TokenInfo != nil {
		allowlist := logCtx.TokenInfo.CredentialAllowlist()
		if allowlist.Configured {
			p.warnMalformedCredentialRestriction(
				r.Context(), logCtx, dbmodels.CredentialAllowlistMetadataField, allowlist.Malformed,
			)
			logCtx.Scope = logCtx.Scope.RestrictCredentialNames(allowlist.Names)
		}
		denylist := logCtx.TokenInfo.CredentialDenylist()
		if denylist.Configured {
			p.warnMalformedCredentialRestriction(
				r.Context(), logCtx, dbmodels.CredentialDenylistMetadataField, denylist.Malformed,
			)
			for _, name := range denylist.Names {
				exclusions[p.balancer.CanonicalCredentialName(name)] = true
			}
		}
	}

	// A Live API client that resumes a session sends the handle it got
	// earlier; the handle is bound to the credential that served it, so the
	// continuation goes to the same account.
	preferredCredential := ""
	if handle := realtimeResumptionHandle(r.URL.Query()); handle != "" && p.sessionStore != nil {
		if name, found := p.sessionStore.Get(handle, modelID); found {
			preferredCredential = name
		}
	}

	maxDuration := p.modelManager.RealtimeMaxSessionDuration(modelID)
	if maxDuration <= 0 {
		maxDuration = p.realtimeMaxSessionDuration
	}
	if maxDuration <= 0 {
		maxDuration = config.DefaultRealtimeMaxSessionDuration
	}

	// The process-wide and per-key caps are checked before the caller's
	// RPM is consumed and before any provider is contacted: a refused
	// session must not cost the key an RPM slot or leave the pod holding a
	// provider connection. The key's own metadata may override the
	// per-key cap; the master key is exempt (only the process cap bounds it).
	member := logCtx.RequestID
	keyID, keyLimit := p.realtimeKeyAdmission(r.Context(), logCtx)
	clusterGlobal, reason := p.acquireRealtimeGlobalAndKey(r.Context(), member, keyID, keyLimit, p.realtimeMaxConcurrentSessions)
	if reason != "" {
		p.metrics.RecordRealtimeSession("", logCtx.ModelID, reason)
		p.rejectRealtime(w, r, logCtx, http.StatusTooManyRequests, "too many concurrent realtime sessions")
		return nil, false
	}
	keepSlot := false
	defer func() {
		if !keepSlot {
			p.releaseRealtimeGlobalAndKey(context.Background(), member, keyID, clusterGlobal)
		}
	}()

	// The caller's own limits are checked before a provider is contacted:
	// a key that is over its RPM has to wait, not to open a session.
	if !p.enforceRealtimeKeyLimits(r.Context(), logCtx) {
		p.rejectRealtime(w, r, logCtx, http.StatusTooManyRequests, "Rate limit exceeded")
		return nil, false
	}

	cred, ok := p.selectCredentialForModel(w, modelID, "", preferredCredential, exclusions, logCtx)
	if !ok {
		return nil, false
	}

	// Local admission failures do not consume provider retries. Exclude
	// each candidate once, including a preferred resumption credential.
	var budgetDenied, atCapacity, unpriced bool
	retries := p.maxProviderRetries
	for ; cred != nil; cred = p.nextRealtimeCredential(modelID, exclusions, logCtx) {
		exclusions[cred.Name] = true
		clusterCredential, admitted := p.acquireRealtimeCredential(r.Context(), member, cred.Name, cred.EffectiveRealtimeSessionLimit())
		if !admitted {
			p.metrics.RecordRealtimeSession(cred.Name, logCtx.ModelID, realtimeOutcomeCredentialLimit)
			atCapacity = true
			continue
		}

		logCtx.Credential = cred
		realModelID := modelID
		if realName, hasReal := p.modelManager.GetRealModelNameForCredential(modelID, cred.Name); hasReal {
			realModelID = realName
		}
		// The spend rows of the session carry the provider's model name, so
		// a rule keyed on it (a cost margin, for instance) matches them.
		logCtx.RealModelID = realModelID

		// A deployment-only price can change between credentials. Keep
		// the original pricing instant and any custom organization tariff.
		priceID, price, window, priceSource := p.resolveRetryBillingPriceWithSource(logCtx, publicModelID, modelID, realModelID)
		logCtx.setBillingPrice(priceID, price, window)
		applyPriceSourceToLogCtx(logCtx, priceSource)
		if price == nil && p.spendTrackingEnabled() {
			p.releaseRealtimeCredential(context.Background(), member, cred.Name, clusterCredential)
			unpriced = true
			continue
		}

		provider, err := p.realtimeProviderFor(protocol, cred, realModelID)
		if err != nil {
			p.logger.ErrorContext(r.Context(), "Realtime provider is not configured",
				"error_code", http.StatusServiceUnavailable,
				"credential", cred.Name,
				"model", modelID,
				"error", err,
				"request_id", logCtx.RequestID,
			)
			p.releaseRealtimeCredential(context.Background(), member, cred.Name, clusterCredential)
			if retries <= 0 {
				break
			}
			retries--
			continue
		}

		session := &realtimeSession{
			proxy:             p,
			request:           r,
			log:               logCtx,
			credential:        cred,
			provider:          provider,
			protocol:          protocol,
			realModel:         realModelID,
			targetURL:         provider.url,
			sessionID:         logCtx.RequestID,
			maxDuration:       maxDuration,
			keyID:             keyID,
			member:            member,
			clusterGlobal:     clusterGlobal,
			clusterCredential: clusterCredential,
			slotAcquired:      true,
		}
		if !p.reserveRealtimeInterval(r.Context(), session) {
			session.close()
			budgetDenied = true
			continue
		}

		if err := p.connectRealtimeUpstream(r.Context(), session); err != nil {
			p.logger.WarnContext(r.Context(), "Realtime upstream handshake failed; trying another credential",
				"credential", cred.Name,
				"model", modelID,
				"error", err,
				"request_id", logCtx.RequestID,
			)
			p.metrics.RecordRealtimeHandshakeError(cred.Name)
			session.close()
			if retries <= 0 || r.Context().Err() != nil {
				break
			}
			retries--
			continue
		}

		// The session is live from here on: the registry knows it, the
		// gauge counts it, and the shutdown path can reach it.
		p.realtimeSessions.add(session)
		session.registered = true
		// The handler owns the process-wide and per-key slots from here on
		// and releases them after session.close().
		keepSlot = true

		return session, true
	}

	// Report local admission failures only once the pool is exhausted.
	// A rejected reservation means at least one route had a free slot.
	switch {
	case budgetDenied:
		p.rejectRealtime(w, r, logCtx, http.StatusPaymentRequired, "Budget exceeded")
		return nil, false
	case atCapacity:
		p.rejectRealtime(w, r, logCtx, http.StatusTooManyRequests, "too many concurrent realtime sessions")
		return nil, false
	case unpriced:
		p.rejectRealtime(w, r, logCtx, http.StatusServiceUnavailable, "Model pricing unavailable")
		return nil, false
	}

	p.logger.ErrorContext(r.Context(), "No realtime provider accepted the session",
		"error_code", http.StatusBadGateway,
		"model", modelID,
		"request_id", logCtx.RequestID,
	)
	// The session had a credential but never reached a provider: the
	// failure is booked as a $0 row, so the outage is visible in the
	// spend logs next to the sessions that worked.
	logCtx.Status = "failure"
	logCtx.HTTPStatus = http.StatusBadGateway
	logCtx.ErrorMsg = "Realtime provider is unavailable"
	p.writeRealtimeFailure(logCtx)
	p.rejectRealtime(w, r, logCtx, http.StatusBadGateway, "Realtime provider is unavailable")
	return nil, false
}

// nextRealtimeCredential keeps the same scope and exclusions as initial
// selection, without writing a generic HTTP error when the pool runs out.
func (p *Proxy) nextRealtimeCredential(modelID string, exclusions map[string]bool, logCtx *RequestLogContext) *config.CredentialConfig {
	cred, err := p.balancer.NextForModelExcludingScoped(modelID, exclusions, logCtx.Scope)
	if err != nil {
		cred, err = p.balancer.NextFallbackForModelExcludingScoped(modelID, exclusions, logCtx.Scope)
	}
	if err != nil {
		return nil
	}
	return cred
}

// enforceRealtimeKeyLimits applies the caller's own RPM/TPM limits to a
// realtime session.
//
// A session counts as one request against the RPM: it is one connection,
// however many turns it holds. The TPM is not counted here -- a session's
// tokens are only known while it runs, so they are consumed by the usage
// reports (see realtime_billing.go) and checked again on every interval.
//
// The limits belong to the key, not to a credential: an exceeded limit is
// not a reason to try another credential, it is a refusal.
func (p *Proxy) enforceRealtimeKeyLimits(ctx context.Context, logCtx *RequestLogContext) bool {
	if !p.keyRateLimitsEnabled || p.keyRateLimiter == nil || logCtx == nil {
		return true
	}
	for _, level := range budgetLevels(logCtx.TokenInfo) {
		if level.rpm == nil && level.tpm == nil {
			continue
		}
		rpm := limitOrUnlimited(level.rpm)
		tpm := limitOrUnlimited(level.tpm)
		p.keyRateLimiter.AddCredentialWithTPM(level.entity, rpm, tpm)
		if !p.keyRateLimiter.TryAllowAllCtx(ctx, level.entity, "") {
			return false
		}
		if tpm >= 0 {
			logCtx.rateLimitedTPMEntities = append(logCtx.rateLimitedTPMEntities, level.entity)
		}
	}
	return true
}

// realtimeTokenLimitExceeded reports whether one of the key's TPM limits
// is over. A running session is closed when that happens: the limit is the
// client's own budget, and the session would otherwise keep spending.
func (s *realtimeSession) realtimeTokenLimitExceeded(ctx context.Context) bool {
	if !s.proxy.keyRateLimitsEnabled || s.proxy.keyRateLimiter == nil {
		return false
	}
	for _, entity := range s.log.rateLimitedTPMEntities {
		limit := s.proxy.keyRateLimiter.GetLimitTPM(entity)
		if limit < 0 {
			continue
		}
		if s.proxy.keyRateLimiter.GetCurrentTPMCtx(ctx, entity) > limit {
			return true
		}
	}
	return false
}

// connectRealtimeUpstream dials the provider.
//
// The dialer goes through the credential's proxy_url: a realtime session
// must leave through the same exit as the credential's other traffic, or
// the provider sees the cluster's IP (which breaks Gemini's geo rules and
// hides the account's identity from Alibaba).
func (p *Proxy) connectRealtimeUpstream(ctx context.Context, session *realtimeSession) error {
	dialer := websocket.Dialer{HandshakeTimeout: realtimeHandshakeTimeout}
	if session.provider.proxyURL != nil {
		dialer.Proxy = http.ProxyURL(session.provider.proxyURL)
	}
	conn, response, err := dialer.DialContext(ctx, session.provider.url, session.provider.headers)
	if response != nil && response.Body != nil {
		_ = response.Body.Close()
	}
	if err != nil {
		return err
	}
	conn.SetReadLimit(p.realtimeReadLimit())
	session.upstream = conn
	return nil
}

// reserveRealtimeInterval reserves the cost of the next interval of the
// session on every budget level of the caller's key. It reports whether
// the session may continue.
//
// A level that refuses the reservation ends the attempt: the levels that
// already reserved are given their money back, so a refused session does
// not count against the key's budget until its reservation expires.
func (p *Proxy) reserveRealtimeInterval(ctx context.Context, session *realtimeSession) bool {
	if p.budgetReserver == nil || !p.budgetReservationEnabled {
		return true
	}
	cost := realtimeIntervalCost(session.log.ModelPrice, session.budgetInterval())
	if cost <= 0 {
		return true
	}
	// Usage arriving during reconciliation belongs to the new interval.
	// Only seed the backend with the spend already settled.
	session.mu.Lock()
	settled := session.totalActual - session.intervalActual
	session.mu.Unlock()
	var reservations []reservedEntity
	for _, level := range budgetLevels(session.log.TokenInfo) {
		if level.maxBudget == nil {
			continue
		}
		allowed, err := p.budgetReserver.TryReserve(ctx, level.entity, level.dbSpend+settled, cost, *level.maxBudget)
		if err != nil {
			// Redis is unavailable: availability wins over the race
			// hardening, exactly as on the HTTP path.
			p.logger.WarnContext(ctx, "Budget reservation unavailable; realtime session allowed",
				"entity_kind", entityKind(level.entity), "error", err)
			continue
		}
		if !allowed {
			p.releaseRealtimeReservations(ctx, reservations)
			return false
		}
		reservations = append(reservations, reservedEntity{key: level.entity, amount: cost})
	}
	session.mu.Lock()
	session.reservedEntities = reservations
	session.mu.Unlock()
	return true
}

// releaseRealtimeReservations gives back the budget the session has
// reserved but not spent: the session is over and will never bill it.
func (p *Proxy) releaseRealtimeReservations(ctx context.Context, entities []reservedEntity) {
	if p.budgetReserver == nil {
		return
	}
	for _, entity := range entities {
		if err := p.budgetReserver.Reconcile(ctx, entity.key, -entity.amount); err != nil {
			p.logger.WarnContext(ctx, "Failed to release realtime budget reservation",
				"entity_kind", entityKind(entity.key), "error", err)
		}
	}
}

// realtimeIntervalCost estimates the cost of one interval of a realtime
// session from the model's tariff. It is deliberately conservative: the
// reservation must cover a session that both talks and is billed for the
// answer, so the higher of the providers' audio rates is applied to both
// directions.
func realtimeIntervalCost(price *models.ModelPrice, interval time.Duration) float64 {
	if price == nil {
		return 0
	}
	inputRate := price.InputCostPerAudioToken
	if inputRate == 0 {
		inputRate = price.InputCostPerToken
	}
	outputRate := price.OutputCostPerAudioToken
	if outputRate == 0 {
		outputRate = price.OutputCostPerToken
	}
	if inputRate == 0 && outputRate == 0 {
		return 0
	}
	return interval.Seconds() * realtimeTokensPerSecond * (inputRate + outputRate)
}

// budgetInterval is how often the session re-reserves its budget. The
// router's setting wins over the default, so a test can shorten it.
func (s *realtimeSession) budgetInterval() time.Duration {
	if s.proxy != nil && s.proxy.realtimeBudgetInterval > 0 {
		return s.proxy.realtimeBudgetInterval
	}
	return realtimeBudgetInterval
}

// closeGrace is how long the router waits for the provider's last events.
// The router's setting wins over the default, so a test can shorten it.
func (s *realtimeSession) closeGrace() time.Duration {
	if s.proxy != nil && s.proxy.realtimeCloseGrace > 0 {
		return s.proxy.realtimeCloseGrace
	}
	return realtimeCloseGrace
}

// run drives the session until one side goes away, the session reaches its
// limit, or the budget runs out.
func (s *realtimeSession) run(parent context.Context) {
	ctx, cancel := context.WithTimeout(parent, s.maxDuration)
	defer cancel()
	s.setCancel(cancel)
	s.startBookingWorker()
	s.clientLimiter = newRealtimeSessionRateLimiter(
		s.proxy.realtimeMaxMessagesPerSecond,
		s.proxy.realtimeMaxMBPerSecond,
		s.proxy.realtimeReadLimit(),
	)

	// The relays run on their own context: the session's context is
	// cancelled when the session is over (a timeout, a shutdown), and the
	// provider's last usage still has to be read after that. The relays
	// stop when their sockets are closed.
	relayCtx, stopRelays := context.WithCancel(context.Background())
	defer stopRelays()

	clientDone := make(chan error, 1)
	upstreamDone := make(chan error, 1)
	var relays sync.WaitGroup
	relays.Add(2)
	go func() {
		defer relays.Done()
		clientDone <- s.safeRelay("client to provider", func() error {
			return s.relayClientToUpstream(relayCtx)
		})
	}()
	go func() {
		defer relays.Done()
		upstreamDone <- s.safeRelay("provider to client", func() error {
			return s.relayUpstreamToClient(relayCtx)
		})
	}()

	ping := time.NewTicker(realtimePingInterval)
	defer ping.Stop()
	budget := time.NewTicker(s.budgetInterval())
	defer budget.Stop()

	for {
		select {
		case <-ctx.Done():
			// The router ends the session: the cap is reached or the
			// server is going down. The client is told why, and the
			// provider gets its finishing handshake, so the last
			// segment's usage is still booked.
			if s.shutdownRequestedFlag() || parent.Err() != nil {
				s.setOutcome("server_shutdown")
				s.notifyClient("server_shutdown",
					"The router is shutting down; reconnect to continue the session")
			} else {
				s.setOutcome("session_timeout")
				s.notifyClient("session_timeout",
					"Realtime session closed: the time limit of the session is reached")
			}
			s.finishProvider(upstreamDone)
			s.stopRelays(&relays, stopRelays)
			return
		case <-ping.C:
			s.ping()
			s.proxy.refreshRealtimeLease(ctx, s.member, s.keyID, s.credential.Name, s.clusterGlobal, s.clusterCredential)
		case <-budget.C:
			// Settle the interval that just ended and reserve the next
			// one. A budget that ran out closes the session.
			s.settleRealtimeInterval(ctx)
			if !s.reserveNextInterval(ctx) {
				s.setOutcome("budget_exceeded")
				s.notifyClient("budget_exceeded", "Realtime session closed: the budget is exhausted")
				s.finishProvider(upstreamDone)
				s.stopRelays(&relays, stopRelays)
				return
			}
			// The key's own TPM limit is checked on the same tick: a
			// session that outgrows the limit is closed instead of
			// spending past it.
			if s.realtimeTokenLimitExceeded(ctx) {
				s.setOutcome("rate_limit_exceeded")
				s.notifyClient("rate_limit_exceeded", "Realtime session closed: the token rate limit is exhausted")
				s.finishProvider(upstreamDone)
				s.stopRelays(&relays, stopRelays)
				return
			}
		case err := <-clientDone:
			// The client is gone. Qwen still owes the last segment: it
			// has to be told to finish, and its final usage read.
			s.handleClientGone(err)
			s.finishProvider(upstreamDone)
			s.stopRelays(&relays, stopRelays)
			if errors.Is(err, websocket.ErrReadLimit) {
				// gorilla/websocket already answered with close 1009
				// (message too big); the limit is the router's frame cap.
				s.setOutcome("frame_too_large")
			} else if errors.Is(err, errRealtimeMessageRateLimit) {
				s.setOutcome("message_rate_limit")
			} else {
				s.setOutcome("client_closed")
			}
			return
		case err := <-upstreamDone:
			s.logUpstreamGone(err)
			if s.clientGoneFlag() {
				s.setOutcome("client_closed")
			} else if errors.Is(err, websocket.ErrReadLimit) {
				s.notifyClient("upstream_closed", "The provider closed the realtime session")
				s.setOutcome("upstream_frame_too_large")
			} else {
				s.notifyClient("upstream_closed", "The provider closed the realtime session")
				s.setOutcome("upstream_closed")
			}
			s.stopRelays(&relays, stopRelays)
			return
		}
	}
}

// stopRelays ends the relays and waits for them, so that the usage they
// book is written before the session is settled and taken out of the
// registry.
//
// The sockets are closed first: a relay blocked on a read only returns
// when its socket is closed.
func (s *realtimeSession) stopRelays(relays *sync.WaitGroup, stopRelays context.CancelFunc) {
	if s.upstream != nil {
		_ = s.upstream.Close()
	}
	if s.client != nil {
		_ = s.client.Close()
	}
	stopRelays()
	done := make(chan struct{})
	go func() {
		relays.Wait()
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(s.closeGrace()):
		s.proxy.logger.WarnContext(s.request.Context(),
			"Realtime relays did not stop within the grace period", "session_id", s.sessionID)
	}
}

// reserveNextInterval reserves the next interval of budget, keeping the
// session open only when the budget allows it.
func (s *realtimeSession) reserveNextInterval(ctx context.Context) bool {
	// settleRealtimeInterval already reset the counter before doing I/O.
	return s.proxy.reserveRealtimeInterval(ctx, s)
}

// settleRealtimeInterval reconciles the reservation of the interval that
// just ended with what the session actually cost.
func (s *realtimeSession) settleRealtimeInterval(ctx context.Context) {
	s.mu.Lock()
	entities := s.reservedEntities
	actual := s.intervalActual
	// Keep the previous levels with no outstanding reservation until
	// renewal succeeds. If it fails, close still accounts for final usage
	// received during reconciliation and the provider's shutdown.
	s.reservedEntities = make([]reservedEntity, len(entities))
	for i, entity := range entities {
		s.reservedEntities[i].key = entity.key
	}
	s.intervalActual = 0
	s.mu.Unlock()

	if s.proxy.budgetReserver == nil {
		return
	}
	for _, entity := range entities {
		delta := actual - entity.amount
		if err := s.proxy.budgetReserver.Reconcile(ctx, entity.key, delta); err != nil {
			s.proxy.logger.WarnContext(ctx, "Failed to reconcile realtime budget reservation",
				"entity_kind", entityKind(entity.key), "error", err)
		}
	}
}

// gracefulUpstreamFinish asks the provider to finish the session and waits
// for its last events, so the usage of the final segment is not lost.
//
// Qwen needs it: without session.finish the provider keeps the session
// open and the last response -- with its usage -- never arrives. Gemini
// needs it not: its sessions end with the connection, and the provider's
// goAway/resumption covers the rest.
func (s *realtimeSession) finishProvider(upstreamDone <-chan error) {
	if s.upstream == nil {
		return
	}
	if s.protocol != config.RealtimeProtocolQwen {
		// Gemini has no finishing handshake: the connection is the end of
		// the session, so the provider is told with a close frame.
		s.finishUpstream()
		return
	}
	if s.markFinishSent() {
		// A write that fails means the provider is gone; the wait below
		// returns at once, since the relay ends with the broken socket.
		_ = s.writeUpstream(websocket.TextMessage, []byte(`{"type":"session.finish"}`))
	}
	timer := time.NewTimer(s.closeGrace())
	defer timer.Stop()
	select {
	case err := <-upstreamDone:
		s.logUpstreamGone(err)
	case <-timer.C:
	}
}

// requestUpstreamFinish tells the provider to finish the session, so it
// sends the last usage event before the connection goes away. It is used
// on shutdown, where the client is not there to ask for it.
func (s *realtimeSession) requestUpstreamFinish() {
	if s.protocol != config.RealtimeProtocolQwen || s.upstream == nil {
		return
	}
	if !s.markFinishSent() {
		return
	}
	_ = s.writeUpstream(websocket.TextMessage, []byte(`{"type":"session.finish"}`))
}

// requestShutdown stops the session's loop. The router is going down (or
// the session is over), and the session must end now: the provider's
// socket is closed, its last usage is booked, and the session leaves the
// registry of live sessions.
//
// A session that has not started its loop yet is remembered: the loop
// stops as soon as it starts.
func (s *realtimeSession) requestShutdown() {
	s.mu.Lock()
	cancel := s.cancel
	s.shutdownRequested = true
	s.mu.Unlock()
	if cancel != nil {
		cancel()
	}
}

// setCancel stores the session's stop function and applies a shutdown that
// was requested before the session's loop started.
func (s *realtimeSession) setCancel(cancel context.CancelFunc) {
	s.mu.Lock()
	s.cancel = cancel
	pending := s.shutdownRequested
	s.mu.Unlock()
	if pending {
		cancel()
	}
}

// shutdownRequestedFlag reports whether the shutdown path asked the session
// to stop. It tells the timeout of the session apart from the router's own
// shutdown, so the client is told the right reason.
func (s *realtimeSession) shutdownRequestedFlag() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.shutdownRequested
}

// markFinishSent records that the provider was told to finish, and reports
// whether this call was the one that did it.
func (s *realtimeSession) markFinishSent() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.finishSent {
		return false
	}
	s.finishSent = true
	return true
}

// relayClientToUpstream forwards the client's frames to the provider.
//
// The frames are relayed verbatim: the client's SDK speaks the provider's
// protocol. The one exception is the Live API's setup message, which
// carries the model name -- the router fills in the provider's fully
// qualified model, so the client never has to know the account's project.
//
// The setup is patched whatever the frame's type is: a client that sends
// its setup as a binary frame must not be able to choose the model the
// provider serves (and the session is billed at the configured model's
// price). The frame's type is kept as it was.
func (s *realtimeSession) relayClientToUpstream(ctx context.Context) error {
	for {
		kind, body, err := s.client.ReadMessage()
		if err != nil {
			return err
		}
		if s.clientLimiter != nil && !s.clientLimiter.allow(time.Now(), len(body)) {
			s.notifyClient("rate_limit_exceeded", "Realtime session closed: message rate limit exceeded")
			return errRealtimeMessageRateLimit
		}
		if s.provider.setupModel != "" && !s.setupSent {
			patched, patchErr := s.patchSetupModel(body)
			if patchErr != nil {
				s.notifyClient("invalid_request", "Invalid realtime setup message")
				return patchErr
			}
			body = patched
			s.setupSent = true
		} else if s.provider.setupModel != "" && frameCarriesSetup(body) {
			// A second setup would let the client change the model
			// mid-session.
			s.notifyClient("invalid_request", "The realtime setup message is only allowed once")
			return errors.New("realtime setup sent twice")
		}
		if err := s.writeUpstream(kind, body); err != nil {
			return err
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		default:
		}
	}
}

// safeRelay runs a relay and turns a panic into an error.
//
// The router's own panic recovery covers the handler goroutine only: a
// panic in a relay would otherwise take the whole process down, and one
// session's bad frame must not be able to do that.
func (s *realtimeSession) safeRelay(direction string, relay func() error) (err error) {
	defer func() {
		if rec := recover(); rec != nil {
			s.proxy.logger.ErrorContext(s.request.Context(),
				"Realtime relay panicked",
				"direction", direction, "session_id", s.sessionID,
				"panic", rec, "stack", string(debug.Stack()))
			err = fmt.Errorf("realtime relay panicked: %v", rec)
		}
	}()
	return relay()
}

// frameCarriesSetup reports whether a frame holds a setup message.
func frameCarriesSetup(body []byte) bool {
	var envelope map[string]json.RawMessage
	if err := json.Unmarshal(body, &envelope); err != nil {
		return false
	}
	_, ok := envelope["setup"]
	return ok
}

// patchSetupModel writes the provider's model name into the Live API's
// setup message.
//
// Both the message and its setup must be JSON objects. A JSON null
// unmarshals into a nil map without an error, and writing the model into a
// nil map panics -- in the relay goroutine, which takes the whole router
// down. A client that sends `null` or `{"setup":null}` therefore gets its
// session refused, not a dead process.
func (s *realtimeSession) patchSetupModel(body []byte) ([]byte, error) {
	var envelope map[string]json.RawMessage
	if err := json.Unmarshal(body, &envelope); err != nil {
		return nil, err
	}
	if envelope == nil {
		return nil, errors.New("realtime setup message is not a JSON object")
	}
	setupRaw, ok := envelope["setup"]
	if !ok {
		setupRaw = json.RawMessage(`{}`)
	}
	var setup map[string]json.RawMessage
	if err := json.Unmarshal(setupRaw, &setup); err != nil {
		return nil, err
	}
	if setup == nil {
		return nil, errors.New("realtime setup is not a JSON object")
	}
	model, err := json.Marshal(s.provider.setupModel)
	if err != nil {
		return nil, err
	}
	setup["model"] = model
	encoded, err := json.Marshal(setup)
	if err != nil {
		return nil, err
	}
	envelope["setup"] = encoded
	patched, err := json.Marshal(envelope)
	if err != nil {
		return nil, err
	}
	return patched, nil
}

// relayUpstreamToClient forwards the provider's frames to the client and
// books the usage they report.
func (s *realtimeSession) relayUpstreamToClient(ctx context.Context) error {
	for {
		kind, body, err := s.upstream.ReadMessage()
		if err != nil {
			return err
		}
		s.handleUpstreamFrame(body)
		if err := s.writeClient(kind, body); err != nil {
			// The client is gone, but the provider's last usage still has
			// to be read: keep reading until the provider is done.
			s.markClientGone()
			s.continueUpstream(ctx)
			return err
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		default:
		}
	}
}

// continueUpstream keeps reading the provider after the client is gone, so
// the usage of the last segment is not lost.
func (s *realtimeSession) continueUpstream(ctx context.Context) {
	grace, cancel := context.WithTimeout(ctx, s.closeGrace())
	defer cancel()
	for {
		_, body, err := s.upstream.ReadMessage()
		if err != nil {
			return
		}
		s.handleUpstreamFrame(body)
		select {
		case <-grace.Done():
			return
		default:
		}
	}
}

// handleUpstreamFrame books the usage a provider frame reports.
func (s *realtimeSession) handleUpstreamFrame(body []byte) {
	switch s.protocol {
	case config.RealtimeProtocolQwen:
		s.handleQwenFrame(body)
	case config.RealtimeProtocolGemini:
		s.handleGeminiFrame(body)
	}
}

// ping keeps both sides alive and detects a dead connection.
func (s *realtimeSession) ping() {
	deadline := time.Now().Add(realtimeWriteTimeout)
	if s.upstream != nil {
		_ = s.upstream.WriteControl(websocket.PingMessage, nil, deadline)
	}
	if s.client != nil {
		_ = s.client.WriteControl(websocket.PingMessage, nil, deadline)
	}
}

// writeUpstream sends a frame to the provider.
//
// The write is serialized: the client relay and the session's finishing
// handshake (session.finish) both write here, and gorilla/websocket allows
// only one writer at a time -- two overlapping writes corrupt the frame
// stream.
func (s *realtimeSession) writeUpstream(kind int, body []byte) error {
	s.upstreamWriteMu.Lock()
	defer s.upstreamWriteMu.Unlock()
	if s.upstream == nil {
		return errors.New("realtime upstream is not connected")
	}
	if err := s.upstream.SetWriteDeadline(time.Now().Add(realtimeWriteTimeout)); err != nil {
		return err
	}
	return s.upstream.WriteMessage(kind, body)
}

// writeClient sends a frame to the client.
func (s *realtimeSession) writeClient(kind int, body []byte) error {
	s.writeMu.Lock()
	defer s.writeMu.Unlock()
	if s.client == nil {
		return errors.New("realtime client is not connected")
	}
	if err := s.client.SetWriteDeadline(time.Now().Add(realtimeWriteTimeout)); err != nil {
		return err
	}
	return s.client.WriteMessage(kind, body)
}

// notifyClient tells the client why the session ended, in the shape the
// client expects (an error event for the OpenAI-style protocol, a plain
// JSON object for the Live API).
//
// The client is told once: two paths can reach the same ending (the
// shutdown path and the session's own loop), and a second notice would
// only confuse it.
func (s *realtimeSession) notifyClient(code, message string) {
	s.mu.Lock()
	if s.notified {
		s.mu.Unlock()
		return
	}
	s.notified = true
	s.mu.Unlock()

	payload := map[string]any{
		"type":    "error",
		"code":    code,
		"message": message,
		"error":   map[string]any{"code": code, "message": message, "type": "realtime_error"},
	}
	encoded, err := json.Marshal(payload)
	if err != nil {
		return
	}
	_ = s.writeClient(websocket.TextMessage, encoded)
}

// finishUpstream closes the provider's side of the session.
func (s *realtimeSession) finishUpstream() {
	if s.upstream == nil {
		return
	}
	_ = s.upstream.WriteControl(websocket.CloseMessage,
		websocket.FormatCloseMessage(websocket.CloseNormalClosure, "session closed"),
		time.Now().Add(realtimeWriteTimeout))
}

// close tears the session down and settles its budget.
//
// It is the one cleanup path of a session: the relays are stopped and
// joined before it runs (the session's loop does that), so the usage they
// booked is already written when the reservation is reconciled here.
func (s *realtimeSession) close() {
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return
	}
	s.closed = true
	registered := s.registered
	slotAcquired := s.slotAcquired
	clusterCredential := s.clusterCredential
	s.registered = false
	s.slotAcquired = false
	s.mu.Unlock()

	s.settleRealtimeInterval(context.Background())

	if s.upstream != nil {
		_ = s.upstream.Close()
	}
	if s.client != nil {
		_ = s.client.Close()
	}
	// The provider connection is gone, so the session no longer occupies any
	// admission slot. Give the slots back before draining the spend worker:
	// a slow spend sink must not hold capacity.
	if slotAcquired && s.proxy != nil {
		s.proxy.releaseRealtimeCredential(context.Background(), s.member, s.credential.Name, clusterCredential)
	}
	if registered && s.proxy != nil {
		s.proxy.releaseRealtimeGlobalAndKey(context.Background(), s.member, s.keyID, s.clusterGlobal)
	}
	// The relays are already stopped (run waits for them before the handler
	// closes the session), so no more usage can be queued. Drain the
	// booking worker before leaving the registry: CloseRealtimeSessions
	// waits for the registry to empty, and the spend sinks are shut down
	// only after that.
	s.stopBookingWorker()
	if registered && s.proxy != nil && s.proxy.realtimeSessions != nil {
		s.proxy.realtimeSessions.remove(s)
	}
}

// setOutcome records why the session ended.
func (s *realtimeSession) setOutcome(outcome string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.outcome == "" {
		s.outcome = outcome
	}
}

// clientGoneFlag reports whether the client is already gone.
func (s *realtimeSession) clientGoneFlag() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.clientGone
}

// markClientGone records that the client is gone.
func (s *realtimeSession) markClientGone() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.clientGone = true
}

// logUpstreamGone records why the provider's relay stopped. A normal
// close is not worth a log line; a broken connection is.
func (s *realtimeSession) logUpstreamGone(err error) {
	if err == nil || websocket.IsCloseError(err,
		websocket.CloseNormalClosure,
		websocket.CloseGoingAway,
		websocket.CloseNoStatusReceived,
	) {
		return
	}
	s.proxy.logger.DebugContext(s.request.Context(), "Realtime provider connection closed",
		"error", err, "session_id", s.sessionID)
}

// handleClientGone handles the client disconnecting: the session's final
// usage is still booked by the upstream relay.
func (s *realtimeSession) handleClientGone(err error) {
	s.markClientGone()
	if err != nil && !websocket.IsCloseError(err,
		websocket.CloseNormalClosure,
		websocket.CloseGoingAway,
		websocket.CloseNoStatusReceived,
	) {
		s.proxy.logger.DebugContext(s.request.Context(), "Realtime client disconnected",
			"error", err, "session_id", s.sessionID)
	}
}

// rejectRealtime refuses a realtime session with a plain HTTP error,
// before the WebSocket upgrade.
func (p *Proxy) rejectRealtime(w http.ResponseWriter, r *http.Request, logCtx *RequestLogContext, status int, message string) {
	p.logger.WarnContext(r.Context(), "Realtime session rejected",
		"error_code", status,
		"reason", message,
		"request_id", logCtx.RequestID,
	)
	logCtx.Status = "failure"
	logCtx.HTTPStatus = status
	logCtx.ErrorMsg = message
	// A session that never reached a provider has no cost: the row would
	// be a $0 audit row, and the model is unknown to the client.
	logCtx.Logged = true
	switch status {
	case http.StatusBadGateway:
		WriteErrorBadGateway(w, message)
	case http.StatusBadRequest:
		WriteErrorBadRequest(w, message)
	case http.StatusForbidden:
		WriteErrorForbidden(w, message)
	case http.StatusNotFound:
		WriteErrorNotFound(w, message)
	case http.StatusPaymentRequired:
		WriteErrorPaymentRequired(w, message)
	case http.StatusTooManyRequests:
		WriteErrorRateLimit(w, message)
	default:
		WriteErrorServiceUnavailable(w, message)
	}
}

// writeRealtimeFailure books a failed session that already had a
// credential: a $0 row, so the failure is visible in the spend logs.
func (p *Proxy) writeRealtimeFailure(logCtx *RequestLogContext) {
	if logCtx == nil || logCtx.Logged || logCtx.Credential == nil {
		return
	}
	logCtx.TokenUsage = &converter.TokenUsage{}
	if err := p.logSpendToLiteLLMDB(logCtx); err != nil {
		p.logger.WarnContext(logCtx.Context(), "Failed to log realtime session failure", "error", err)
	}
}

// realtimeReadLimit is the largest WebSocket message the session accepts on
// either side. It comes from server.realtime_max_frame_mb (default 4 MB),
// deliberately independent of max_body_size_mb: an HTTP body limit sized for
// large JSON/image requests must not turn into a per-session message allocation
// of the same size. A Qwen frame with a JPEG in base64 reaches ~700 KB, so
// the 4 MB default leaves room above it.
func (p *Proxy) realtimeReadLimit() int64 {
	mb := p.realtimeMaxFrameMB
	if mb <= 0 {
		mb = config.DefaultRealtimeMaxFrameMB
	}
	// gorilla/websocket enforces SetReadLimit only when it is positive: a
	// wrapped byte count would silently disable the cap, so clamp here too
	// (config validation rejects values above the same bound at load time).
	if mb > config.MaxRealtimeMaxFrameMB {
		mb = config.MaxRealtimeMaxFrameMB
	}
	return int64(mb) * 1024 * 1024
}

// realtimeResumptionHandle reads the Live API's resumption handle from the
// query string.
func realtimeResumptionHandle(query map[string][]string) string {
	for _, key := range []string{"handle", "session_resumption_handle"} {
		for _, value := range query[key] {
			if value != "" {
				return value
			}
		}
	}
	return ""
}
