package proxy

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"net/http"
	"strings"

	"github.com/mixaill76/auto_ai_router/internal/balancer"
	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter"
	anthropicconv "github.com/mixaill76/auto_ai_router/internal/converter/anthropic"
	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"github.com/mixaill76/auto_ai_router/internal/converter/openai"
	"github.com/mixaill76/auto_ai_router/internal/converter/responses"
	"github.com/mixaill76/auto_ai_router/internal/converter/vertex"
	"github.com/mixaill76/auto_ai_router/internal/deepseektools"
	"github.com/mixaill76/auto_ai_router/internal/jsonscan"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb/auth"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	routermodels "github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/moonshottools"
	"github.com/mixaill76/auto_ai_router/internal/ratelimit"
	"github.com/mixaill76/auto_ai_router/internal/responsestore"
	"github.com/mixaill76/auto_ai_router/internal/scope"
	"github.com/mixaill76/auto_ai_router/internal/security"
)

var errServiceTierConfiguration = errors.New("invalid configured service_tier")

type orchestratedRequest struct {
	request *http.Request
	// imageBudget bounds the image downloads performed while converting this
	// request. A request may carry several image_url parts and each one is
	// fetched separately; without a shared budget the added latency is the
	// sum of the per-fetch timeouts, and the router keeps downloading long
	// after the client has gone away.
	imageBudget          *converterutil.ImageFetchBudget
	body                 []byte // body with realModelID substituted (for non-proxy providers)
	proxyBody            []byte // body with original modelID alias (for proxy forwarding)
	proxyPath            string
	baseBody             []byte
	baseProxyBody        []byte
	modelID              string // alias name (for rate limiting, credential lookup, logging)
	realModelID          string // real model name sent to provider (equals modelID if no alias configured)
	baseRealModelID      string
	basePath             string
	streaming            bool
	cred                 *config.CredentialConfig
	isResponsesAPI       bool
	isMessagesAPI        bool
	convertedResp        bool
	convertedMessages    bool
	convertedToResponses bool // true when a /v1/chat/completions request was converted to Responses API shape for a responses_only model
	passthroughResponses bool // true for codex/OpenAI models: Responses API forwarded as-is (no conversion)
	passthroughMessages  bool // true when /v1/messages is forwarded natively (no Messages->Chat->Messages round trip)
	nativeResponses      bool // true when using Phase 4 ProviderResponses converter (Vertex/Anthropic)
	// forcedNativeNonStream is true when force_stream_for_ttft forced the
	// native-Responses upstream request to stream:true for a client that asked
	// for a non-streaming response. The response path then consumes the
	// provider SSE and reassembles it into the non-stream JSON the client
	// expects (see handleSimulatedNonStream).
	forcedNativeNonStream bool
	// forcedPassthroughNonStream is the same idea for codex/OpenAI passthrough
	// Responses requests: the upstream SSE is already Responses-shaped, so the
	// terminal response.completed event is written back as non-stream JSON (see
	// handleSimulatedNonStream).
	forcedPassthroughNonStream bool
	// forcedChatNonStream is true when force_stream_for_ttft forced a
	// chat-shaped request to stream upstream. The response path reassembles it
	// via handleSimulatedNonStream; the flag additionally tells the converter
	// call site to build a streaming upstream request (Vertex/Gemini carry the
	// stream switch in the URL, not the body, so a body-level stream:true alone
	// leaves the upstream non-streaming and TTFT unmeasured).
	forcedChatNonStream bool
	// completionsPath is true when the client called the legacy /v1/completions
	// endpoint. Its SSE carries choices[].text (not choices[].delta.content), so
	// the simulated non-stream path reassembles that legacy shape separately
	// (reassembleCompletions) instead of the chat-shaped one.
	completionsPath      bool
	responsesPrevHandled bool
	responsesMetadata    *responses.ResponsesMetadata // non-nil for Responses API requests
	messagesMetadata     anthropicconv.MessagesAdapterMetadata
	stickyCacheEligible  bool
	// autoCacheControlDisabled mirrors logCtx.OrganizationPolicy.DisablesAutoCacheControl():
	// an organization-level opt-out of InjectCacheControl, independent of
	// stickyCacheEligible and the global session_sticky_auto_cache_control switch.
	autoCacheControlDisabled bool
	// forceStreamForTTFTDisabled mirrors logCtx.OrganizationPolicy.DisablesForceStreamForTTFT():
	// an organization-level opt-out of applyForceStream, independent of the
	// global force_stream_for_ttft switch.
	forceStreamForTTFTDisabled bool
	// cacheControlOutcome mirrors credentialPreparedRequest.cacheControlOutcome
	// for the credential actually used; see that field's doc comment.
	cacheControlOutcome string
	// imageSlot is the concurrent-image-generation slot taken for this request
	// (see Proxy.imageGenerationLimit). proxyRequest defers its release and
	// every retry path acquires through it. nil when the request never touched
	// a limited model (or in tests calling the handlers directly).
	imageSlot *imageGenerationSlot
}

// releaseBodies drops the prepared variants after the last possible retry.
// Streaming handlers keep their own input when they need it for usage or tools.
func (req *orchestratedRequest) releaseBodies() {
	req.body = nil
	req.proxyBody = nil
	req.baseBody = nil
	req.baseProxyBody = nil
	if req.request != nil {
		if route := reasoningRouteFrom(req.request.Context()); route != nil {
			route.cleanable = nil
		}
	}
}

// fillDeepSeekReasoningContent fills every chat body of the request, whichever account ends up receiving it.
func (req *credentialPreparedRequest) fillDeepSeekReasoningContent() {
	const chatPath = "/chat/completions"
	fillBody := strings.HasSuffix(req.path, chatPath)
	fillProxyBody := strings.HasSuffix(req.proxyPath, chatPath)
	switch {
	case fillBody && fillProxyBody:
		req.rewriteStreamBodies(openai.FillMissingReasoningContent)
	case fillBody:
		req.body = openai.FillMissingReasoningContent(req.body)
	case fillProxyBody:
		req.proxyBody = openai.FillMissingReasoningContent(req.proxyBody)
	}
}

func (req *credentialPreparedRequest) rewriteStreamBodies(rewrite func([]byte) []byte) {
	if bytes.Equal(req.body, req.proxyBody) {
		req.body = rewrite(req.body)
		req.proxyBody = req.body
		return
	}
	req.body = rewrite(req.body)
	req.proxyBody = rewrite(req.proxyBody)
}

type credentialPreparedRequest struct {
	body                       []byte
	proxyBody                  []byte
	proxyPath                  string
	realModelID                string
	effortMap                  *config.ReasoningEffortMap // the route's reasoning_effort_map, nil when it has none
	path                       string
	convertedResp              bool
	convertedMessages          bool
	convertedToResponses       bool
	passthroughResponses       bool
	passthroughMessages        bool
	nativeResponses            bool
	forcedNativeNonStream      bool // see orchestratedRequest.forcedNativeNonStream
	forcedPassthroughNonStream bool // see orchestratedRequest.forcedPassthroughNonStream
	forcedChatNonStream        bool // see orchestratedRequest.forcedChatNonStream
	completionsPath            bool // see orchestratedRequest.completionsPath
	messagesMetadata           anthropicconv.MessagesAdapterMetadata
	// billingPriceModelID / billingPrice / billingPriceWindow are this retry
	// candidate's resolved billing price, carried alongside it rather than
	// written into logCtx the moment the balancer selects the candidate: a
	// later check (budgetCoversRetry) can still reject it before any request
	// is sent, and a third-party review found that writing the price early
	// let a rejected candidate's price stick for a fanned-out embeddings
	// request's already-kept replies from an earlier, different provider if
	// the pool then ran out and billed them. The caller applies these via
	// setBillingPrice only once the candidate is actually used (useRetryCredential).
	billingPriceModelID string
	billingPrice        *routermodels.ModelPrice
	billingPriceWindow  string
	// billingPriceSource records which price source (file/DB profile version)
	// produced billingPrice so the retry path can apply it together with the
	// price once this candidate is actually used.
	billingPriceSource priceSourceInfo
	// rpmLease identifies the RPM records the balancer made when it selected
	// this candidate (see ratelimit.RPMLease). It travels with the candidate
	// so a caller that rejects it before dispatch (budgetCoversRetry) can
	// release exactly these records - never another request's record in the
	// same sliding window, which a "newest entry" release could hit under
	// concurrent requests on the same key.
	rpmLease ratelimit.RPMLease
	// cacheControlOutcome is anthropicconv.CacheControlOutcome ("none",
	// "client_supplied", "router_injected"), or "" when this call site never
	// ran InjectCacheControl at all (body wasn't Chat/Messages-shaped yet --
	// a /v1/responses request before its Anthropic/Bedrock conversion;
	// sendToCredential in proxy.go fills this in for that case instead, from
	// the final requestBody). Logged as RequestLogContext.CacheControlOutcome.
	cacheControlOutcome string
}

// orchestrateRequest performs auth and credential selection for an incoming request.
func (p *Proxy) orchestrateRequest(
	w http.ResponseWriter,
	r *http.Request,
	logCtx *RequestLogContext,
) (*orchestratedRequest, bool) {
	r = initializeRetryTrackingContext(r)

	isLiteLLMHealthy := p.isLiteLLMHealthy()

	if !p.authenticateRequest(w, r, logCtx, isLiteLLMHealthy) {
		return nil, false
	}
	logCtx.mark(markAuthenticated)
	markerPresent := credentialDenylistState(r.Context()).markerPresent
	masterKeyAuthenticated := p.isMasterKey(logCtx.Token)
	logCtx.IsProxyRequest = markerPresent && masterKeyAuthenticated
	// Read here: r.URL.Path becomes the upstream's path below.
	logCtx.refusalIsError = refusalIsErrorOnPath(r.URL.Path)
	logCtx.costInBody = p.responseCostInBody && !logCtx.IsProxyRequest && isCostInBodyPath(r.URL.Path)
	if markerPresent && !masterKeyAuthenticated {
		p.logger.WarnContext(r.Context(), "Ignoring untrusted AIR proxy marker",
			"request_id", logCtx.RequestID,
		)
	}
	inboundDenylist, err := trustedInboundCredentialDenylist(r.Context(), masterKeyAuthenticated)
	if err != nil {
		logCtx.Status = "failure"
		logCtx.HTTPStatus = http.StatusBadRequest
		logCtx.ErrorMsg = "Invalid internal routing policy"
		p.logger.WarnContext(r.Context(), "Rejected invalid internal routing policy",
			"error_code", http.StatusBadRequest,
			"error", err,
			"request_id", logCtx.RequestID,
		)
		WriteErrorBadRequest(w, "Invalid internal routing policy")
		return nil, false
	}

	body, modelID, realModelID, streaming, ok := p.readRequestBodyAndSelectModel(w, r, logCtx)
	if !ok {
		return nil, false
	}
	r = withClientServiceTiers(r, logCtx.clientServiceTiers)

	logCtx.RequestEndpoint = r.URL.Path
	logCtx.IsSystemOne = isSystemOnePath(r.URL.Path)
	// One scan of the body's top-level layout answers every question asked
	// about it below (reasoning fields, Responses API shape, Responses
	// metadata); the conversation itself is not decoded for any of them.
	// nil when the body is not a JSON object (multipart, malformed).
	bodyTop := logCtx.scanBody(body)
	logCtx.ReasoningRequested, logCtx.ReasoningSource, logCtx.ThinkingMode = requestReasoningDetailsTop(bodyTop)
	var policyDenylist []string
	if logCtx.OrganizationPolicy != nil {
		policyDenylist = logCtx.OrganizationPolicy.CredentialDenylist()
	}
	// The identity's own metadata may also name credentials to stay off (key,
	// team and organization levels, unioned — see TokenInfo.CredentialDenylist).
	// This is the counterpart of allowed_cred for the "everything but these"
	// case: excluding an account for one key no longer means taking it off
	// every model of the whole organization.
	var metadataDenylist []string
	if logCtx.TokenInfo != nil {
		denylist := logCtx.TokenInfo.CredentialDenylist()
		metadataDenylist = denylist.Names
		p.warnMalformedCredentialRestriction(r.Context(), logCtx, models.CredentialDenylistMetadataField, denylist.Malformed)
	}
	if logCtx.TokenInfo != nil {
		allowlist := logCtx.TokenInfo.CredentialAllowlist()
		p.warnMalformedCredentialRestriction(r.Context(), logCtx, models.CredentialAllowlistMetadataField, allowlist.Malformed)
		if allowlist.Configured {
			logCtx.Scope = logCtx.Scope.RestrictCredentialNames(allowlist.Names)
		}
	}
	// Per-credential cascade overrides were parsed once into logCtx.Scope when the
	// identity's scope was built (scopeContextFromTokenInfo); only the malformed
	// levels need a line here, so the metadata is not read a second time.
	if logCtx.TokenInfo != nil {
		p.warnMalformedCredentialRestriction(
			r.Context(), logCtx, models.CredentialPriorityMetadataField, logCtx.Scope.CredentialPriorityMalformed(),
		)
		p.warnMalformedCredentialRestriction(
			r.Context(), logCtx, models.CredentialWeightMetadataField, logCtx.Scope.CredentialWeightMalformed(),
		)
	}
	effectiveDenylist := mergeCredentialDenylists(inboundDenylist, policyDenylist, metadataDenylist)
	r = withEffectiveCredentialDenylist(r, effectiveDenylist)
	routingExclusions := p.reasoningOnlyExclusions(logCtx.ReasoningRequested)
	reasoningExcluded := maps.Clone(routingExclusions)
	for _, credentialName := range effectiveDenylist {
		// Metadata entries are matched case-insensitively, but every exclusion
		// map here is keyed by the credential's exact configured name, and
		// operators do configure names with capitals. Resolve to the
		// credential's own spelling first, or a lowercased entry never matches
		// and the exclusion silently does nothing.
		canonical := p.balancer.CanonicalCredentialName(credentialName)
		// A proxy-like credential that forwards the denylist is left to the peer
		// it calls: that peer applies the same list to the request it receives,
		// so excluding it here would only narrow routing without adding safety.
		// One that does not forward it — an external gateway over https, a
		// third-party aggregator — enforces nothing of the sort, so excluding it
		// locally is the only thing keeping the request off it. Skipping every
		// proxy credential, as this loop used to, let a denied gateway keep
		// serving the identity that denied it.
		if credential := p.balancer.CredentialByName(canonical); credential != nil &&
			credential.IsProxyLike() && carriesCredentialDenylist(credential) {
			continue
		}
		if routingExclusions == nil {
			routingExclusions = make(map[string]bool)
		}
		routingExclusions[canonical] = true
	}
	// The System One API and every other endpoint are served by disjoint
	// credentials (system_one); a model that has none for this endpoint is
	// refused here rather than reported as out of credentials.
	systemOneExcluded := p.systemOneExclusions(logCtx.IsSystemOne)
	if !p.admitSystemOneRequest(w, logCtx, modelID, streaming, logCtx.IsSystemOne, systemOneExcluded) {
		return nil, false
	}
	if p.rejectCachedImagePolicyRequest(w, r, logCtx, modelID) {
		return nil, false
	}
	for name := range systemOneExcluded {
		if routingExclusions == nil {
			routingExclusions = make(map[string]bool)
		}
		routingExclusions[name] = true
	}
	imageEditExcluded, ok := p.admitImageEdit(w, r, logCtx, modelID, body, routingExclusions)
	if !ok {
		return nil, false
	}
	for _, name := range imageEditExcluded {
		if routingExclusions == nil {
			routingExclusions = make(map[string]bool)
		}
		if reasoningExcluded == nil {
			reasoningExcluded = make(map[string]bool)
		}
		routingExclusions[name] = true
		reasoningExcluded[name] = true
	}
	if r.URL.Path == "/v1/messages" {
		thinkingDisabled := anthropicconv.MessagesThinkingDisabled(bodyTop)
		msgrExcluded := p.messagesReasoningExclusions(modelID, thinkingDisabled)
		if !p.admitMessagesReasoning(w, logCtx, modelID, thinkingDisabled, routingExclusions, msgrExcluded) {
			return nil, false
		}
		for name := range msgrExcluded {
			if routingExclusions == nil {
				routingExclusions = make(map[string]bool)
			}
			if reasoningExcluded == nil {
				reasoningExcluded = make(map[string]bool)
			}
			routingExclusions[name] = true
			reasoningExcluded[name] = true
		}
		fields, err := anthropicconv.InspectMessagesTools(bodyTop)
		if err != nil {
			logCtx.Status, logCtx.HTTPStatus, logCtx.ErrorMsg = "failure", http.StatusBadRequest, err.Error()
			WriteErrorBadRequest(w, err.Error())
			return nil, false
		}
		if fields.Async && !p.admitAsyncTools(w, logCtx, modelID, realModelID, routingExclusions) {
			return nil, false
		}
		if fields.Async || fields.HasErrorFlag {
			r = r.WithContext(context.WithValue(r.Context(), messagesToolFieldsKey{}, fields))
		}
	}
	triedCreds := GetTried(r.Context())
	for name := range routingExclusions {
		triedCreds[name] = true
	}
	r = r.WithContext(SetTried(r.Context(), triedCreds))

	// baseProxyBody: body with the original alias restored.
	// Proxy credentials handle their own model routing, so they must receive the
	// alias ("anthropic/claude-sonnet-4.6"), not the provider-specific real name
	// ("global.anthropic.claude-sonnet-4-6") that was substituted for direct providers.
	// baseBody and baseProxyBody must always change together (drifting apart has
	// caused bugs before), so every rewrite of the base body goes through setBaseBody.
	baseRealModelID := realModelID
	var baseBody, baseProxyBody []byte
	setBaseBody := func(newBody []byte) {
		baseBody = newBody
		baseProxyBody = newBody
		if modelID != baseRealModelID {
			baseProxyBody = openai.ReplaceModelInBody(newBody, baseRealModelID, modelID)
		}
	}
	setBaseBody(body)
	basePath := r.URL.Path

	// Detect Responses API requests and select credential before conversion.
	isResponsesAPI := responses.IsResponsesAPITop(bodyTop) && strings.Contains(r.URL.Path, "/responses")
	isMessagesAPI := r.URL.Path == "/v1/messages"

	var responsesMetadata *responses.ResponsesMetadata
	var prevEntry *responsestore.StoredEntry
	prevEntryHandled := false
	preferredCredentialName := ""

	if isResponsesAPI {
		// Extract Responses-API-only metadata before the fields are deleted.
		meta := responses.ExtractResponsesMetadataTop(bodyTop)
		responsesMetadata = &meta
		if streaming {
			logCtx.responsesStreamEcho = responsesMetadata
		}

		if meta.PreviousResponseID != "" && p.responseStore != nil && nativeWSRoutingFromContext(r.Context()) == nil {
			apiKeyHash := litellmdb.HashToken(logCtx.Token)
			entry, loadErr := p.responseStore.GetEntry(r.Context(), meta.PreviousResponseID, apiKeyHash)
			if loadErr != nil {
				p.logger.WarnContext(r.Context(), "Could not load previous_response_id, proceeding without history",
					"id", meta.PreviousResponseID, "error", loadErr)
			} else {
				prevEntry = entry
				preferredCredentialName = entry.CredentialName
				if logCtx.CacheEligibilitySource == "" {
					// A resolved previous_response_id makes this request
					// cache-eligible on its own (see stickyCacheEligible),
					// independent of any session_id/header/client_id signal
					// -- but only label it when nothing else already did,
					// so a request that also carries a real session keeps
					// that more specific label.
					logCtx.CacheEligibilitySource = "previous_response_id"
				}
			}
		}
	}

	if isResponsesAPI {
		// Handle previous_response_id: prepend the previous entry's accumulated input
		// + output so the model sees the full conversation history. Credential choice
		// depends only on the entry loaded above, not on the body, so this runs before
		// selection and the vision fallback below sees the whole conversation.
		if responsesMetadata.PreviousResponseID != "" && prevEntry != nil && prevEntry.ResponseJSON != nil {
			var accInput json.RawMessage
			if prevEntry.AccumulatedInput != nil {
				accInput = prevEntry.AccumulatedInput
			}
			newBody, prependErr := responses.PrependHistoryToInput(baseBody, accInput, prevEntry.ResponseJSON.Output)
			if prependErr != nil {
				p.logger.WarnContext(r.Context(), "Failed to prepend previous response history, ignoring",
					"id", responsesMetadata.PreviousResponseID, "error", prependErr)
			} else {
				setBaseBody(newBody)
				prevEntryHandled = true
				p.logger.DebugContext(r.Context(), "Prepended previous response history to input",
					"previous_response_id", responsesMetadata.PreviousResponseID,
					"output_items", len(prevEntry.ResponseJSON.Output),
					"credential", preferredCredentialName,
				)
			}
		}

		// Capture the full accumulated input (history + current) for storage.
		// This must happen after any history prepending but before RequestToChat removes
		// "input", and before the vision fallback: the stored history keeps the images.
		//
		// Its only reader is the save-on-completion callback in proxyRequest,
		// which exists under exactly this condition (store=true and a response
		// store configured). Without it the copy would be built -- a full
		// decode and re-encode of the conversation -- and held for the whole
		// stream for nobody.
		if responsesMetadata.Store && p.responseStore != nil {
			responsesMetadata.AccumulatedInput = responses.ExtractInputArray(baseBody)
		}
	}
	p.bindPromptSession(logCtx, baseBody)

	// Screen the request here, not on the client's body as it arrived: a
	// /v1/responses continuation with previous_response_id carries only its new
	// fragment, and the conversation it continues is prepended above. Screening
	// the fragment alone let a client continue a session whose stored history
	// held a flagged phrase and have it forwarded -- the native WebSocket path
	// already screens the full history (see moderationInputHistory); this is the
	// same rule for the REST path. The base body is final at this point (history
	// prepended, still before the credential is picked), so a refusal here takes
	// no rate-limit slot.
	if p.rejectModeratedRequest(w, r, logCtx, baseBody, modelID) {
		return nil, false
	}

	// Images sent to a model configured with supports_vision: false are handled once
	// per request on the base body, before a credential is picked, so a rejected
	// request never takes a rate-limit slot and no slot is held while images are
	// described.
	visionFormat := visionFormatChat
	switch {
	case isResponsesAPI:
		visionFormat = visionFormatResponses
	case isMessagesAPI:
		visionFormat = visionFormatMessages
	}
	// One walk of the base body serves both what follows: the media the
	// request requires of its serving credential (mediaNeeds, used right
	// below by applyMediaRouting) and the media the CLIENT sent, for the spend
	// log (inputMediaInfo, independent of the credential that ends up serving
	// the request). analyzeRequestMedia is the one jsonscan pass that used to
	// be two (detectMediaNeeds's own, gated by a substring prefilter, and this
	// one) -- see its doc comment.
	inputMedia, requestMediaNeeds := analyzeRequestMedia(baseBody, visionFormat)

	// Media capabilities (audio input, client/server-mode video): a request
	// that carries such media must not reach a credential of the model that
	// declared the capability false. Excluded credentials are added to the
	// routing exclusions and to the request-only sticky exclusions (like
	// reasoning-only ones): they stay out on retries, and a session bound to
	// one of them is held rather than rebound. When no permitted credential
	// accepts the media, or the request needs server-mode video (the router
	// has no /v1/files), the request is refused with 400 here, before any
	// provider is called and before a rate-limit slot is taken.
	mediaExcluded, ok := p.applyMediaRouting(w, logCtx, mediaRoutingRequest{
		modelID:             modelID,
		realModelID:         baseRealModelID,
		needs:               requestMediaNeeds,
		permanentExclusions: routingExclusions,
		isResponsesAPI:      isResponsesAPI,
		body:                baseBody,
	})
	if !ok {
		return nil, false
	}
	for name := range mediaExcluded {
		if routingExclusions == nil {
			routingExclusions = make(map[string]bool)
		}
		if reasoningExcluded == nil {
			reasoningExcluded = make(map[string]bool)
		}
		routingExclusions[name] = true
		reasoningExcluded[name] = true
		triedCreds[name] = true
	}
	if len(mediaExcluded) > 0 {
		r = r.WithContext(SetTried(r.Context(), triedCreds))
	}

	// Only the log reads inputMedia, so nothing here waits on the hashes
	// (they are calculated in the background once the request is on its way).
	logCtx.inputMedia = inputMedia
	// The fingerprints start now, before the credential is picked: a request
	// rejected here (a vision-fallback refusal, a cached image-policy refusal)
	// never reaches sendToCredential, and a fingerprint cannot be calculated
	// retroactively.
	logCtx.inputMedia.hashInBackground()
	visionBody, ok := p.applyVisionFallbackToBase(w, r, logCtx, baseBody, modelID, visionFormat)
	if !ok {
		return nil, false
	}
	if visionBody != nil {
		setBaseBody(visionBody)
	}

	logCtx.stickyExclude = routingExclusions
	logCtx.stickyRequestExcluded = reasoningExcluded
	// The concurrent-image-generation slot is checked before selection, not
	// after: selectCredentialForModel commits a rate-limit slot (TryAllowAll)
	// as soon as it picks a credential, and a request refused as busy must not
	// burn its RPM/TPM. The slot is taken here for the route; if the selected
	// credential turns out to serve an unlimited model, the slot is returned
	// right after preparation (see below) so a shared alias never blocks a
	// model that has no cap.
	imageSlot := &imageGenerationSlot{limit: &p.imageGenerationLimit}
	keepImageSlot := false
	defer func() {
		if !keepImageSlot {
			imageSlot.release()
		}
	}()
	selectionExclude := routingExclusions
	if routeImages := p.resolveModelRouteImages(modelID, realModelID); routeImages.hasLimited() && !imageSlot.acquireRoute(routeImages.limitedModels) {
		if !routeImages.allLimited && p.hasAvailableUnlimitedModelRoute(modelID, routeImages, routingExclusions, logCtx.Scope) {
			// A sibling route of the same alias has no concurrent-generation
			// cap and can serve now: steer selection to it instead of
			// refusing the request. The limited models stayed marked skipped
			// in the slot, so a later retry onto one of them still answers
			// busy rather than jumping the full cap.
			selectionExclude = excludeCredentials(routingExclusions, routeImages.limitedCredentials)
		} else {
			writeImageSlotBusy(w, logCtx)
			return nil, false
		}
	}
	cred, ok := p.selectCredentialForModel(w, modelID, p.stickySessionKey(logCtx), preferredCredentialName, selectionExclude, logCtx)
	if !ok {
		return nil, false
	}
	logCtx.mark(markRouted)
	r = withReasoningRoute(r, conversationOwner(preferredCredentialName, logCtx, cred.Name), isResponsesAPI)

	p.logger.DebugContext(r.Context(), "Responses API detection",
		"is_responses_api", isResponsesAPI,
		"is_messages_api", isMessagesAPI,
		"provider", cred.Type,
		"model", modelID,
		"streaming", streaming,
		"url_path", r.URL.Path)

	stickyCacheEligible := logCtx.SessionID != "" || preferredCredentialName != ""
	autoCacheControlDisabled := logCtx.OrganizationPolicy.DisablesAutoCacheControl()
	forceStreamForTTFTDisabled := logCtx.OrganizationPolicy.DisablesForceStreamForTTFT()
	// The base body is final here: one scan for the options that rule out a
	// forced stream serves every attempt of the request.
	r = withForcedStreamKeyScan(r, baseBody)
	credentialReq, prepErr := p.prepareRequestForCredential(
		r,
		baseBody,
		baseProxyBody,
		modelID,
		baseRealModelID,
		basePath,
		streaming,
		cred,
		isResponsesAPI,
		prevEntryHandled,
		stickyCacheEligible,
		autoCacheControlDisabled,
		forceStreamForTTFTDisabled,
	)
	if prepErr != nil {
		var validationErr *converterutil.RequestValidationError
		isValidationErr := errors.As(prepErr, &validationErr)
		status := http.StatusBadRequest
		if errors.Is(prepErr, errServiceTierConfiguration) {
			status = http.StatusInternalServerError
		} else if isValidationErr {
			status = statusForValidationError(validationErr)
		}
		apiName := "request"
		if isResponsesAPI {
			apiName = "Responses API request"
		} else if isMessagesAPI {
			apiName = "Messages API request"
		}
		p.logger.ErrorContext(r.Context(), "Failed to prepare request for credential",
			"error_code", status,
			"credential", cred.Name, "provider", string(cred.Type),
			"model", modelID, "error", prepErr,
			"request_id", logCtx.RequestID)
		logCtx.Status = "failure"
		logCtx.HTTPStatus = status
		logCtx.ErrorMsg = "Failed to convert " + apiName + ": " + prepErr.Error()
		if status == http.StatusInternalServerError {
			WriteErrorInternal(w, "Invalid route configuration")
		} else if isValidationErr {
			writeValidationError(w, validationErr, prepErr.Error())
		} else {
			WriteErrorBadRequest(w, "Failed to convert "+apiName)
		}
		return nil, false
	}
	body = credentialReq.body
	realModelID = credentialReq.realModelID
	r.URL.Path = credentialReq.path
	logCtx.mark(markRequestPrepared)

	// The alias can resolve to a different real model per credential: the
	// slot taken before selection belongs to the route that was actually
	// picked. Return it when the picked route has no cap, and take it when the
	// picked route is capped (the mixed-route pre-check above did not hold it).
	if imageSlot.held {
		if !vertex.LimitsConcurrentImageGenerations(realModelID) {
			imageSlot.release()
		}
	} else if vertex.LimitsConcurrentImageGenerations(realModelID) || imageSlot.skippedModel(realModelID) {
		if !imageSlot.acquire(realModelID) {
			writeImageSlotBusy(w, logCtx)
			return nil, false
		}
	}
	keepImageSlot = true

	logCtx.Credential = cred
	r = markCredentialAsTried(r, cred.Name)

	return &orchestratedRequest{
		request:                    r,
		imageBudget:                p.newImageFetchBudget(),
		body:                       body,
		proxyBody:                  credentialReq.proxyBody,
		proxyPath:                  credentialReq.proxyPath,
		baseBody:                   baseBody,
		baseProxyBody:              baseProxyBody,
		modelID:                    modelID,
		realModelID:                realModelID,
		baseRealModelID:            baseRealModelID,
		basePath:                   basePath,
		streaming:                  streaming,
		cred:                       cred,
		isResponsesAPI:             isResponsesAPI,
		isMessagesAPI:              isMessagesAPI,
		convertedResp:              credentialReq.convertedResp,
		convertedMessages:          credentialReq.convertedMessages,
		convertedToResponses:       credentialReq.convertedToResponses,
		passthroughResponses:       credentialReq.passthroughResponses,
		passthroughMessages:        credentialReq.passthroughMessages,
		nativeResponses:            credentialReq.nativeResponses,
		forcedNativeNonStream:      credentialReq.forcedNativeNonStream,
		forcedPassthroughNonStream: credentialReq.forcedPassthroughNonStream,
		forcedChatNonStream:        credentialReq.forcedChatNonStream,
		completionsPath:            credentialReq.completionsPath,
		responsesPrevHandled:       prevEntryHandled,
		responsesMetadata:          responsesMetadata,
		messagesMetadata:           credentialReq.messagesMetadata,
		stickyCacheEligible:        stickyCacheEligible,
		autoCacheControlDisabled:   autoCacheControlDisabled,
		forceStreamForTTFTDisabled: forceStreamForTTFTDisabled,
		cacheControlOutcome:        credentialReq.cacheControlOutcome,
		imageSlot:                  imageSlot,
	}, true
}

// modelRouteImages describes how the credentials serving a public model alias
// resolve to provider-facing names for the concurrent-image-generation cap.
type modelRouteImages struct {
	// allLimited is true when every credential serving the alias resolves to
	// a model that limits concurrent image generations.
	allLimited bool
	// limitedModels is the distinct limited real model names reachable
	// through the alias.
	limitedModels []string
	// limitedCredentials is the set of credential names whose resolved real
	// model limits concurrent generations.
	limitedCredentials map[string]bool
}

func (r modelRouteImages) hasLimited() bool {
	return len(r.limitedModels) > 0
}

// resolveModelRouteImages maps modelID to the real provider model each
// credential serving it sends the request to, mirroring
// buildCredentialRequestInner's per-credential alias resolution (a proxy-like
// credential keeps the base name). A public alias can resolve to different
// real models per credential, so the limited-model decision must look at
// every route, not just the global alias.
func (p *Proxy) resolveModelRouteImages(modelID, baseRealModelID string) modelRouteImages {
	var route modelRouteImages
	base := baseRealModelID
	if base == "" {
		base = modelID
	}
	addLimited := func(credName, realModel string) {
		if credName != "" {
			if route.limitedCredentials == nil {
				route.limitedCredentials = make(map[string]bool)
			}
			route.limitedCredentials[credName] = true
		}
		for _, existing := range route.limitedModels {
			if existing == realModel {
				return
			}
		}
		route.limitedModels = append(route.limitedModels, realModel)
	}
	if p.modelManager != nil && p.modelManager.IsEnabled() {
		creds := p.modelManager.GetCredentialsForModel(modelID)
		if len(creds) == 0 {
			// Unknown model: selectCredentialForModel refuses it with 404, no
			// image slot to take.
			return route
		}
		for _, credName := range creds {
			realModel := base
			if cred := p.balancer.CredentialByName(credName); cred == nil || !cred.IsProxyLike() {
				if perCred, ok := p.modelManager.GetRealModelNameForCredential(modelID, credName); ok {
					realModel = perCred
				}
			}
			if realModel == "" {
				realModel = modelID
			}
			if vertex.LimitsConcurrentImageGenerations(realModel) {
				addLimited(credName, realModel)
			}
		}
		route.allLimited = len(route.limitedCredentials) == len(creds)
		return route
	}
	if vertex.LimitsConcurrentImageGenerations(modelID) || vertex.LimitsConcurrentImageGenerations(base) {
		realModel := base
		if !vertex.LimitsConcurrentImageGenerations(realModel) {
			realModel = modelID
		}
		addLimited("", realModel)
		route.allLimited = true
	}
	return route
}

// hasAvailableUnlimitedModelRoute reports whether a credential that does NOT
// resolve to a concurrent-generation-limited model can serve modelID right now
// (not excluded, visible, not banned/dead, with rate-limit headroom). It only
// checks preconditions without committing a rate-limit slot.
func (p *Proxy) hasAvailableUnlimitedModelRoute(modelID string, route modelRouteImages, exclude map[string]bool, visibility scope.Context) bool {
	if p.modelManager == nil {
		return false
	}
	for _, credName := range p.modelManager.GetCredentialsForModel(modelID) {
		if route.limitedCredentials[credName] {
			continue
		}
		if exclude != nil && exclude[credName] {
			continue
		}
		if p.balancer.CredentialAvailable(credName, modelID, visibility) {
			return true
		}
	}
	return false
}

// excludeCredentials returns a copy of base with every name in extra marked
// excluded. The caller's map is never mutated: routing exclusions also feed
// the tried-credential set, and a credential skipped for the first selection
// must stay reachable by a retry.
func excludeCredentials(base, extra map[string]bool) map[string]bool {
	out := maps.Clone(base)
	if out == nil {
		out = make(map[string]bool)
	}
	for name := range extra {
		out[name] = true
	}
	return out
}

// prepareRequestForCredential builds the outbound request for a credential, cleans
// up client params the upstream would reject (see sanitizeClientParams) and, for a
// vLLM deployment, fills in the deployment's default request params (LiteLLM
// litellm_params such as chat_template_kwargs or temperature). Every dispatch path
// (first attempt, retry, fallback) goes through here, so a retried request keeps the
// same defaults.
func (p *Proxy) prepareRequestForCredential(
	r *http.Request,
	baseBody []byte,
	baseProxyBody []byte,
	modelID string,
	baseRealModelID string,
	basePath string,
	streaming bool,
	cred *config.CredentialConfig,
	isResponsesAPI bool,
	prevEntryHandled bool,
	stickyCacheEligible bool,
	autoCacheControlDisabled bool,
	forceStreamForTTFTDisabled bool,
) (credentialPreparedRequest, error) {
	req, err := p.buildCredentialRequest(r, baseBody, baseProxyBody, modelID, baseRealModelID,
		basePath, streaming, cred, isResponsesAPI, prevEntryHandled, stickyCacheEligible, autoCacheControlDisabled, forceStreamForTTFTDisabled)
	if err != nil {
		return req, err
	}
	req.cleanForeignHistory(r.Context(), cred, isDeepSeekModel(req.realModelID) || isDeepSeekModel(modelID))
	req.body = p.sanitizeClientParams(r, modelID, cred, req)
	// Ingress strips client-supplied tiers. Use the outgoing path: a Messages
	// request can become Chat Completions. Leave retry and proxy bodies untouched.
	if p.modelManager != nil {
		if tier := p.modelManager.GetServiceTier(modelID, cred.Name); tier != "" {
			if cred.EffectiveProviderType() != config.ProviderTypeOpenAI ||
				(req.path != "/v1/chat/completions" && req.path != "/v1/responses") {
				return req, fmt.Errorf("%w: requires an OpenAI-compatible Chat or Responses route", errServiceTierConfiguration)
			}
			// Recheck the resolved model: DB mappings can change after startup.
			if err := anthropicconv.ValidateServiceTier(tier, req.realModelID); err != nil {
				return req, fmt.Errorf("%w: %s", errServiceTierConfiguration, err)
			}
			req.body = openai.ApplyDefaultParams(req.body, map[string]any{"service_tier": tier})
		}
	}
	// The suffix check also accepts "/responses" (not just "/chat/completions")
	// so a vLLM deployment's litellm_params defaults (chat_template_kwargs,
	// temperature, ...) still apply for a model_info.mode:"responses" entry --
	// LiteLLM applies these regardless of API shape -- and for a
	// responses_only model whose /v1/chat/completions request
	// buildCredentialRequest just converted: req.path is "/v1/responses" by
	// this point (see the responses_only branch above), but ApplyDefaultParams
	// itself is shape-agnostic (it just sets whatever top-level JSON keys the
	// client didn't), so there's no reason the client's original API shape
	// should matter here.
	if cred.Type != config.ProviderTypeVLLM || p.modelManager == nil ||
		(!strings.HasSuffix(req.path, "/chat/completions") && !strings.HasSuffix(req.path, "/responses")) {
		return req, err
	}
	if defaults := p.modelManager.GetDefaultParamsForCredential(modelID, cred.Name); len(defaults) > 0 {
		if strings.HasSuffix(req.path, "/responses") {
			defaults = openai.ResponsesDefaultParams(defaults)
		}
		req.body = openai.ApplyDefaultParams(req.body, defaults)
	}
	return req, nil
}

// sanitizeClientParams fixes client params that would only earn a 400 from the
// upstream, on OpenAI-shaped bodies (Chat Completions, and Responses forwarded
// natively): it drops an empty tools array with its tool_choice and
// parallel_tool_calls, rewrites the reasoning effort through the model's
// reasoning_effort_map, and then applies the reasoning model param rules
// (openai.ReplaceBodyParam / ReplaceResponsesBodyParam). Those rules run last
// because whether sampling params may stay depends on the effort the upstream
// actually receives. Proxy-like credentials are skipped: the peer router owns
// that model's config and does the same on its side.
func (p *Proxy) sanitizeClientParams(r *http.Request, modelID string, cred *config.CredentialConfig, req credentialPreparedRequest) []byte {
	chatShaped := strings.HasSuffix(req.path, "/chat/completions")
	if cred.IsProxyLike() ||
		(!chatShaped && !req.passthroughResponses && !req.nativeResponses && !req.convertedToResponses) {
		return req.body
	}
	// DropEmptyTools, MapReasoningEffort and the reasoning-model parameter
	// rules, applied as one run so the body is read once for all three.
	rules := openai.ClientParamRules{ModelID: req.realModelID, Chat: chatShaped}
	if req.effortMap != nil {
		rules.MapEffort = func(v string) (string, bool) {
			mapped, changed := req.effortMap.Resolve(v)
			if changed {
				p.logger.DebugContext(r.Context(), "Rewrote reasoning effort via reasoning_effort_map",
					"model", modelID, "credential", cred.Name, "from", v, "to", mapped)
			}
			return mapped, changed
		}
	}
	body := rules.Apply(req.body)
	// DeepSeek's flash model cannot run the built-in web search/fetch tools
	// itself (web_search is rejected outright, web_fetch is ignored), so the
	// router takes them over: the built-in tools become function tools the
	// model can call, and the router runs them itself.
	//
	// This runs after the conversion above, so the body is Chat-shaped for
	// both client shapes (/v1/chat/completions and a /v1/responses request
	// converted to Chat), which is the shape the model actually answers in.
	// Moonshot's models cannot run the built-in search/fetch tools either:
	// the built-in $web_search was switched off on 2026-10-20 and its
	// replacement is Moonshot's own REST APIs, which the model cannot
	// reach. The router takes the built-in tools over the same way.
	if p.moonshotToolsEnabled && moonshotToolsEnabledFor(modelID, cred) {
		rewritten, plan, rewriteErr := moonshottools.RewriteRequest(body)
		switch {
		case rewriteErr != nil:
			p.logger.WarnContext(r.Context(), "Could not rewrite the built-in search tools for the router-run adapter",
				"model", modelID, "credential", cred.Name, "error", rewriteErr)
		case plan != nil:
			body = rewritten
			p.logger.DebugContext(r.Context(), "Router will run the built-in search/fetch tools itself",
				"model", modelID, "credential", cred.Name, "plan", describeMoonshotToolPlan(plan))
		}
	}
	if deepSeekNativeMode(modelID, req.realModelID, cred, body) {
		// DeepSeek runs these itself; its own tool type would collide with
		// the adapter's function of the same name.
		return body
	}
	return p.applyDeepSeekToolTools(r, modelID, req.realModelID, cred, body)
}

// routerRunsBuiltInTools reports whether the router would run one of the
// built-in tools for this request -- the Moonshot adapter's or DeepSeek's.
//
// It is the passthrough branch's question: a request that carries a built-in
// tool the router runs must be diverted to the conversion path (where the
// adapter takes the tool over), because the provider would refuse the
// built-in tool as it is.
func (p *Proxy) routerRunsBuiltInTools(modelID, realModelID string, cred *config.CredentialConfig, body []byte) bool {
	if p.moonshotToolsEnabled && moonshotToolsEnabledFor(modelID, cred) &&
		moonshottools.HasBuiltInTool(body) {
		return true
	}
	if p.deepSeekToolsEnabled && deepSeekToolsEnabledFor(modelID, realModelID, cred) &&
		deepseektools.HasBuiltInTool(body) && !deepSeekNativeMode(modelID, realModelID, cred, body) {
		return true
	}
	return false
}

// applyDeepSeekToolTools replaces the built-in search/fetch tools with the
// adapter's function tools, when the request and the credential call for it.
//
// It returns the body unchanged for every other request: a model that can
// run the tools itself, a request without them, or a credential that is not
// DeepSeek's.
func (p *Proxy) applyDeepSeekToolTools(r *http.Request, modelID, realModelID string, cred *config.CredentialConfig, body []byte) []byte {
	if !p.deepSeekToolsEnabled || !deepSeekToolsEnabledFor(modelID, realModelID, cred) {
		return body
	}
	if deepSeekNativeMode(modelID, realModelID, cred, body) {
		return body
	}
	plan := deepseektools.PlanTools(body)
	if plan.Empty() {
		return body
	}
	rewritten, rewrittenPlan, err := deepseektools.RewriteRequest(body)
	if err != nil {
		p.logger.WarnContext(r.Context(), "Could not rewrite the built-in search tools for the router-run adapter",
			"model", modelID, "credential", cred.Name, "error", err)
		return body
	}
	p.logger.DebugContext(r.Context(), "Router will run the built-in search/fetch tools itself",
		"model", modelID, "credential", cred.Name, "plan", describeToolPlan(rewrittenPlan))
	return rewritten
}

// applyAnthropicDefaultMaxTokens gives a Claude request the default max_tokens when the
// client sent no limit (null counts as none): the converter's 4096 is spent on thinking
// and leaves no answer. It runs after the key budget check, which keeps its own
// estimate. Only Claude models on Anthropic-wire providers; /v1/messages bodies and
// requests relayed to another router are left as they are.
func (p *Proxy) applyAnthropicDefaultMaxTokens(cred *config.CredentialConfig, prepared *orchestratedRequest, realModelID string, body []byte) []byte {
	if prepared.passthroughMessages || prepared.passthroughResponses || prepared.convertedToResponses ||
		prepared.completionsPath || !anthropicconv.IsKnownClaudeModel(realModelID) {
		return body
	}
	switch cred.EffectiveProviderType() {
	case config.ProviderTypeAnthropic, config.ProviderTypeCometAPI, config.ProviderTypeProMan, config.ProviderTypeBedrock:
	default:
		return body
	}
	maxTokens := p.anthropicDefaultMaxTokens
	if maxTokens <= 0 {
		maxTokens = config.AnthropicDefaultMaxTokens
	}
	defaults := map[string]any{"max_tokens": maxTokens}
	if prepared.nativeResponses {
		defaults = openai.ResponsesDefaultParams(defaults)
	}
	body = openai.DropNullParams(body, "max_tokens", "max_completion_tokens", "max_output_tokens")
	return openai.ApplyDefaultParams(body, defaults)
}

func (p *Proxy) buildCredentialRequest(
	r *http.Request,
	baseBody []byte,
	baseProxyBody []byte,
	modelID string,
	baseRealModelID string,
	basePath string,
	streaming bool,
	cred *config.CredentialConfig,
	isResponsesAPI bool,
	prevEntryHandled bool,
	stickyCacheEligible bool,
	autoCacheControlDisabled bool,
	forceStreamForTTFTDisabled bool,
) (credentialPreparedRequest, error) {
	req, err := p.buildCredentialRequestInner(r, baseBody, baseProxyBody, modelID, baseRealModelID,
		basePath, streaming, cred, isResponsesAPI, prevEntryHandled, stickyCacheEligible, autoCacheControlDisabled)
	if err != nil {
		return req, err
	}
	if isDeepSeekModel(req.realModelID) || isDeepSeekModel(modelID) {
		req.fillDeepSeekReasoningContent()
	}
	return p.applyForceStream(req, streaming, cred, r, forceStreamForTTFTDisabled), nil
}

// isChatShapedPath reports whether path is one force_stream_for_ttft may touch:
// the request/response shapes the simulated non-stream path can rebuild (chat
// completions, Anthropic messages, the Responses API and legacy completions —
// the last two handled by their own branches below). Embeddings, images and
// other non-chat endpoints are deliberately not chat-shaped: forcing
// stream:true there is rejected by the provider and breaks a request that
// otherwise worked.
func isChatShapedPath(path string) bool {
	switch path {
	case "/v1/chat/completions", "/v1/messages", "/v1/responses", "/v1/completions":
		return true
	default:
		return false
	}
}

// applyForceStream mutates the outbound body to force "stream": true when the
// force_stream_for_ttft toggle is on and the client asked for a non-stream
// response. The upstream then responds with SSE, which the response path
// reassembles back into the non-stream JSON the client expects (see
// handleSimulatedNonStream). Only chat-shaped requests are eligible: every
// provider this router already streams to understands stream:true. Native and
// passthrough Responses API requests (native provider formats), responses_only
// conversions and proxy-like (AIR-to-AIR) chains are left untouched — they
// keep their existing behavior and merely miss the TTFT. forceStreamForTTFTDisabled
// mirrors logCtx.OrganizationPolicy.DisablesForceStreamForTTFT(): an
// organization that opted out keeps the request as the client sent it,
// regardless of the global toggle.
func (p *Proxy) applyForceStream(req credentialPreparedRequest, streaming bool, cred *config.CredentialConfig, r *http.Request, forceStreamForTTFTDisabled bool) credentialPreparedRequest {
	if !p.forceStreamForTTFT || streaming || forceStreamForTTFTDisabled {
		return req
	}
	// Only chat-shaped requests are eligible: the simulated response path can
	// rebuild their non-stream body, and every provider this router streams to
	// understands a forced stream. Embeddings, images and any other non-chat
	// endpoint must never be touched — a stray "stream": true there is rejected
	// by the provider (e.g. gpt-image-1-mini 400 "unknown parameter: stream")
	// while the original non-stream request worked.
	if !isChatShapedPath(req.path) {
		return req
	}
	if cred.IsProxyLike() {
		// Proxy-like (AIR-to-AIR) chains forward the body as-is and their
		// response path streams SSE straight to this router's client without
		// ever reaching handleSimulatedNonStream's reassembly — forcing
		// stream:true would hand a non-streaming client raw SSE.
		return req
	}
	if vertex.SkipsForceStreamForTTFT(req.realModelID) {
		// Nano Banana 3 can return an 8K image inline; the request already works
		// non-streamed, and forcing a stream here would add the simulated-
		// non-stream reassembly's extra in-memory copies on top of an already
		// large body.
		return req
	}
	if blocker := forcedStreamBlockerForAttempt(r.Context(), req.body, nil); blocker != "" {
		// The provider refuses this option with stream:true (or silently does
		// not stream): the request worked non-streamed, so it goes as the
		// client sent it and only misses the TTFT. Checked before every
		// branch that forces a stream, the Responses ones included.
		p.logger.DebugContext(r.Context(), "Request not forced to stream upstream",
			"credential", cred.Name, "path", req.path, "model", req.realModelID, "option", blocker)
		return req
	}
	if req.nativeResponses {
		// Native Responses (Anthropic, Vertex): forcing stream:true on the
		// Responses-shaped body makes the provider converter emit the
		// provider's own streaming request (Anthropic's `stream` field). For
		// Vertex the streaming switch is the URL, driven by mode.IsStreaming
		// at the converter call site, which reads forcedNativeNonStream. The
		// provider SSE is then folded back into a single non-stream JSON via
		// ProviderResponses.StreamTo's onComplete callback (see
		// handleSimulatedNonStream).
		req.rewriteStreamBodies(setStreamTrue)
		req.forcedNativeNonStream = true
		p.logger.DebugContext(r.Context(), "Forced streaming upstream for non-streaming native Responses request",
			"credential", cred.Name, "path", req.path, "model", req.realModelID)
		return req
	}
	if req.passthroughResponses {
		// Codex/OpenAI passthrough Responses API: the provider speaks the
		// Responses wire format natively, so forcing stream:true is a plain
		// body flag and the SSE it returns is already Responses-shaped — the
		// terminal response.completed event carries the whole final Response,
		// which handleSimulatedNonStream writes back as non-stream
		// JSON (no converter round-trip needed).
		req.rewriteStreamBodies(setStreamTrue)
		req.forcedPassthroughNonStream = true
		p.logger.DebugContext(r.Context(), "Forced streaming upstream for non-streaming passthrough Responses request",
			"credential", cred.Name, "path", req.path, "model", req.realModelID)
		return req
	}
	// OpenAI-wire bodies (chat completions and the legacy completions)
	// additionally ask for usage in the stream: without
	// stream_options.include_usage the stream carries none, the rebuilt answer
	// has no usage and billing falls back to an estimate.
	includeUsage := req.path == "/v1/chat/completions" || req.path == "/v1/completions"
	req.rewriteStreamBodies(func(body []byte) []byte {
		out, _ := forcedStreamRequestBody(body, forcedStreamOptions{includeUsage: includeUsage})
		return out
	})
	// Chat-shaped request forced to stream. Recorded so the converter mode can
	// set IsStreaming=true: for Vertex/Gemini the streaming switch is the URL
	// (streamGenerateContent?alt=sse), not a body field, so the body-level
	// stream:true alone would leave the upstream non-streaming and TTFT unmeasured.
	req.forcedChatNonStream = true
	p.logger.DebugContext(r.Context(), "Forced streaming upstream for non-streaming request",
		"credential", cred.Name, "path", req.path, "model", req.realModelID)
	return req
}

type responsesRouteKind uint8

const (
	responsesViaChat responsesRouteKind = iota
	responsesPassthrough
	responsesNativeConverter
)

// responsesRoute is shared by media admission and request preparation. A
// native converter still translates the request into a provider-specific API.
func (p *Proxy) responsesRoute(modelID, realModelID string, cred *config.CredentialConfig, body []byte) responsesRouteKind {
	mm := p.modelManager
	// Router-managed tools must run through their adapter.
	if mm != nil && mm.IsPassthroughResponsesForProvider(modelID, cred.Name, cred.Type) &&
		!p.routerRunsBuiltInTools(modelID, realModelID, cred, body) {
		return responsesPassthrough
	}
	effectiveType := cred.EffectiveProviderType()
	if responses.HasNativeResponsesForModel(effectiveType, realModelID) &&
		(mm == nil || !mm.HasPassthroughResponsesOverride(modelID, cred.Name)) {
		return responsesNativeConverter
	}
	// Only direct OpenAI-wire providers (including vLLM) honor the Responses
	// URL for responses_only. Other providers build their own URLs and bodies.
	if !cred.IsProxyLike() && effectiveType == config.ProviderTypeOpenAI &&
		mm != nil && mm.IsResponsesOnlyForCredential(modelID, cred.Name) {
		return responsesPassthrough
	}
	return responsesViaChat
}

func (p *Proxy) buildCredentialRequestInner(
	r *http.Request,
	baseBody []byte,
	baseProxyBody []byte,
	modelID string,
	baseRealModelID string,
	basePath string,
	streaming bool,
	cred *config.CredentialConfig,
	isResponsesAPI bool,
	prevEntryHandled bool,
	stickyCacheEligible bool,
	autoCacheControlDisabled bool,
) (credentialPreparedRequest, error) {
	body := baseBody
	proxyBody := baseProxyBody
	realModelID := baseRealModelID
	if cred.Type == config.ProviderTypeAIR {
		var err error
		proxyBody, err = replaceRequestModel(proxyBody, r.Header.Get("Content-Type"), modelID)
		if err != nil {
			return credentialPreparedRequest{}, err
		}
	}
	if !cred.IsProxyLike() && p.modelManager != nil {
		if credRealName, ok := p.modelManager.GetRealModelNameForCredential(modelID, cred.Name); ok && credRealName != realModelID {
			p.logger.DebugContext(r.Context(), "Re-resolved real model name for credential",
				"alias", modelID,
				"old_real", realModelID,
				"new_real", credRealName,
				"credential", cred.Name,
			)
			body = openai.ReplaceModelInBody(body, realModelID, credRealName)
			realModelID = credRealName
		}
	}
	if isSystemOnePath(basePath) {
		// Native System One: the body goes upstream as the client sent it, with
		// only the model id swapped above. None of the chat/messages/responses
		// conversions or chat-only cleanups below apply.
		return credentialPreparedRequest{
			body:        body,
			proxyBody:   proxyBody,
			proxyPath:   basePath,
			realModelID: realModelID,
			path:        basePath,
		}, nil
	}
	requestAPI := anthropicconv.ChatAPI
	var messagesReasoning *config.MessagesReasoning
	if basePath == "/v1/messages" {
		requestAPI = anthropicconv.MessagesAPI
		if p.modelManager != nil {
			messagesReasoning = p.modelManager.GetMessagesReasoning(modelID, cred.Name)
		}
		if err := anthropicconv.ValidateMessagesReasoning(body, messagesReasoning); err != nil {
			return credentialPreparedRequest{}, err
		}
	} else if isResponsesAPI {
		requestAPI = anthropicconv.ResponsesAPI
	}
	if err := anthropicconv.ValidateToolChoice(body, realModelID, requestAPI); err != nil {
		return credentialPreparedRequest{}, err
	}
	if err := anthropicconv.ValidateThinkingControls(body, realModelID, requestAPI); err != nil {
		return credentialPreparedRequest{}, err
	}
	for _, tier := range clientServiceTiers(r.Context()) {
		if err := anthropicconv.ValidateServiceTier(tier, realModelID); err != nil {
			return credentialPreparedRequest{}, err
		}
	}

	effectiveType := cred.EffectiveProviderType()
	var cacheControlOutcome anthropicconv.CacheControlOutcome
	if p.stickyAutoCacheCtrl &&
		stickyCacheEligible &&
		!autoCacheControlDisabled &&
		(effectiveType == config.ProviderTypeAnthropic || effectiveType == config.ProviderTypeCometAPI || effectiveType == config.ProviderTypeProMan || effectiveType == config.ProviderTypeBedrock) &&
		!isResponsesAPI {
		// isResponsesAPI excluded deliberately: body is still Responses-API-shaped
		// here (input/instructions, no messages/system) for every nativeResponses
		// credential, so InjectCacheControlOutcome could only ever report
		// CacheControlNone -- a misleading "nothing to do" that would make
		// sendToCredential (proxy.go) skip its own, later re-check on the
		// properly Anthropic/Bedrock-shaped requestBody. Leaving
		// cacheControlOutcome at its zero value here means "not checked yet",
		// which is exactly what tells that later check to run.
		body, cacheControlOutcome = anthropicconv.InjectCacheControlOutcome(body)
	}

	req := credentialPreparedRequest{
		body:        body,
		proxyBody:   proxyBody,
		proxyPath:   basePath,
		realModelID: realModelID,
		path:        basePath,
		// The legacy /v1/completions endpoint answers with choices[].text, a
		// different SSE/JSON shape than Chat Completions' choices[].delta.content;
		// the simulated non-stream reassembly branches on this.
		completionsPath: basePath == "/v1/completions",
		// cacheControlOutcome is "" (its zero value) here whenever the body
		// at this point isn't Chat/Messages-shaped yet -- a /v1/responses
		// request, still input/instructions-shaped. sendToCredential
		// (proxy.go) re-checks after the Responses->Anthropic/Bedrock
		// conversion and fills this in for that case; see its own comment.
		cacheControlOutcome: string(cacheControlOutcome),
	}
	if p.modelManager != nil {
		req.effortMap = p.modelManager.GetReasoningEffortMap(modelID, cred.Name)
	}
	if basePath == "/v1/messages" {
		fields, _ := r.Context().Value(messagesToolFieldsKey{}).(anthropicconv.MessagesToolFields)
		// A catalog refresh can change a credential's protocol between attempts.
		if fields.Async && !p.supportsAsyncTools(cred, modelID, realModelID) {
			return req, converterutil.NewRequestValidationError("tools", noAsyncToolsRoute)
		}
		if cred.IsProxyLike() {
			// Proxy-like credentials (AIR-to-AIR chaining) forward the original
			// Anthropic-shaped request/path as-is; the downstream peer does its
			// own routing and conversion, same as the Responses API passthrough.
			return req, nil
		}
		if effectiveType == config.ProviderTypeBedrock && (fields.Async || fields.HasErrorFlag) && converter.IsAnthropicBedrockModel(realModelID) {
			// Only the request is native. Responses still need AWS EventStream decoding.
			req.convertedMessages = true
			var err error
			req.body, err = anthropicconv.NormalizeMessagesForBedrock(body, realModelID)
			return req, err
		}
		if fields.Async || (p.modelManager != nil && p.modelManager.IsPassthroughMessagesForProvider(modelID, cred.Name, effectiveType)) {
			// Anthropic-wire-compatible provider (Anthropic itself, or CometAPI in its
			// default Anthropic-protocol mode): the client and the upstream already
			// speak the same wire format, so skip the Messages->Chat->Messages round
			// trip and forward body (already carrying realModelID) as-is, aside from
			// the thinking/anthropic_beta normalization real Anthropic API requests
			// still need (see NormalizeMessagesForPassthrough).
			// The response goes back to the client as the provider sent it (model
			// renamed): proxy.go and handleMessagesAPIStreaming skip ChatToMessages
			// when passthroughMessages is set; non-stream billing still reads the
			// Chat form ResponseTo builds.
			passthroughBody, err := anthropicconv.NormalizeMessagesForPassthroughWithReasoning(
				body, realModelID, cred.Type == config.ProviderTypeAnthropic, messagesReasoning)
			if err != nil {
				return req, err
			}
			req.body = passthroughBody
			req.convertedMessages = true
			req.passthroughMessages = true
			return req, nil
		}
		if effectiveType != config.ProviderTypeOpenAI && messagesReasoning != nil {
			// Non-OpenAI providers go through the Chat form and are converted
			// back to their own wire format. Only adaptive_effort applies
			// there (Claude and native-adaptive models); budget tiers belong
			// to the generic OpenAI-compatible Messages-to-Chat conversion.
			messagesReasoning = &config.MessagesReasoning{AdaptiveEffort: messagesReasoning.AdaptiveEffort}
			if messagesReasoning.AdaptiveEffort == "" {
				messagesReasoning = nil
			}
		}
		// A Messages client such as Claude Code sends thinking controls to every
		// model; on one that does not reason they must not become an effort it
		// rejects. A route with its own effort settings is left to them, and so
		// is vLLM: it takes the field and serves a model under any name.
		omitThinking := effectiveType == config.ProviderTypeOpenAI && cred.Type != config.ProviderTypeVLLM &&
			messagesReasoning == nil && req.effortMap == nil && openai.RejectsReasoningEffort(realModelID)
		chatBody, metadata, err := anthropicconv.MessagesToChatWithReasoning(body, messagesReasoning, omitThinking)
		if err != nil {
			return req, err
		}
		req.body = chatBody
		req.path = "/v1/chat/completions"
		req.convertedMessages = true
		req.messagesMetadata = metadata
		return req, nil
	}
	if !isResponsesAPI {
		// EffectiveProviderType() == ProviderTypeOpenAI covers both a genuine OpenAI-wire
		// credential and a vLLM one (EffectiveProviderType maps vLLM -> OpenAI for exactly
		// this kind of wire-protocol decision) -- the only two BuildURL cases that honor
		// req.path (default: "URL constructed by proxy based on cred.BaseURL + path").
		// Every other provider type (vertex-ai, gemini, anthropic/cometapi/proman,
		// bedrock) has its own hardcoded BuildURL case that ignores req.path entirely
		// (e.g. Anthropic always builds .../v1/messages) and its own request converter
		// that expects a Chat-shaped body (OpenAIToVertex, OpenAIToAnthropic, ...), not
		// the Responses-shaped one (input, no messages) this branch produces. Without this
		// check, responses_only:true on a model whose credential isn't OpenAI/vLLM -- a
		// config typo, or a credential later changed type -- silently sends a
		// Responses-shaped body into a Chat-shaped converter/URL and fails with no useful
		// diagnostic, on every single request to that model.
		if !cred.IsProxyLike() && cred.EffectiveProviderType() == config.ProviderTypeOpenAI &&
			strings.Contains(basePath, "/chat/completions") &&
			p.modelManager != nil && p.modelManager.IsResponsesOnlyForCredential(modelID, cred.Name) {
			// This model's upstream only accepts the Responses API (see
			// config.ModelRPMConfig.ResponsesOnly) -- the client called
			// /v1/chat/completions, so convert its request to Responses API
			// shape and send it to the provider's /v1/responses instead. The
			// response side (ResponseToChat / TransformResponsesStreamToChat)
			// converts back before the client ever sees a Responses-shaped
			// body. Proxy-like credentials are excluded: a chained AIR
			// instance does its own model-specific handling on the request
			// it actually receives.
			// The reasoning model sampling rule is applied after conversion, by
			// sanitizeClientParams, on the effort the Responses body ends up with.
			responsesBody, err := responses.ChatRequestToResponses(body)
			if err != nil {
				return req, err
			}
			req.body = responsesBody
			// req.proxyBody/req.proxyPath are deliberately left at their
			// defaults (baseProxyBody, the alias-restored *Chat Completions*
			// body, and basePath, "/v1/chat/completions") rather than the
			// Responses-shaped conversion above: a fallback proxy-like
			// credential (TryFallbackProxy forwards proxyBody/proxyPath, not
			// body/path) is itself an AIR instance that does its own
			// model-specific responses_only handling on the request it
			// actually receives -- same reasoning as the "Proxy-like
			// credentials are excluded" comment above for the direct-send
			// path. Overwriting them here previously sent a
			// Responses-shaped body (input/max_output_tokens, real model
			// name instead of the alias) to /v1/chat/completions on the
			// fallback, which every such peer rejects with "messages is
			// required".
			req.convertedToResponses = true
			req.path = strings.Replace(basePath, "/chat/completions", "/responses", 1)
			p.logger.DebugContext(r.Context(), "Converted Chat Completions request to Responses API format (responses_only)",
				"model", modelID, "streaming", streaming)
			return req, nil
		} else if !cred.IsProxyLike() && strings.Contains(basePath, "/chat/completions") &&
			cred.EffectiveProviderType() != config.ProviderTypeOpenAI &&
			p.modelManager != nil && p.modelManager.IsResponsesOnlyForCredential(modelID, cred.Name) {
			// responses_only is set on this model+credential (static config typo, or a DB
			// model_info.mode:"responses" bound to a non-OpenAI/vLLM credential) but the
			// credential can't take a Responses-shaped request -- see the comment above.
			// Not converting is correct here (better a Chat-shaped 400/incompatible
			// upstream response than a definitely-broken Responses-shaped one), but the
			// misconfiguration would otherwise be invisible until someone notices this
			// model always fails -- surface it once per request so it shows up in logs
			// immediately instead of during an incident.
			p.logger.WarnContext(r.Context(), "responses_only set on a credential that cannot serve the Responses API; ignoring the flag for this request",
				"model", modelID, "credential", cred.Name, "provider", string(cred.Type))
		}
		// Normalize "developer" role here too, not just in the Responses→Chat
		// converter: a client can send an already Chat-Completions-shaped body
		// straight to /v1/chat/completions (or an SDK can emit "developer" for
		// reasoning models), and this path never goes through that converter.
		// Scoped to DeepSeek specifically (by model ID, not credential — the
		// same OpenRouter/Requesty/DeepInfra/etc. credential also serves many
		// other models): that's the only backend this rejection has actually
		// been confirmed on. "developer" exists for OpenAI's own reasoning
		// models in the first place, and reports on whether OpenAI treats a
		// plain "system" as a true equivalent for them are inconsistent, so
		// nothing else is touched until confirmed to need it too.
		// proxyBody must stay in sync with body: TryFallbackProxy forwards
		// proxyBody, not body, to fallback credentials.
		normalizedBody, normalizedProxyBody := body, proxyBody
		if isDeepSeekModel(realModelID) || isDeepSeekModel(modelID) {
			normalizedBody = openai.NormalizeDeveloperRole(body)
			normalizedProxyBody = openai.NormalizeDeveloperRole(proxyBody)
		}
		req.body = normalizedBody
		req.proxyBody = normalizedProxyBody
		return req, nil
	}

	switch p.responsesRoute(modelID, realModelID, cred, body) {
	case responsesPassthrough:
		// body and proxyBody differ, if at all, only in the top-level "model"
		// field set above (a non-AIR credential's own real name for body, or an
		// AIR fallback's alias for proxyBody) -- everything else reaching here,
		// the "input" array included, is copied from the same baseBody /
		// baseProxyBody. PrepareCodexPassthrough is a pure function of its
		// bytes argument, so when the two are still byte-identical (the common
		// case: no per-credential real-model override), running it once and
		// reusing the result is exactly equivalent to running it twice, and
		// skips walking the same input array a second time.
		req.body = responses.PrepareCodexPassthrough(body, prevEntryHandled)
		if bytes.Equal(body, proxyBody) {
			req.proxyBody = req.body
		} else {
			req.proxyBody = responses.PrepareCodexPassthrough(proxyBody, prevEntryHandled)
		}
		req.passthroughResponses = true
		p.logger.DebugContext(r.Context(), "Native Responses API passthrough",
			"model", modelID, "provider", cred.Type, "streaming", streaming)
	case responsesNativeConverter:
		req.nativeResponses = true
		p.logger.DebugContext(r.Context(), "Native Responses converter path",
			"model", modelID, "provider", cred.Type, "streaming", streaming)
	default:
		if !cred.IsProxyLike() && cred.EffectiveProviderType() != config.ProviderTypeOpenAI &&
			p.modelManager != nil && p.modelManager.IsResponsesOnlyForCredential(modelID, cred.Name) {
			// responses_only is set on this model+credential (typically a DB
			// model_info.mode:"responses" entry bound to the wrong credential) but the
			// credential can't take the passthrough branch above -- falling through to
			// RequestToChat here is correct (same as before responses_only existed),
			// but the misconfiguration would otherwise be invisible until someone
			// notices this model always behaves oddly on /v1/responses.
			p.logger.WarnContext(r.Context(), "responses_only set on a credential that cannot serve native Responses API passthrough; converting to Chat Completions instead",
				"model", modelID, "credential", cred.Name, "provider", string(cred.Type))
		}
		// The router-run DeepSeek Search/Fetch tools are taken over BEFORE
		// the conversion: the conversion drops every built-in tool (they
		// have no Chat Completions equivalent), so a web_search the client
		// asked for would be gone by the time the adapter could see it. The
		// adapter's replacement is an ordinary function tool, which the
		// conversion keeps.
		// The router-run Moonshot Search/Search Pro/Fetch tools are taken
		// over BEFORE the conversion too, for the same reason: the
		// conversion drops every built-in tool, so a web_search the client
		// asked for would be gone by the time the adapter could see it.
		if p.moonshotToolsEnabled && moonshotToolsEnabledFor(modelID, cred) {
			rewritten, plan, rewriteErr := moonshottools.RewriteResponsesRequest(body)
			switch {
			case rewriteErr != nil:
				p.logger.WarnContext(r.Context(), "Could not rewrite the built-in search tools for the router-run adapter",
					"model", modelID, "credential", cred.Name, "error", rewriteErr)
			case plan != nil:
				body = rewritten
				p.logger.DebugContext(r.Context(), "Router will run the built-in search/fetch tools itself",
					"model", modelID, "credential", cred.Name, "plan", describeMoonshotToolPlan(plan))
			}
		}
		if p.deepSeekToolsEnabled && deepSeekToolsEnabledFor(modelID, realModelID, cred) && !deepSeekNativeMode(modelID, realModelID, cred, body) {
			rewritten, plan, rewriteErr := deepseektools.RewriteResponsesRequest(body)
			switch {
			case rewriteErr != nil:
				p.logger.WarnContext(r.Context(), "Could not rewrite the built-in search tools for the router-run adapter",
					"model", modelID, "credential", cred.Name, "error", rewriteErr)
			case plan != nil:
				// Only the request body changes: the proxy body is rebuilt from
				// it right below, so assigning it here would be overwritten.
				body = rewritten
				p.logger.DebugContext(r.Context(), "Router will run the built-in search/fetch tools itself",
					"model", modelID, "credential", cred.Name, "plan", describeToolPlan(plan))
			}
		}
		chatBody, err := responses.RequestToChatForModel(body, deepSeekNativeCapableFor(modelID, realModelID, cred))
		if err != nil {
			return req, err
		}
		req.body = chatBody
		// proxyBody must stay in sync with body: TryFallbackProxy forwards
		// proxyBody, not body, to fallback credentials. Left as the original
		// Responses-API-shaped bytes (still keyed on "input", not "messages"),
		// a fallback to any Chat-Completions-only backend would reject the
		// request outright ("specify prompt or messages") instead of the
		// converted body the primary attempt used.
		req.proxyBody = chatBody
		req.convertedResp = true
		if streaming {
			req.rewriteStreamBodies(injectStreamOptions)
		}
		req.path = strings.Replace(basePath, "/responses", "/chat/completions", 1)
		p.logger.DebugContext(r.Context(), "Converted Responses API request to Chat Completions format",
			"model", modelID, "streaming", streaming)
	}

	return req, nil
}

func initializeRetryTrackingContext(r *http.Request) *http.Request {
	ctx := r.Context()
	ctx = SetTried(ctx, make(map[string]bool))
	return r.WithContext(ctx)
}

func markCredentialAsTried(r *http.Request, credentialName string) *http.Request {
	ctx := r.Context()
	triedCreds := GetTried(ctx)
	triedCreds[credentialName] = true
	ctx = SetTried(ctx, triedCreds)
	return r.WithContext(ctx)
}

type clientServiceTiersContextKey struct{}

// withClientServiceTiers carries the client's service tiers, which the ingress
// sanitizer strips from the body, to buildCredentialRequestInner. They are
// checked there against the model the credential serves: before alias
// resolution the client's model name says nothing about it.
func withClientServiceTiers(r *http.Request, tiers []string) *http.Request {
	if len(tiers) == 0 {
		return r
	}
	return r.WithContext(context.WithValue(r.Context(), clientServiceTiersContextKey{}, tiers))
}

func clientServiceTiers(ctx context.Context) []string {
	tiers, _ := ctx.Value(clientServiceTiersContextKey{}).([]string)
	return tiers
}

func (p *Proxy) isLiteLLMHealthy() bool {
	if p.LiteLLMDB == nil || !p.LiteLLMDB.IsEnabled() {
		return false
	}
	if p.healthChecker != nil {
		return p.healthChecker.IsDBHealthy()
	}
	return p.LiteLLMDB.IsHealthy()
}

type clientCredentialState uint8

const (
	clientCredentialMissing clientCredentialState = iota
	clientCredentialMalformed
	clientCredentialPresent
)

// extractClientToken implements the public client-credential transport contract.
// Authorization is authoritative whenever the header is present: a malformed
// Bearer value must never fall through to a valid x-api-key value.
func extractClientToken(r *http.Request) (string, clientCredentialState) {
	if r == nil {
		return "", clientCredentialMissing
	}
	authorizationValues, authorizationPresent := headerValuesFold(r.Header, "Authorization")
	if authorizationPresent {
		if len(authorizationValues) != 1 {
			return "", clientCredentialMalformed
		}
		authHeader := strings.TrimSpace(authorizationValues[0])
		if authHeader == "" {
			return "", clientCredentialMissing
		}
		parts := strings.Fields(authHeader)
		if len(parts) != 2 || !strings.EqualFold(parts[0], "Bearer") || strings.ContainsRune(parts[1], ',') {
			return "", clientCredentialMalformed
		}
		return parts[1], clientCredentialPresent
	}
	xAPIKeyValues, xAPIKeyPresent := headerValuesFold(r.Header, "X-Api-Key")
	if !xAPIKeyPresent {
		return "", clientCredentialMissing
	}
	if len(xAPIKeyValues) != 1 {
		return "", clientCredentialMalformed
	}
	token := strings.TrimSpace(xAPIKeyValues[0])
	if token == "" {
		return "", clientCredentialMissing
	}
	if strings.ContainsAny(token, ", \t\r\n") {
		return "", clientCredentialMalformed
	}
	return token, clientCredentialPresent
}

// headerValuesFold collects all values for a header name without relying on
// canonical map keys. This keeps precedence and duplicate detection intact for
// requests assembled by middleware that wrote directly to http.Header.
func headerValuesFold(header http.Header, name string) ([]string, bool) {
	var values []string
	present := false
	for key, currentValues := range header {
		if !strings.EqualFold(key, name) {
			continue
		}
		present = true
		values = append(values, currentValues...)
	}
	return values, present
}

// AuthenticateClientRequest authenticates a non-inference public endpoint by
// using the exact same master-key/LiteLLM validation path as ProxyRequest.
func (p *Proxy) AuthenticateClientRequest(w http.ResponseWriter, r *http.Request) (*models.TokenInfo, bool) {
	tokenInfo, _, ok := p.AuthenticateClientRequestScoped(w, r)
	return tokenInfo, ok
}

// AuthenticateClientRequestScoped authenticates once and returns the exact
// scope derived from that same credential. This keeps /v1/models visibility
// identical for Authorization and x-api-key transports and avoids a second DB
// validation with a different header parser.
func (p *Proxy) AuthenticateClientRequestScoped(w http.ResponseWriter, r *http.Request) (*models.TokenInfo, scope.Context, bool) {
	if p == nil {
		WriteErrorServiceUnavailable(w, "Service unavailable")
		return nil, scope.PublicContext(), false
	}
	logCtx := &RequestLogContext{Request: r}
	if !p.authenticateRequest(w, r, logCtx, p.isLiteLLMHealthy()) {
		return nil, scope.PublicContext(), false
	}
	return logCtx.TokenInfo, logCtx.Scope, true
}

func (p *Proxy) IsModelAllowedForToken(tokenInfo *models.TokenInfo, model string) bool {
	if tokenInfo == nil || !p.strictAllTeamModelsACL {
		return true
	}
	var matcher models.ModelScopeMatcher
	if p.modelManager != nil {
		matcher = p.modelManager.IsModelIDAllowedByScope
	}
	return tokenInfo.IsModelAllowedByPolicy(model, matcher, models.ModelAccessPolicy{
		StrictAllTeamModelsACL: true,
	})
}

// authenticateRequest validates the caller and, on success, attributes the
// request to its key for per-key metrics (one place for every auth method).
func (p *Proxy) authenticateRequest(
	w http.ResponseWriter,
	r *http.Request,
	logCtx *RequestLogContext,
	isLiteLLMHealthy bool,
) bool {
	if !p.authenticateCaller(w, r, logCtx, isLiteLLMHealthy) {
		return false
	}
	p.noteRequestKey(r.Context(), logCtx.TokenInfo)
	return true
}

func (p *Proxy) authenticateCaller(
	w http.ResponseWriter,
	r *http.Request,
	logCtx *RequestLogContext,
	isLiteLLMHealthy bool,
) bool {
	if trusted, ok := trustedClientAuthFromRequest(r); ok {
		logCtx.Token = trusted.rawToken
		logCtx.TokenInfo = trusted.tokenInfo
		logCtx.Scope = scopeContextFromTokenInfo(trusted.tokenInfo)
		return true
	}

	token, credentialState := extractClientToken(r)
	if credentialState == clientCredentialMissing {
		// Client-side error (bad request from the caller), not a service failure
		p.logger.WarnContext(r.Context(), "Missing Authorization header",
			"error_code", http.StatusUnauthorized, "path", r.URL.Path)
		logCtx.Status = "failure"
		logCtx.HTTPStatus = http.StatusUnauthorized
		logCtx.ErrorMsg = "Missing Authorization header"
		WriteErrorUnauthorized(w, "Missing Authorization header")
		return false
	}
	if credentialState == clientCredentialMalformed {
		p.logger.WarnContext(r.Context(), "Invalid Authorization header format",
			"error_code", http.StatusUnauthorized, "path", r.URL.Path)
		logCtx.Status = "failure"
		logCtx.HTTPStatus = http.StatusUnauthorized
		logCtx.ErrorMsg = "Invalid Authorization header format"
		WriteErrorUnauthorized(w, "Invalid Authorization header format")
		return false
	}
	logCtx.Token = token

	if p.isMasterKey(token) {
		logCtx.TokenInfo = &models.TokenInfo{
			Token:       auth.HashToken(p.masterKey),
			KeyName:     liteLLMMasterKeyIdentity,
			UserID:      liteLLMMasterKeyIdentity,
			IsMasterKey: true,
		}
		logCtx.Scope = scope.AdminContext()
		return true
	}

	if !isLiteLLMHealthy {
		p.logger.WarnContext(r.Context(), "Invalid master key",
			"error_code", http.StatusUnauthorized,
			"provided_key_prefix", security.MaskAPIKey(token))
		logCtx.Status = "failure"
		logCtx.HTTPStatus = http.StatusUnauthorized
		logCtx.ErrorMsg = "Invalid master key"
		WriteErrorUnauthorized(w, "Invalid master key")
		return false
	}

	tokenInfo, err := p.LiteLLMDB.ValidateToken(r.Context(), token)
	logCtx.TokenInfo = tokenInfo
	if err == nil && tokenInfo == nil {
		// A successful validation without identity is never an authenticated
		// result. Fail closed if a manager implementation violates its contract.
		err = litellmdb.ErrTokenNotFound
	}
	if err != nil {
		p.handleLiteLLMAuthError(r.Context(), w, logCtx, err, token)
		return false
	}
	p.logger.DebugContext(r.Context(), "Token validated via LiteLLM DB",
		"user_id", tokenInfo.UserID,
		"team_id", tokenInfo.TeamID,
	)
	logCtx.Scope = scopeContextFromTokenInfo(tokenInfo)
	return true
}

// scanBody returns the top-level layout of a JSON request body, scanning it
// only if the scan this request already holds is of a different slice. nil
// for a body that is not a JSON object.
func (logCtx *RequestLogContext) scanBody(body []byte) *jsonscan.Top {
	if logCtx != nil && logCtx.bodyScan.Describes(body) {
		return logCtx.bodyScan
	}
	top, ok := jsonscan.ScanTop(body)
	if !ok {
		return nil
	}
	if logCtx != nil {
		logCtx.bodyScan = top
	}
	return top
}

// maxPresizedRequestBody caps how much memory readRequestBody reserves on the
// strength of a Content-Length header alone, before any of the body has
// arrived.
const maxPresizedRequestBody = 256 << 10

// readRequestBody reads at most limit bytes of body, like
// io.ReadAll(io.LimitReader(body, limit)), into a buffer sized from the
// declared Content-Length. io.ReadAll starts at 512 bytes and grows by
// reallocating and copying, which for a 1 MB body allocates about 2.4x the
// body. For larger bodies, grow as bytes arrive and stop growing at the
// declared length. Unknown lengths use io.ReadAll.
func readRequestBody(body io.Reader, contentLength, limit int64) ([]byte, error) {
	src := io.LimitReader(body, limit)
	if contentLength <= 0 {
		return io.ReadAll(src)
	}
	size := min(contentLength, limit)
	if size > maxPresizedRequestBody {
		return readLargeRequestBody(src, size)
	}
	// bytes.MinRead of headroom lets ReadFrom see EOF without growing.
	buf := bytes.NewBuffer(make([]byte, 0, size+bytes.MinRead))
	_, err := buf.ReadFrom(src)
	return buf.Bytes(), err
}

func readLargeRequestBody(src io.Reader, sizeHint int64) ([]byte, error) {
	body := make([]byte, 0, maxPresizedRequestBody)
	var extra [1]byte
	for {
		if len(body) == cap(body) {
			// Check for EOF before growing. This also handles a reader whose
			// actual length exceeds the hint.
			n, err := src.Read(extra[:])
			if n == 0 {
				if err != nil {
					return body, requestBodyReadError(err)
				}
				continue
			}
			if int64(len(body)) == sizeHint {
				buf := bytes.NewBuffer(body)
				_ = buf.WriteByte(extra[0])
				if err == nil {
					_, err = buf.ReadFrom(src)
				}
				return buf.Bytes(), requestBodyReadError(err)
			}
			next := make([]byte, len(body)+1, min(int64(cap(body))*2, sizeHint))
			copy(next, body)
			next[len(body)] = extra[0]
			body = next
			if err != nil {
				return body, requestBodyReadError(err)
			}
		}
		n, err := src.Read(body[len(body):cap(body)])
		body = body[:len(body)+n]
		if err != nil {
			return body, requestBodyReadError(err)
		}
	}
}

func requestBodyReadError(err error) error {
	if err == io.EOF {
		return nil
	}
	return err
}

func (p *Proxy) readRequestBodyAndSelectModel(
	w http.ResponseWriter,
	r *http.Request,
	logCtx *RequestLogContext,
) ([]byte, string, string, bool, bool) {
	maxBodyBytes := int64(p.maxBodySizeMB) * 1024 * 1024
	body, err := readRequestBody(r.Body, r.ContentLength, maxBodyBytes+1)
	if err != nil {
		// Client-side transport problem while sending the body
		p.logger.WarnContext(r.Context(), "Failed to read request body",
			"error_code", http.StatusBadRequest, "error", err)
		logCtx.Status = "failure"
		logCtx.HTTPStatus = http.StatusBadRequest
		logCtx.ErrorMsg = "Failed to read request body: " + err.Error()
		WriteErrorBadRequest(w, "Failed to read request body")
		return nil, "", "", false, false
	}
	logCtx.mark(markBodyRead)
	if closeErr := r.Body.Close(); closeErr != nil {
		p.logger.WarnContext(r.Context(), "Failed to close request body", "error", closeErr)
	}
	if int64(len(body)) > maxBodyBytes {
		p.logger.WarnContext(r.Context(), "Request body exceeds max size",
			"error_code", http.StatusRequestEntityTooLarge,
			"max_body_size_mb", p.maxBodySizeMB,
			"actual_size_bytes", len(body),
		)
		logCtx.Status = "failure"
		logCtx.HTTPStatus = http.StatusRequestEntityTooLarge
		logCtx.ErrorMsg = "Request body too large"
		WriteErrorTooLarge(w, "Request Entity Too Large")
		return nil, "", "", false, false
	}

	sanitized, err := sanitizeAndExtractRequestBody(body, r.Header.Get("Content-Type"), r.URL.Path == "/v1/messages")
	if err != nil {
		p.logger.WarnContext(r.Context(), "Failed to sanitize request body",
			"error_code", http.StatusBadRequest, "error", err)
		logCtx.Status = "failure"
		logCtx.HTTPStatus = http.StatusBadRequest
		if errors.Is(err, errInvalidMultipartRequestBody) {
			logCtx.ErrorMsg = "Invalid multipart request body: " + err.Error()
			WriteErrorBadRequest(w, "Invalid multipart request body")
		} else {
			logCtx.ErrorMsg = "Invalid request body: " + err.Error()
			WriteErrorBadRequest(w, "Invalid request body")
		}
		return nil, "", "", false, false
	}
	originalBody := body
	body = sanitized.Body
	logCtx.bodyScan = sanitized.scan
	logCtx.clientServiceTiers = sanitized.ServiceTiers
	if p.rawBodyAllowScopedCapture {
		p.captureScopedBody(logCtx, body)
	}
	if p.rawBodyStoreRawBody {
		// Opt-in only (kafka.raw_bodies.store_raw_body, default false) --
		// this is the client's own request body, e.g. the prompt, a
		// materially bigger privacy commitment than the provider's own
		// error text. Captured once here after ingress sanitization, before
		// per-credential conversion and defaults (including service_tier), for
		// whatever the eventual outcome turns out to be, same pattern as
		// ErrorBodyRaw/ClientResponseBody on the response side.
		if p.rawBodyRedactSensitiveFields {
			// Default path. redactRequestBodyForLogging strips the actual
			// prompt/message content (messages, system, prompt, input,
			// contents, instructions) before this ever reaches logCtx and
			// masks every other client-written string (tool descriptions,
			// user, metadata, ...) -- model, tool names, parameter shape
			// and allowlisted numbers/booleans are kept. Fails
			// closed: if body isn't valid JSON, no redaction can be
			// guaranteed, so nothing is captured at all rather than risk
			// shipping raw content.
			if redacted, ok := redactRequestBodyForLogging(body); ok {
				logCtx.RequestBodyRaw = extractErrorBodyRaw([]byte(redacted))
			}
		} else {
			// Explicit escape hatch (kafka.raw_bodies.redact_sensitive_fields:
			// false): captures the body verbatim, prompt included. Not the
			// default, not recommended -- exists for a short-lived,
			// access-controlled debugging session where the actual prompt
			// is genuinely needed, at the cost of reintroducing exactly the
			// exposure the redaction above exists to avoid.
			logCtx.RequestBodyRaw = extractErrorBodyRaw(body)
		}
	}
	if info := responseCompatRequestFromContext(r.Context()); info != nil {
		info.RequestedModel = sanitized.ModelID
		info.IncludeUsage = strings.Contains(r.URL.Path, "/responses") || clientRequestedStreamUsage(sanitized.scan)
		info.Streaming = sanitized.Streaming
		compatible := applyLiteLLMRequestCompatibility(r.URL.Path, sanitized.scan)
		if compatible != sanitized.scan {
			body = compatible.Bytes()
			logCtx.bodyScan = compatible
			sanitized.Changed = true
		}
	}
	modelID := sanitized.ModelID
	streaming := sanitized.Streaming
	sessionID := sanitized.SessionID
	cacheEligibilitySource := ""
	if sessionID != "" {
		cacheEligibilitySource = "session_body"
	}
	if sessionID == "" {
		sessionID = extractSessionIDFromHeaders(r.Header)
		if sessionID != "" {
			cacheEligibilitySource = "session_header"
		}
	}
	if sessionID == "" {
		sessionID = sanitized.ClientID
		if sessionID != "" {
			// sanitized.ClientIDSource is "safety_identifier" or "user_field"
			// -- kept distinct rather than folded into one generic "client_id"
			// label: safety_identifier is a deliberate client/session marker,
			// while user is routinely just an application-level end-user id
			// with no session intent at all (see clientIDWithSource).
			cacheEligibilitySource = sanitized.ClientIDSource
		}
	}
	if sanitized.Changed {
		r.ContentLength = int64(len(body))
		r.Header.Del("Content-Length")
		dropRepresentationIntegrityHeaders(r.Header)
		r.Header.Del("Content-Encoding")
	}
	logCtx.PublicModelID = modelID
	logCtx.CanonicalModelID = modelID
	logCtx.ModelID = modelID
	logCtx.SessionID = sessionID
	logCtx.CacheEligibilitySource = cacheEligibilitySource
	// Counted once here, on the client's own body, before any per-credential
	// conversion -- independent of which credential (if any Anthropic-wire
	// one at all) ends up serving the request. See CacheMarkersIn's doc
	// comment on RequestLogContext for why this exists alongside
	// CacheControlOutcome.
	logCtx.CacheMarkersIn = anthropicconv.CountCacheMarkersScanned(body, func() *jsonscan.Top { return logCtx.scanBody(body) })

	if modelID == "" {
		p.logger.WarnContext(r.Context(), "Model not specified in request body",
			"error_code", http.StatusBadRequest, "path", r.URL.Path)
		logCtx.Status = "failure"
		logCtx.HTTPStatus = http.StatusBadRequest
		logCtx.ErrorMsg = "Model not specified in request body"
		WriteErrorBadRequest(w, "model field is required")
		return nil, "", "", false, false
	}
	if p.modelManager != nil {
		policyBody, policyModelID, policyRealModelID, ok := p.admitOrganizationModel(w, r, body, modelID, logCtx)
		if !ok {
			return nil, "", "", false, false
		}
		if logCtx.OrganizationPolicy.HasCustomPricing() {
			p.captureImagePolicyCacheKey(r, logCtx, policyModelID, originalBody, sanitized)
			return policyBody, policyModelID, policyRealModelID, streaming, true
		}
	}
	// An unrestricted virtual key must still stay inside the configured product
	// model surface. Provider backend IDs remain available to the trusted
	// LiteLLM -> AIR hop authenticated with AIR's master key, but ordinary keys
	// cannot discover or invoke them even when their DB model ACL is empty.
	trustedInternalModelID := p.isMasterKey(logCtx.Token)
	modelAllowed := p.IsModelAllowedForToken(logCtx.TokenInfo, modelID)
	if !modelAllowed {
		p.logger.WarnContext(r.Context(), "Model is not allowed for token",
			"error_code", http.StatusForbidden,
			"model", modelID,
		)
		logCtx.Status = "failure"
		logCtx.HTTPStatus = http.StatusForbidden
		logCtx.ErrorMsg = "Model not allowed"
		WriteErrorForbidden(w, "Model not allowed")
		return nil, "", "", false, false
	}
	if p.modelManager != nil && !trustedInternalModelID && !p.modelManager.IsClientModelIDRoutable(modelID) {
		p.logger.WarnContext(r.Context(), "Client model identifier is not exposed",
			"error_code", http.StatusNotFound,
			"model", modelID,
		)
		logCtx.Status = "failure"
		logCtx.HTTPStatus = http.StatusNotFound
		logCtx.ErrorMsg = fmt.Sprintf("Model %s not found", modelID)
		// Product-surface rejections happen before a provider attempt. Suppress
		// the deferred zero-spend failure row just like an unknown model.
		logCtx.Logged = true
		WriteErrorNotFound(w, logCtx.ErrorMsg)
		return nil, "", "", false, false
	}

	// Resolve additional client-visible names to one exact LiteLLM deployment
	// identity first. The requested name remains in PublicModelID while routing
	// continues through the canonical public model and provider-backend alias.
	// A trusted LiteLLM hop may submit an exact configured backend whose string
	// also exists in the client accepted-alias map. Preserve that exact internal
	// route; non-master callers and non-routable aliases still use the fail-closed
	// public resolver.
	trustedExactModelID := trustedInternalModelID && len(p.modelManager.GetCredentialsForModel(modelID)) > 0
	if trustedExactModelID {
		p.logger.DebugContext(r.Context(), "Preserved trusted internal model identifier", "model", modelID)
	} else if canonical, isPublicAlias, aliasErr := p.modelManager.ResolvePublicModelAlias(modelID); aliasErr != nil {
		p.logger.WarnContext(r.Context(), "Public model alias is not uniquely routable",
			"error_code", http.StatusNotFound,
			"model", modelID,
			"error", aliasErr,
		)
		logCtx.Status = "failure"
		logCtx.HTTPStatus = http.StatusNotFound
		logCtx.ErrorMsg = fmt.Sprintf("Model %s not found", modelID)
		logCtx.Logged = true
		WriteErrorNotFound(w, logCtx.ErrorMsg)
		return nil, "", "", false, false
	} else if isPublicAlias {
		p.logger.DebugContext(r.Context(), "Resolved public model alias", "alias", modelID, "canonical", canonical)
		body = openai.ReplaceModelInBody(body, modelID, canonical)
		logCtx.PublicAliasID = modelID
		logCtx.publicAliasTarget = canonical
		modelID = canonical
		logCtx.ModelID = modelID
	}

	// Resolve model_alias entries (changes modelID to real name; credential lookup uses real name)
	if resolved, isAlias := p.modelManager.ResolveAlias(modelID); isAlias {
		p.logger.DebugContext(r.Context(), "Resolved model alias", "alias", modelID, "resolved", resolved)
		body = openai.ReplaceModelInBody(body, modelID, resolved)
		modelID = resolved
		logCtx.ModelID = modelID
	}

	// Resolve models[].model field: replace model in body for provider but keep alias as modelID
	// for rate limiting and credential lookup.
	realModelID := modelID
	if realName, hasReal := p.modelManager.GetRealModelName(modelID); hasReal {
		p.logger.DebugContext(r.Context(), "Resolved model real name", "alias", modelID, "real", realName)
		body = openai.ReplaceModelInBody(body, modelID, realName)
		realModelID = realName
	}
	p.captureImagePolicyCacheKey(r, logCtx, modelID, originalBody, sanitized)
	// A realtime model has no request/response shape: it is served over a
	// WebSocket session on /v1/realtime, and the HTTP endpoints refuse it
	// instead of sending a request the provider cannot answer.
	if p.modelManager != nil && p.modelManager.IsRealtime(modelID) {
		p.logger.WarnContext(r.Context(), "Realtime model requested on an HTTP endpoint",
			"error_code", http.StatusBadRequest,
			"model", modelID,
			"path", r.URL.Path,
		)
		logCtx.Status = "failure"
		logCtx.HTTPStatus = http.StatusBadRequest
		logCtx.ErrorMsg = "Model " + modelID + " is only available on /v1/realtime"
		logCtx.Logged = true
		WriteErrorBadRequest(w, logCtx.ErrorMsg)
		return nil, "", "", false, false
	}
	return body, modelID, realModelID, streaming, true
}

func (p *Proxy) isConfiguredModel(modelID string) bool {
	return p.modelManager == nil || !p.modelManager.IsEnabled() || len(p.modelManager.GetCredentialsForModel(modelID)) != 0
}

func (p *Proxy) selectCredentialForModel(
	w http.ResponseWriter,
	modelID string,
	sessionID string,
	preferredCredentialName string,
	exclude map[string]bool,
	logCtx *RequestLogContext,
) (*config.CredentialConfig, bool) {
	if !p.isConfiguredModel(modelID) {
		errorMsg := fmt.Sprintf("Model %s not found", modelID)
		p.logger.WarnContext(logCtx.Context(), "Model is not configured",
			"error_code", http.StatusNotFound,
			"model", modelID,
			"request_id", logCtx.RequestID,
		)

		logCtx.Status = "failure"
		logCtx.HTTPStatus = http.StatusNotFound
		logCtx.ErrorMsg = errorMsg
		// Unknown models are rejected before a credential exists. Mark the
		// request handled so the deferred logger cannot emit a zero-spend row.
		logCtx.Logged = true

		WriteErrorNotFound(w, errorMsg)
		return nil, false
	}

	if routing := nativeWSRoutingFromContext(logCtx.Context()); routing != nil && routing.credential != "" {
		if !exclude[routing.credential] {
			if cred, err := p.balancer.NextSpecificScoped(routing.credential, modelID, logCtx.Scope); err == nil {
				return cred, true
			}
		}
		logCtx.Status = "failure"
		logCtx.HTTPStatus = http.StatusTooManyRequests
		logCtx.ErrorMsg = "WebSocket credential unavailable; reconnect to select another credential"
		WriteErrorRateLimit(w, logCtx.ErrorMsg)
		return nil, false
	}

	if preferredCredentialName != "" && !exclude[preferredCredentialName] {
		cred, err := p.balancer.NextSpecificScoped(preferredCredentialName, modelID, logCtx.Scope)
		if err == nil {
			p.logger.DebugContext(logCtx.Context(), "Responses API sticky routing: using credential from previous_response_id",
				"credential", cred.Name,
				"model", modelID,
			)
			return cred, true
		}

		p.logger.DebugContext(logCtx.Context(), "Responses API sticky routing: previous_response credential unavailable, falling back to standard selection",
			"credential", preferredCredentialName,
			"model", modelID,
			"error", err,
		)
	}

	if sessionID != "" && p.sessionStore != nil {
		if credName, ok := p.sessionStore.Get(sessionID, modelID); ok {
			logCtx.stickyBoundCredential = credName
			if exclude[credName] {
				if logCtx.stickyRequestExcluded[credName] {
					// Excluded for this request only (e.g. reasoning-only credential on a
					// non-reasoning turn): serve elsewhere, keep the session.
					logCtx.StickyHeldCredential = credName
				}
			} else {
				cred, err := p.balancer.NextSpecificScoped(credName, modelID, logCtx.Scope)
				if err == nil {
					p.logger.DebugContext(logCtx.Context(), "Session-sticky routing: using cached credential",
						"session_id", logCtx.SessionID,
						"credential", cred.Name,
						"model", modelID,
					)
					return cred, true
				}
				// Busy (its own RPM/TPM limit) is temporary: keep the binding. Banned,
				// removed or not visible: let the cascade pick and the binding follow.
				if errors.Is(err, balancer.ErrRateLimitExceeded) {
					logCtx.StickyHeldCredential = credName
				}
				p.logger.DebugContext(logCtx.Context(), "Session-sticky routing: cached credential unavailable, falling back to standard selection",
					"session_id", logCtx.SessionID,
					"binding_kept", logCtx.StickyHeldCredential != "",
					"credential", credName,
					"model", modelID,
					"error", err,
				)
			}
		}
	}

	cred, err := p.balancer.NextForModelExcludingScoped(modelID, exclude, logCtx.Scope)
	if err == nil {
		return cred, true
	}

	fallbackErr := error(nil)
	cred, fallbackErr = p.balancer.NextFallbackForModelExcludingScoped(modelID, exclude, logCtx.Scope)
	if fallbackErr == nil {
		return cred, true
	}

	errCode := http.StatusTooManyRequests
	var errorMsg string
	var errorOrigin ErrorOrigin
	// Precedence: a rate-limited pool wins over the scope wording. Both
	// branches mean "no candidate", but a caller whose permitted credentials
	// are momentarily over their RPM/TPM must be told to come back later
	// (429, all_credentials_rate_limited), not that its route does not exist
	// (503). The check order encodes that; a scope restriction is only
	// reported when the pool is empty for a reason other than capacity.
	if errors.Is(err, balancer.ErrRateLimitExceeded) || errors.Is(fallbackErr, balancer.ErrRateLimitExceeded) {
		errorMsg = "Rate limit exceeded"
		errorOrigin = ErrorOriginAllCredentialsRateLimited
	} else if logCtx.Scope.HasCredentialRestriction() {
		errCode = http.StatusServiceUnavailable
		errorMsg = errNoPermittedCredential.Error()
		errorOrigin = ErrorOriginNoCredentialsForModel
	} else {
		errorMsg = fmt.Sprintf("No credentials available for model %s", modelID)
		errorOrigin = ErrorOriginNoCredentialsForModel
	}

	p.logger.ErrorContext(logCtx.Context(), "No credentials available (regular and fallback)",
		"error_code", errCode,
		"error_origin", string(errorOrigin),
		"model", modelID,
		"primary_error", err,
		"fallback_error", fallbackErr,
		"request_id", logCtx.RequestID,
	)

	logCtx.Status = "failure"
	logCtx.HTTPStatus = errCode
	logCtx.ErrorMsg = errorMsg
	// Set before logSpendToLiteLLMDB below: the outcome event is built from
	// logCtx, so a later assignment would never reach ClickHouse. The two
	// origins are what lets a dashboard tell a pool/configuration problem
	// ("no candidate at all") from momentary capacity ("every candidate is
	// over its RPM/TPM") -- both used to arrive as a bare 429 with an empty
	// error_origin.
	logCtx.ErrorOrigin = errorOrigin
	logCtx.Credential = &config.CredentialConfig{
		Name: "system",
		Type: config.ProviderTypeProxy,
	}

	if err := p.logSpendToLiteLLMDB(logCtx); err != nil {
		p.logger.WarnContext(logCtx.Context(), "Failed to queue error log for no credentials",
			"error", err,
			"request_id", logCtx.RequestID,
		)
	}
	logCtx.Logged = true
	if errCode == http.StatusServiceUnavailable {
		WriteErrorServiceUnavailable(w, errorMsg)
		return nil, false
	}
	p.setRetryAfterFromBan(w, modelID, exclude, logCtx.Scope)
	WriteErrorRateLimit(w, errorMsg)
	return nil, false
}

// newImageFetchBudget returns the image budget for one request, under the
// limits of the router's image_download section.
//
// The budget is per request, not per credential: a request that retries on
// another credential must not get a fresh allowance of image downloads.
func (p *Proxy) newImageFetchBudget() *converterutil.ImageFetchBudget {
	limits := p.imageDownload
	return converterutil.NewImageFetchBudget(converterutil.ImageFetchLimits{
		MaxImages:     limits.MaxCount,
		MaxImageBytes: limits.MaxBytes,
		MaxTotalBytes: limits.MaxTotalBytes,
		Timeout:       limits.Timeout,
	})
}
