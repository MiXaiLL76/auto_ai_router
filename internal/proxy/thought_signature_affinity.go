package proxy

import (
	"errors"
	"fmt"
	"maps"
	"net/http"
	"strings"

	"github.com/mixaill76/auto_ai_router/internal/balancer"
	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/scope"
	"github.com/mixaill76/auto_ai_router/internal/thoughtsig"
)

// Gemini thought-signature affinity.
//
// Gemini 3 and 4 sign a function call (and, on prefix-bound models, answer
// text) with a thought signature that only the platform that minted it
// verifies: the Gemini API refuses a signature issued by Vertex AI and the
// other way round ("Invalid thought signature" / "Corrupted thought
// signature", HTTP 400). A turn that replays a signature is therefore routed
// back to the credential that issued it, regardless of the client's session_id
// and of credential priority.
//
// The fallback order for such a turn stays inside the issuing platform:
//  1. the credential that issued the signature;
//  2. another credential of the same Google project (the backup credentials of
//     a project share a platform and a project: Vertex by project_id, Gemini
//     API by API key);
//  3. another project of the same platform.
//
// A credential of the other platform never takes the turn: the signature would
// be refused there with the same 400 the affinity exists to avoid.

// geminiThoughtSignaturePlatform reports whether a credential speaks a Gemini
// thought-signature platform (Vertex AI or the Gemini API), and which platform
// it is. Other provider types never carry or verify a Gemini signature.
func geminiThoughtSignaturePlatform(cred *config.CredentialConfig) config.ProviderType {
	if cred == nil {
		return ""
	}
	// cred.Type, not EffectiveProviderType: a cometapi credential with
	// google_proto speaks the Gemini wire format but authenticates to
	// CometAPI, so its signatures are not Google's to verify.
	switch cred.Type {
	case config.ProviderTypeVertexAI, config.ProviderTypeGemini:
		return cred.Type
	default:
		return ""
	}
}

// geminiThoughtSignatureProject is the project a credential belongs to on its
// Gemini platform: the Google Cloud project_id for Vertex AI, the API key for
// the Gemini API (an AI Studio key is bound to one project and is the only
// identifier the router has for it).
func geminiThoughtSignatureProject(cred *config.CredentialConfig) string {
	if cred == nil {
		return ""
	}
	switch geminiThoughtSignaturePlatform(cred) {
	case config.ProviderTypeVertexAI:
		return strings.TrimSpace(cred.ProjectID)
	case config.ProviderTypeGemini:
		return strings.TrimSpace(cred.APIKey)
	default:
		return ""
	}
}

// geminiSignatureRoute describes how a turn carrying a known Gemini thought
// signature must be routed (see geminiThoughtSignaturePlatform).
type geminiSignatureRoute struct {
	// owner is the credential that issued the signature, when known.
	owner string
	// platform is the issuing platform (Vertex AI or Gemini API).
	platform config.ProviderType
	// project is the issuing credential's project ("" when unknown).
	project string
}

// acceptProject narrows the route to the issuing project's credentials: the
// second step of the affinity cascade. With no project known it degrades to
// the whole platform.
func (r geminiSignatureRoute) acceptProject() func(*config.CredentialConfig) bool {
	platform := r.platform
	project := r.project
	return func(cred *config.CredentialConfig) bool {
		if geminiThoughtSignaturePlatform(cred) != platform {
			return false
		}
		if project != "" && geminiThoughtSignatureProject(cred) != project {
			return false
		}
		return true
	}
}

// acceptPlatform widens the route to every credential of the issuing platform:
// the third step.
func (r geminiSignatureRoute) acceptPlatform() func(*config.CredentialConfig) bool {
	platform := r.platform
	return func(cred *config.CredentialConfig) bool {
		return geminiThoughtSignaturePlatform(cred) == platform
	}
}

// isGeminiSignatureCredential reports whether cred can issue a Gemini thought
// signature at all (a Vertex AI or Gemini API credential).
func isGeminiSignatureCredential(cred *config.CredentialConfig) bool {
	return geminiThoughtSignaturePlatform(cred) != ""
}

// routePlatformLabel names a Gemini platform for logs.
func routePlatformLabel(platform config.ProviderType) string {
	switch platform {
	case config.ProviderTypeVertexAI:
		return "vertex"
	case config.ProviderTypeGemini:
		return "gemini"
	default:
		return string(platform)
	}
}

// geminiThoughtSignatureRoute reads the latest Gemini thought signature from
// the request body and maps it to the credential that issued it. nil when the
// body carries no signature, or when the signature's issuer is unknown (an old
// conversation, an expired record): such a turn is routed as before. A
// signature issued by a non-Gemini credential (a peer router, a proxy) is
// likewise unknown here.
//
// It is also nil when the issuing platform does not serve the requested model
// at all: a client that carries Gemini history into a conversation with
// another model (Claude, GPT, a model only a proxy serves) must keep the
// ordinary selection instead of being pinned to a platform that has no
// credential for it.
func (p *Proxy) geminiThoughtSignatureRoute(r *http.Request, logCtx *RequestLogContext, body []byte) *geminiSignatureRoute {
	if p.thoughtSignatureStore == nil {
		return nil
	}
	signature := thoughtsig.Latest(body)
	if signature == nil {
		return nil
	}
	ownerName, known := p.thoughtSignatureStore.Get(thoughtsig.Key(signature.Value))
	if !known || ownerName == "" {
		return nil
	}
	owner := p.balancer.CredentialByName(ownerName)
	if !isGeminiSignatureCredential(owner) {
		return nil
	}
	platform := geminiThoughtSignaturePlatform(owner)
	if !p.platformServesModel(modelIDForThoughtSignature(logCtx), platform, logCtx) {
		if logCtx != nil {
			p.logger.DebugContext(r.Context(), "Gemini thought signature ignored: the issuing platform does not serve the model",
				"credential", owner.Name,
				"platform", routePlatformLabel(platform),
				"model", logCtx.ModelID,
				"request_id", logCtx.RequestID,
			)
		}
		return nil
	}
	route := &geminiSignatureRoute{
		owner:    owner.Name,
		platform: platform,
		project:  geminiThoughtSignatureProject(owner),
	}
	if logCtx != nil {
		p.logger.DebugContext(r.Context(), "Gemini thought signature affinity",
			"credential", owner.Name,
			"platform", routePlatformLabel(route.platform),
			"model", logCtx.ModelID,
			"request_id", logCtx.RequestID,
		)
	}
	return route
}

// modelIDForThoughtSignature returns the model the request is routed for: the
// resolved alias when the log context has one, else the request's own model.
func modelIDForThoughtSignature(logCtx *RequestLogContext) string {
	if logCtx == nil {
		return ""
	}
	if logCtx.ModelID != "" {
		return logCtx.ModelID
	}
	return logCtx.PublicModelID
}

// platformServesModel reports whether the platform has at least one credential
// configured and visible for modelID. Without one, a signature on that
// platform cannot be honoured: the turn is routed by the ordinary selection.
func (p *Proxy) platformServesModel(modelID string, platform config.ProviderType, logCtx *RequestLogContext) bool {
	if modelID == "" || p.balancer == nil {
		return true
	}
	visibility := scope.AdminContext()
	if logCtx != nil {
		visibility = logCtx.Scope
	}
	checkModels := p.modelManager != nil && p.modelManager.IsEnabled()
	for _, cred := range p.balancer.GetCredentialsSnapshot() {
		if geminiThoughtSignaturePlatform(&cred) != platform {
			continue
		}
		if !cred.VisibleTo(visibility) {
			continue
		}
		if checkModels && !p.modelManager.HasModelScoped(cred.Name, modelID, visibility) {
			continue
		}
		return true
	}
	return false
}

// pickMatching chooses the next credential within accept, primary pool first
// and fallback credentials of the same platform after it (an operator may
// configure a platform's reserve only as is_fallback).
func (p *Proxy) pickMatching(modelID string, exclude map[string]bool, logCtx *RequestLogContext, accept func(*config.CredentialConfig) bool) (*config.CredentialConfig, error) {
	cred, err := p.balancer.NextForModelMatchingScoped(modelID, exclude, logCtx.Scope, accept)
	if err == nil {
		return cred, nil
	}
	fallbackCred, fallbackErr := p.balancer.NextFallbackForModelMatchingScoped(modelID, exclude, logCtx.Scope, accept)
	if fallbackErr == nil {
		return fallbackCred, nil
	}
	// A rate-limited pool (momentary capacity) is reported ahead of "nothing
	// available", exactly as selectCredentialForModel does.
	if errors.Is(err, balancer.ErrRateLimitExceeded) || errors.Is(fallbackErr, balancer.ErrRateLimitExceeded) {
		return nil, balancer.ErrRateLimitExceeded
	}
	return nil, err
}

// pickThoughtSignatureCredential selects the credential for a turn carrying a
// known Gemini thought signature, in the order the signature requires:
//  1. the issuing credential;
//  2. another credential of the same project;
//  3. another project of the same platform.
//
// A credential of the other platform is never a candidate: it would refuse the
// signature with a 400. Returns the error of the last step (ErrNoCredentials
// or ErrRateLimitExceeded) when the platform has nothing available.
func (p *Proxy) pickThoughtSignatureCredential(modelID string, exclude map[string]bool, logCtx *RequestLogContext, route *geminiSignatureRoute) (*config.CredentialConfig, error) {
	// 1. The issuing credential itself.
	if route.owner != "" && !exclude[route.owner] {
		cred, err := p.balancer.NextSpecificScoped(route.owner, modelID, logCtx.Scope)
		if err == nil {
			logCtx.CredentialRoutingReason = CredentialRoutingThoughtSignatureOwner
			p.logger.InfoContext(logCtx.Context(), "Thought-signature routing: using the credential that issued the signature",
				"credential", cred.Name,
				"platform", routePlatformLabel(route.platform),
				"model", modelID,
				"request_id", logCtx.RequestID,
			)
			return cred, nil
		}
		p.logger.DebugContext(logCtx.Context(), "Thought-signature routing: issuing credential unavailable, trying its project",
			"credential", route.owner,
			"platform", routePlatformLabel(route.platform),
			"model", modelID,
			"error", err,
			"request_id", logCtx.RequestID,
		)
	}
	if route.project != "" {
		// 2. Another credential of the issuing project.
		if cred, err := p.pickMatching(modelID, exclude, logCtx, route.acceptProject()); err == nil {
			logCtx.CredentialRoutingReason = CredentialRoutingThoughtSignatureProject
			p.logger.InfoContext(logCtx.Context(), "Thought-signature routing: using another credential of the issuing project",
				"credential", cred.Name,
				"owner", route.owner,
				"platform", routePlatformLabel(route.platform),
				"model", modelID,
				"request_id", logCtx.RequestID,
			)
			return cred, nil
		}
	}
	// 3. Another project of the issuing platform.
	cred, err := p.pickMatching(modelID, exclude, logCtx, route.acceptPlatform())
	if err == nil {
		logCtx.CredentialRoutingReason = CredentialRoutingThoughtSignaturePlatform
		p.logger.InfoContext(logCtx.Context(), "Thought-signature routing: using another project of the issuing platform",
			"credential", cred.Name,
			"owner", route.owner,
			"platform", routePlatformLabel(route.platform),
			"model", modelID,
			"request_id", logCtx.RequestID,
		)
		return cred, nil
	}
	// Nothing on the issuing platform: the turn cannot go to the other
	// platform (it would refuse the signature), so report the platform as
	// unavailable exactly like an exhausted pool.
	p.logger.WarnContext(logCtx.Context(), "Thought-signature routing: no credential of the issuing platform available",
		"owner", route.owner,
		"platform", routePlatformLabel(route.platform),
		"model", modelID,
		"error", err,
		"request_id", logCtx.RequestID,
	)
	return nil, err
}

// reasonFor returns the credential_routing_reason for cred on this route:
// owner, project or platform.
func (r geminiSignatureRoute) reasonFor(cred *config.CredentialConfig) string {
	if cred == nil {
		return ""
	}
	if r.owner != "" && cred.Name == r.owner {
		return CredentialRoutingThoughtSignatureOwner
	}
	if r.project != "" && geminiThoughtSignaturePlatform(cred) == r.platform &&
		geminiThoughtSignatureProject(cred) == r.project {
		return CredentialRoutingThoughtSignatureProject
	}
	return CredentialRoutingThoughtSignaturePlatform
}

// nextRetry picks the next retry credential for a turn bound by a Gemini
// thought signature: another credential of the issuing project first, then any
// credential of the issuing platform. The other platform is never returned
// (it would refuse the signature with a 400). With no route set it is the
// ordinary retry selection.
func (r geminiSignatureRoute) nextRetry(p *Proxy, modelID string, current *config.CredentialConfig, exclude map[string]bool, logCtx *RequestLogContext) (*config.CredentialConfig, error) {
	// The credential that just failed is excluded for this retry selection:
	// it may not be in exclude yet (the first attempt is marked tried only
	// after preparation), and retrying it would burn an attempt while a
	// same-project or same-platform credential is still available.
	retryExclude := exclude
	if current != nil && !exclude[current.Name] {
		retryExclude = maps.Clone(exclude)
		if retryExclude == nil {
			retryExclude = make(map[string]bool, 1)
		}
		retryExclude[current.Name] = true
	}
	if current != nil && r.project != "" &&
		geminiThoughtSignaturePlatform(current) == r.platform &&
		geminiThoughtSignatureProject(current) == r.project {
		if cred, err := p.pickMatching(modelID, retryExclude, logCtx, r.acceptProject()); err == nil {
			return cred, nil
		}
	}
	return p.pickMatching(modelID, retryExclude, logCtx, r.acceptPlatform())
}

// selectCredentialByThoughtSignature picks the credential for a turn that
// replays a known Gemini thought signature (see pickThoughtSignatureCredential)
// and answers the client itself when the issuing platform has nothing
// available. Mirrors selectCredentialForModel's no-credential outcome, except
// that the other platform is never tried.
func (p *Proxy) selectCredentialByThoughtSignature(
	w http.ResponseWriter,
	modelID string,
	exclude map[string]bool,
	logCtx *RequestLogContext,
) (*config.CredentialConfig, bool) {
	route := logCtx.thoughtSignatureRoute
	cred, err := p.pickThoughtSignatureCredential(modelID, exclude, logCtx, route)
	if err == nil {
		return cred, true
	}

	// Same outcome as selectCredentialForModel's exhausted pool: 429 by
	// default (the client may retry later), 503 only when the caller's scope
	// restricts the credentials it may use. The only difference is that the
	// candidates here are the issuing platform's credentials alone.
	errCode := http.StatusTooManyRequests
	var errorMsg string
	var errorOrigin ErrorOrigin
	if errors.Is(err, balancer.ErrRateLimitExceeded) {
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
	p.logger.ErrorContext(logCtx.Context(), "No credentials of the thought signature's platform available",
		"error_code", errCode,
		"error_origin", string(errorOrigin),
		"platform", routePlatformLabel(route.platform),
		"owner", route.owner,
		"model", modelID,
		"error", err,
		"request_id", logCtx.RequestID,
	)
	logCtx.Status = "failure"
	logCtx.HTTPStatus = errCode
	logCtx.ErrorMsg = errorMsg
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
