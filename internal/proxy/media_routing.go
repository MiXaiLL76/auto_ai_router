package proxy

// Routing by media capabilities of the (model, credential) pair.
//
// The catalog declares per credential of a model whether it accepts audio input
// (supports_audio_input) and client/server-mode video (supports_video_client /
// supports_video_server). A request that carries such media must only reach a
// credential that accepts it: the flag is a statement of fact about the
// upstream, not a preference, so a credential declaring false is excluded before
// selection (and stays excluded on retries, like reasoning_only), and when no
// permitted credential of the model accepts the media the request is refused
// with 400 before any provider is called.
//
// The detection runs on the base body after PrependHistoryToInput, so audio and
// video replayed from previous_response_id history count as much as the current
// turn's. Like the vision analysis next to it, the walk uses jsonscan: the
// conversation is not decoded, only the type (and execution) of each content
// part / tool / history item is read.
//
// Server-mode video (video_read / input_video_reference with execution: server,
// file_id from the Files API) cannot be served by this router at all: it has no
// /v1/files endpoint, so such requests are always refused with a clear 400. The
// supports_video_server flag is still read and used to pick the wording: when
// every credential of the model says false the refusal says so, otherwise it
// explains that the router does not provide the Files API.

import (
	"bytes"
	"net/http"
	"strings"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter"
	"github.com/mixaill76/auto_ai_router/internal/jsonscan"
	"github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/monitoring"
)

// mediaNeeds is what a request requires of the credential that serves it.
type mediaNeeds struct {
	instructionsMedia bool // only the Chat converter expands structured instructions
	toolOutputAudio   bool // audio in function_call_output requires passthrough
	audio             bool // an input_audio content part (Chat or Responses shape)
	videoReadClient   bool // video_read tool / input_video_reference / video_* call items with execution client (or absent)
	videoInputClient  bool // video_url / input_video content part (client-side video input)
	videoServer       bool // video_read / input_video_reference / video_* call items with execution server
}

func (n mediaNeeds) any() bool {
	return n.audio || n.videoReadClient || n.videoInputClient || n.videoServer
}

func (n mediaNeeds) needsVideoClient() bool {
	return n.videoReadClient || n.videoInputClient
}

// mediaDetectionTokens is the substring prefilter in front of the scan: every
// key/type the detector reacts to contains one of them. An escaped-ASCII body
// skips the prefilter (jsonscan.HasEscapedASCII), because \u escapes hide the
// spelling.
var mediaDetectionTokens = [][]byte{
	[]byte("input_audio"),
	[]byte("video_read"),
	[]byte("video_metadata_call"),
	[]byte("input_video"),
	[]byte("video_url"),
	[]byte(`"video"`),
}

// detectMediaNeeds reads the media a request requires from the body, after
// PrependHistoryToInput has folded the stored conversation into it. It
// understands both wire shapes the router accepts:
//
//   - Chat Completions / Messages: messages[].content[] parts (and nested
//     tool_result content);
//   - Responses: input[] items with content[] parts, plus the video history
//     items video_metadata_call(_output) and video_read_call(_output);
//   - both: the tools[] array (a video_read tool with execution).
//
// A missing execution field means client, the default mode of the tool.
func detectMediaNeeds(body []byte) mediaNeeds {
	var needs mediaNeeds
	if len(body) == 0 {
		return needs
	}
	if !mediaBodyMentions(body) {
		return needs
	}
	top, ok := jsonscan.ScanTop(body)
	if !ok {
		return needs
	}
	// RequestToChat also accepts structured instructions as input items.
	if raw, ok := top.Raw("instructions"); ok {
		scanMediaInput(raw, &needs)
		needs.instructionsMedia = needs.any()
	}
	if raw, ok := top.Raw("messages"); ok {
		scanMediaMessages(raw, &needs)
	}
	if raw, ok := top.Raw("input"); ok {
		scanMediaInput(raw, &needs)
	}
	if raw, ok := top.Raw("tools"); ok {
		scanMediaTools(raw, &needs)
	}
	return needs
}

// mediaBodyMentions is the cheap prefilter: without any of the tokens (and
// without escaped ASCII, which can spell any of them) the body cannot carry a
// media part the detector knows.
func mediaBodyMentions(body []byte) bool {
	if jsonscan.HasEscapedASCII(body) {
		return true
	}
	for _, token := range mediaDetectionTokens {
		if bytes.Contains(body, token) {
			return true
		}
	}
	return false
}

// scanMediaMessages walks Chat/Messages messages[].content[] parts.
func scanMediaMessages(raw []byte, needs *mediaNeeds) {
	messages, ok := jsonscan.ScanArray(raw)
	if !ok {
		return
	}
	for _, messageRaw := range messages {
		message, ok := jsonscan.ScanTop(messageRaw)
		if !ok {
			continue
		}
		if content, ok := message.Raw("content"); ok {
			scanMediaParts(content, needs, 0)
		}
	}
}

// scanMediaInput walks Responses input (array or single item object): each
// item's content[] parts and the video history item types.
func scanMediaInput(raw []byte, needs *mediaNeeds) {
	if items, ok := jsonscan.ScanArray(raw); ok {
		for _, itemRaw := range items {
			scanMediaInputItem(itemRaw, needs)
		}
		return
	}
	scanMediaInputItem(raw, needs)
}

func scanMediaInputItem(raw []byte, needs *mediaNeeds) {
	item, ok := jsonscan.ScanTop(raw)
	if !ok {
		return
	}
	itemType := rawTopString(item, "type")
	switch itemType {
	case "input_audio":
		needs.audio = true
	case "input_video_reference":
		markVideoExecution(rawTopString(item, "execution"), needs)
	case "video_url", "input_video":
		needs.videoInputClient = true
	case "video_metadata_call", "video_metadata_call_output", "video_read_call", "video_read_call_output":
		markVideoExecution(rawTopString(item, "execution"), needs)
	}
	// A message item's content[] parts; also catches an item that is itself a
	// content part ({"type":"input_audio",...}) and a content array nested in
	// output[] (tool results).
	if content, ok := item.Raw("content"); ok {
		scanMediaParts(content, needs, 0)
	}
	// A function_call_output item may carry an array of content parts in
	// "output" (Responses); a string output is rejected by ScanArray.
	if output, ok := item.Raw("output"); ok {
		var parts mediaNeeds
		scanMediaParts(output, &parts, 0)
		needs.audio = needs.audio || parts.audio
		needs.toolOutputAudio = needs.toolOutputAudio || (itemType == "function_call_output" && parts.audio)
		needs.videoReadClient = needs.videoReadClient || parts.videoReadClient
		needs.videoInputClient = needs.videoInputClient || parts.videoInputClient
		needs.videoServer = needs.videoServer || parts.videoServer
	}
}

// scanMediaParts reads one content array (and nested content arrays, e.g. an
// Anthropic tool_result's content).
func scanMediaParts(raw []byte, needs *mediaNeeds, depth int) {
	if depth > 4 {
		return
	}
	parts, ok := jsonscan.ScanArray(raw)
	if !ok {
		return
	}
	for _, partRaw := range parts {
		part, ok := jsonscan.ScanTop(partRaw)
		if !ok {
			continue
		}
		switch rawTopString(part, "type") {
		case "input_audio":
			needs.audio = true
		case "input_video_reference":
			markVideoExecution(rawTopString(part, "execution"), needs)
		case "video_url", "input_video":
			needs.videoInputClient = true
		case "video":
			// Messages API video block (Anthropic-compatible providers accept
			// it; MessagesToChat preserves it as a {"type":"video"} part).
			needs.videoInputClient = true
		}
		if nested, ok := part.Raw("content"); ok {
			scanMediaParts(nested, needs, depth+1)
		}
	}
}

// scanMediaTools walks the top-level tools array for a video_read tool.
func scanMediaTools(raw []byte, needs *mediaNeeds) {
	tools, ok := jsonscan.ScanArray(raw)
	if !ok {
		return
	}
	for _, toolRaw := range tools {
		tool, ok := jsonscan.ScanTop(toolRaw)
		if !ok {
			continue
		}
		if rawTopString(tool, "type") != "video_read" {
			continue
		}
		markVideoExecution(rawTopString(tool, "execution"), needs)
	}
}

// markVideoExecution records which video mode an execution field asks for: a
// missing (or unrecognized) execution is client mode, the tool's default.
func markVideoExecution(execution string, needs *mediaNeeds) {
	if strings.EqualFold(strings.TrimSpace(execution), "server") {
		needs.videoServer = true
		return
	}
	needs.videoReadClient = true
}

// credentialRejectsMedia reports whether the (model, credential) pair declared
// false for any capability the request needs. A nil flag is unknown and never
// excludes the credential.
func credentialRejectsMedia(mm *models.Manager, modelID, credential string, needs mediaNeeds) bool {
	if needs.audio {
		if flag := mm.GetSupportsAudioInput(modelID, credential); flag != nil && !*flag {
			return true
		}
	}
	if needs.needsVideoClient() {
		if flag := mm.GetSupportsVideoClient(modelID, credential); flag != nil && !*flag {
			return true
		}
	}
	if needs.videoServer {
		if flag := mm.GetSupportsVideoServer(modelID, credential); flag != nil && !*flag {
			return true
		}
	}
	return false
}

// credentialAcceptsMedia reports whether the (model, credential) pair accepts
// every capability the request needs: each flag is true or unset.
func credentialAcceptsMedia(mm *models.Manager, modelID, credential string, needs mediaNeeds) bool {
	return !credentialRejectsMedia(mm, modelID, credential, needs)
}

// mediaExclusionsForModel returns the credentials of the model that declare
// false for a capability the request needs. It also records the rejections in
// the credential-selection metric, like reasoningOnlyExclusions does.
//
// Only credentials serving the model are considered: a credential-less model
// entry (no credential:) applies its flags to every credential by design, and
// a credential of another model must neither be excluded nor counted in the
// metric for this model's request.
func (p *Proxy) mediaExclusionsForModel(modelID string, needs mediaNeeds, permanentExclusions map[string]bool) map[string]bool {
	if p.modelManager == nil || p.balancer == nil || !needs.any() {
		return nil
	}
	var excluded map[string]bool
	for _, name := range p.modelManager.GetCredentialsForModel(modelID) {
		if permanentExclusions[name] || p.balancer.CredentialByName(name) == nil {
			continue
		}
		if !credentialRejectsMedia(p.modelManager, modelID, name, needs) {
			continue
		}
		if excluded == nil {
			excluded = make(map[string]bool)
		}
		excluded[name] = true
		if needs.audio && flagFalse(p.modelManager.GetSupportsAudioInput(modelID, name)) {
			monitoring.CredentialSelectionRejected.WithLabelValues("media_audio_input").Inc()
		}
		if needs.needsVideoClient() && flagFalse(p.modelManager.GetSupportsVideoClient(modelID, name)) {
			monitoring.CredentialSelectionRejected.WithLabelValues("media_video_client").Inc()
		}
		if needs.videoServer && flagFalse(p.modelManager.GetSupportsVideoServer(modelID, name)) {
			monitoring.CredentialSelectionRejected.WithLabelValues("media_video_server").Inc()
		}
	}
	return excluded
}

func flagFalse(flag *bool) bool {
	return flag != nil && !*flag
}

// mediaRequirementLabels lists the human-readable requirements of a request, in
// a stable order, for the "no credential accepts ..." refusal.
func mediaRequirementLabels(needs mediaNeeds) []string {
	var labels []string
	if needs.audio {
		labels = append(labels, "audio input")
	}
	if needs.videoReadClient {
		labels = append(labels, "video_read with execution: client")
	}
	if needs.videoInputClient {
		labels = append(labels, "video input")
	}
	if needs.videoServer {
		labels = append(labels, "video_read with execution: server")
	}
	return labels
}

// mediaRequirementsSatisfiedBy lists which of needs a single credential accepts.
func credentialAcceptsRequirement(mm *models.Manager, modelID, credential string, needs mediaNeeds) mediaNeeds {
	var accepted mediaNeeds
	if needs.audio && !flagFalse(mm.GetSupportsAudioInput(modelID, credential)) {
		accepted.audio = true
	}
	if needs.videoReadClient && !flagFalse(mm.GetSupportsVideoClient(modelID, credential)) {
		accepted.videoReadClient = true
	}
	if needs.videoInputClient && !flagFalse(mm.GetSupportsVideoClient(modelID, credential)) {
		accepted.videoInputClient = true
	}
	if needs.videoServer && !flagFalse(mm.GetSupportsVideoServer(modelID, credential)) {
		accepted.videoServer = true
	}
	return accepted
}

// A passthrough preserves video and structured tool outputs. Native
// converters only support audio in ordinary input on Vertex/Gemini.
// Passthrough and native converters flatten instructions to plain text.
func (p *Proxy) responsesRouteAcceptsMedia(input mediaRoutingRequest, cred *config.CredentialConfig) bool {
	realModelID := input.realModelID
	if !cred.IsProxyLike() {
		if resolved, ok := p.modelManager.GetRealModelNameForCredential(input.modelID, cred.Name); ok {
			realModelID = resolved
		}
	}
	needs := input.needs
	route := p.responsesRoute(input.modelID, realModelID, cred, input.body)
	if route == responsesPassthrough {
		return !needs.instructionsMedia
	}
	if needs.needsVideoClient() || needs.toolOutputAudio {
		return false
	}
	if route == responsesNativeConverter {
		switch cred.EffectiveProviderType() {
		case config.ProviderTypeVertexAI, config.ProviderTypeGemini:
			return !needs.instructionsMedia
		default:
			return false
		}
	}
	// A forced Chat route may still translate the Chat message to
	// Anthropic, which replaces audio with a text placeholder.
	switch cred.EffectiveProviderType() {
	case config.ProviderTypeAnthropic, config.ProviderTypeCometAPI, config.ProviderTypeProMan:
		return false
	case config.ProviderTypeBedrock:
		return !converter.IsAnthropicBedrockModel(realModelID)
	}
	return true
}

// applyMediaRouting enforces the media capabilities of the model's credentials
// before a credential is picked:
//
//   - a server-mode video request is always refused with 400 (the router has no
//     /v1/files); the message says no credential accepts it when every
//     credential of the model declares supports_video_server: false, and
//     otherwise names the missing Files API;
//   - otherwise the credentials declaring false for a required capability are
//     returned in excluded (the caller adds them to routingExclusions and
//     stickyRequestExcluded, so they stay out on retries and the session
//     binding is held), and a request no permitted credential accepts is
//     refused with 400 naming the missing capability.
//
// A model with no configured credentials is left to the normal 404/503 path.
// mediaRoutingRequest carries what applyMediaRouting needs to judge the
// request: the detected media, the permanent routing exclusions established
// earlier in orchestration, and the request shape (to tell whether a /v1/responses
// video request can reach a credential natively or would be converted to Chat).
type mediaRoutingRequest struct {
	modelID             string
	realModelID         string
	needs               mediaNeeds
	permanentExclusions map[string]bool
	isResponsesAPI      bool
	body                []byte
}

func (p *Proxy) applyMediaRouting(
	w http.ResponseWriter,
	logCtx *RequestLogContext,
	input mediaRoutingRequest,
) (excluded map[string]bool, ok bool) {
	modelID := input.modelID
	needs := input.needs
	if !needs.any() || p.modelManager == nil || p.balancer == nil || !p.isConfiguredModel(modelID) {
		return nil, true
	}
	candidates := p.modelManager.GetCredentialsForModel(modelID)
	if len(candidates) == 0 {
		return nil, true
	}

	permitted := make([]*config.CredentialConfig, 0, len(candidates))
	for _, name := range candidates {
		if input.permanentExclusions[name] {
			continue
		}
		cred := p.balancer.CredentialByName(name)
		if cred == nil || !cred.VisibleTo(logCtx.Scope) {
			continue
		}
		if p.modelManager.IsEnabled() && !p.modelManager.HasModelScoped(name, modelID, logCtx.Scope) {
			continue
		}
		permitted = append(permitted, cred)
	}

	excluded = p.mediaExclusionsForModel(modelID, needs, input.permanentExclusions)

	reject := func(message string) (map[string]bool, bool) {
		p.logger.WarnContext(logCtx.Context(), "Request rejected: no credential accepts the requested media",
			"error_code", http.StatusBadRequest,
			"model", modelID,
			"error", message,
			"request_id", logCtx.RequestID,
		)
		logCtx.Status = "failure"
		logCtx.HTTPStatus = http.StatusBadRequest
		logCtx.ErrorMsg = message
		WriteErrorBadRequest(w, message)
		return nil, false
	}

	if len(permitted) == 0 {
		return excluded, true
	}

	if needs.videoServer {
		accepted := false
		for _, cred := range permitted {
			name := cred.Name
			if !flagFalse(p.modelManager.GetSupportsVideoServer(modelID, name)) {
				accepted = true
				break
			}
		}
		if !accepted {
			return reject("Model " + modelID + ": no credential accepts video_read with execution: server")
		}
		return reject("Model " + modelID + ": video_read with execution: server requires the Files API (/v1/files), which this router does not provide")
	}

	// A permitted credential accepts the request only if it accepts every
	// required capability. When none does, name what is missing: the
	// requirements no credential accepts, or all of them when each is accepted
	// by some credential but never by one credential together.
	accepting := 0
	var incompatible []string
	for _, cred := range permitted {
		name := cred.Name
		if !credentialAcceptsMedia(p.modelManager, modelID, name, needs) {
			continue
		}
		accepting++
		if input.isResponsesAPI && !p.responsesRouteAcceptsMedia(input, cred) {
			incompatible = append(incompatible, name)
		}
	}
	if accepting == 0 {
		var union mediaNeeds
		for _, cred := range permitted {
			name := cred.Name
			accepted := credentialAcceptsRequirement(p.modelManager, modelID, name, needs)
			union.audio = union.audio || accepted.audio
			union.videoReadClient = union.videoReadClient || accepted.videoReadClient
			union.videoInputClient = union.videoInputClient || accepted.videoInputClient
			union.videoServer = union.videoServer || accepted.videoServer
		}
		missing := needs
		missing.audio = needs.audio && !union.audio
		missing.videoReadClient = needs.videoReadClient && !union.videoReadClient
		missing.videoInputClient = needs.videoInputClient && !union.videoInputClient
		missing.videoServer = needs.videoServer && !union.videoServer
		if !missing.any() {
			missing = needs
		}
		return reject("Model " + modelID + ": no credential accepts " + strings.Join(mediaRequirementLabels(missing), ", "))
	}
	// If all routes reject the shape, preserve the converter's specific 400.
	// Reject early where text flattening or a placeholder would lose media.
	if len(incompatible) > 0 {
		if len(incompatible) < accepting {
			if excluded == nil {
				excluded = make(map[string]bool)
			}
			for _, name := range incompatible {
				excluded[name] = true
			}
		} else if needs.instructionsMedia {
			return reject("Model " + modelID + ": media in instructions is not supported on this route; use input")
		} else if needs.audio && !needs.needsVideoClient() && !needs.toolOutputAudio {
			return reject("Model " + modelID + ": no credential accepts audio input")
		}
	}
	return excluded, true
}
