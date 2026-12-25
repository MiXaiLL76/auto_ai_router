package kafkalog

import "time"

// SpendEvent is the flat JSON event published to the "air.spend_logs" Kafka
// topic for every logged request. The struct is a superset of
// litellmdb/models.SpendLogEntry: credential/server metadata is broken out
// into typed fields instead of one JSON blob, so ClickHouse can ingest it
// with JSONEachRow and query it with plain GROUP BY. The one nested field is
// Attempts.
//
// Request/response body capture is intentionally out of scope here (separate
// ТЗ/PR) — the Body* fields are always zero-value placeholders.
type SpendEvent struct {
	// RequestID is the provider's response id when one was captured, so two
	// different calls can share it; it is also the Kafka message key.
	RequestID string `json:"request_id"`
	// AirEventID is minted by AIR for every call and never taken from the
	// client. It stays the same on every resend of the event, so consumers
	// deduplicate on it: Kafka delivers at least once.
	AirEventID string `json:"air_event_id"`
	// TraceID is the OpenTelemetry trace id of the request's spans.
	TraceID   string    `json:"trace_id,omitempty"`
	StartTime time.Time `json:"start_time"`
	EndTime   time.Time `json:"end_time"`
	// CompletionStartTime is the time-to-first-token (TTFT) timestamp, nil
	// when the request wasn't streamed or no chunk was ever written.
	CompletionStartTime *time.Time `json:"completion_start_time,omitempty"`
	// UpstreamSendMs is the router-side processing time in milliseconds:
	// elapsed time from request start (start_time) to the first upstream
	// send. Unlike duration_ms it excludes upstream latency entirely — it
	// isolates auth/rate-limit/credential-selection/body-conversion cost —
	// and is omitted when the request never reached a provider. Both this
	// and ttft_ms are derived timings, so duration_ms decomposes as
	// upstream_send_ms + "time the upstream took".
	UpstreamSendMs *int64 `json:"upstream_send_ms,omitempty"`
	// RetryMs, ConnWaitMs and TTFBMs divide the time after upstream_send_ms
	// for the serving credential's attempt.
	//
	// RetryMs is the first upstream send to the serving attempt's send.
	RetryMs *int64 `json:"retry_ms,omitempty"`
	// ConnWaitMs is the serving attempt asking for a connection to having one.
	ConnWaitMs *int64 `json:"conn_wait_ms,omitempty"`
	// ConnReused is whether that connection was a pooled one.
	ConnReused *bool `json:"conn_reused,omitempty"`
	// TTFBMs is the serving attempt's request written to the first byte of
	// the response.
	TTFBMs *int64 `json:"ttfb_ms,omitempty"`
	// UpstreamAttempts is the number of times the request was sent upstream.
	UpstreamAttempts int `json:"upstream_attempts"`
	// Exit is the exit the serving attempt left through: the name its proxy
	// gave itself in the Via of its reply to CONNECT.
	Exit string `json:"exit,omitempty"`
	// ExitRTTMs and ExitConnectMs are the round trip to that exit and the
	// exit's connect to the provider (its Server-Timing), measured when the
	// connection was opened.
	ExitRTTMs     *int64 `json:"exit_rtt_ms,omitempty"`
	ExitConnectMs *int64 `json:"exit_connect_ms,omitempty"`
	// Attempts is every upstream attempt of the request, in the order sent.
	Attempts   []Attempt `json:"attempts,omitempty"`
	DurationMs int64     `json:"duration_ms"`
	TTFTMs     *int64    `json:"ttft_ms,omitempty"`

	CallType     string `json:"call_type"`
	APIBase      string `json:"api_base"`
	Status       string `json:"status"` // "success" | "failure"
	HTTPStatus   int    `json:"http_status"`
	ErrorMessage string `json:"error_message,omitempty"`
	ErrorClass   string `json:"error_class,omitempty"`

	Model      string `json:"model"`      // Model alias, as requested by the client
	RealModel  string `json:"real_model"` // Real upstream model name (price lookup key)
	ModelID    string `json:"model_id"`   // "credential_name:model_name"
	ModelGroup string `json:"model_group"`

	CredentialName                 string `json:"credential_name"`
	CredentialType                 string `json:"credential_type"`
	CredentialBaseURL              string `json:"credential_base_url"`
	CredentialIsProxyRequest       bool   `json:"credential_is_proxy_request"`
	CredentialActualCredentialName string `json:"credential_actual_credential_name,omitempty"`
	// CredentialRoutingReason is why the credential was chosen when it was not
	// the ordinary priority/session selection: "thought_signature_owner" (the
	// credential that issued the Gemini thought signature the request replays),
	// "thought_signature_project" (another credential of that project) or
	// "thought_signature_platform" (another project of that platform). Empty
	// for every ordinary turn.
	CredentialRoutingReason string `json:"credential_routing_reason,omitempty"`

	ServerRouterID string `json:"server_router_id"`
	ServerVersion  string `json:"server_version"`
	ServerCommit   string `json:"server_commit"`
	ServiceName    string `json:"service_name"`

	PromptTokens           int `json:"prompt_tokens"`
	CompletionTokens       int `json:"completion_tokens"`
	TotalTokens            int `json:"total_tokens"`
	AudioInputTokens       int `json:"audio_input_tokens"`
	AudioOutputTokens      int `json:"audio_output_tokens"`
	CachedInputTokens      int `json:"cached_input_tokens"`
	CachedAudioInputTokens int `json:"cached_audio_input_tokens"`
	CacheCreationTokens    int `json:"cache_creation_tokens"`
	CacheCreation5mTokens  int `json:"cache_creation_5m_tokens"`
	CacheCreation1hTokens  int `json:"cache_creation_1h_tokens"`
	CacheCreation12hTokens int `json:"cache_creation_12h_tokens"`
	// CacheType is the explicit-cache mode marker (converter.CacheTypeExplicit,
	// i.e. "ephemeral", for Alibaba/Qwen) — present even when the request's
	// cache cost ended up zero (no explicit tariff configured, or free), so
	// the cache mode is still visible for spend analysis.
	CacheType                string `json:"cache_type,omitempty"`
	CachedOutputTokens       int    `json:"cached_output_tokens"`
	ReasoningTokens          int    `json:"reasoning_tokens"`
	AcceptedPredictionTokens int    `json:"accepted_prediction_tokens"`
	RejectedPredictionTokens int    `json:"rejected_prediction_tokens"`
	ImageCount               int    `json:"image_count"`
	ImageTokens              int    `json:"image_tokens"`
	VideoInputTokens         int    `json:"video_input_tokens"`
	OutputImageTokens        int    `json:"output_image_tokens"`
	WebSearchRequests        int    `json:"web_search_requests"`
	WebSearchContextSize     string `json:"web_search_context_size,omitempty"`
	// WebFetchRequests counts the billable web fetches the router executed
	// (a fetch that returned page content).
	WebFetchRequests int `json:"web_fetch_requests"`
	// MoonshotSearchRequests, MoonshotSearchProRequests and
	// MoonshotFetchRequests count the router's own Moonshot calls that
	// succeeded and produced something: a Basic search, a Pro search, and a
	// fetch that returned page content. A failed or empty call is not
	// counted -- and not charged.
	MoonshotSearchRequests    int `json:"moonshot_search_requests"`
	MoonshotSearchProRequests int `json:"moonshot_search_pro_requests"`
	MoonshotFetchRequests     int `json:"moonshot_fetch_requests"`
	// DeepSeekSearchCalls, DeepSeekFetchCalls and DeepSeekImageSearchCalls
	// count DeepSeek's own server tools (deepseek_web_search and
	// deepseek_read_url) executed inside the request: searches (no image
	// searches), page fetches and image searches. They are free at DeepSeek
	// -- only the tokens the results add to the context are billed -- so
	// they carry no cost and are apart from web_search_requests (the paid
	// search, the router's DeepSeek adapter or another provider's built-in).
	DeepSeekSearchCalls      int `json:"deepseek_search_calls"`
	DeepSeekFetchCalls       int `json:"deepseek_fetch_calls"`
	DeepSeekImageSearchCalls int `json:"deepseek_image_search_calls"`
	// MoonshotSearchCost, MoonshotSearchProCost and MoonshotFetchCost are
	// what those calls cost, at the tool price document's per-call prices.
	// They are apart from the model's own token costs, and they are what
	// the built-in tools' costs (web_search_cost, web_fetch_cost) are for
	// the model's own tools: the difference is that these are the ROUTER's
	// calls, on a provider's search API, not the model's.
	MoonshotSearchCost    float64 `json:"moonshot_search_cost"`
	MoonshotSearchProCost float64 `json:"moonshot_search_pro_cost"`
	MoonshotFetchCost     float64 `json:"moonshot_fetch_cost"`
	// Built-in server-side tool usage beyond web search (xAI).
	XSearchCalls           int `json:"x_search_calls"`
	XSearchPosts           int `json:"x_search_posts"`
	XSearchProfiles        int `json:"x_search_profiles"`
	CodeExecutionCalls     int `json:"code_execution_calls"`
	AttachmentSearchCalls  int `json:"attachment_search_calls"`
	CollectionsSearchCalls int `json:"collections_search_calls"`
	MCPCalls               int `json:"mcp_calls"`
	ImageToolGenerations   int `json:"image_tool_generations"`
	ImageToolEdits         int `json:"image_tool_edits"`

	InputCost             float64 `json:"input_cost"`
	OutputCost            float64 `json:"output_cost"`
	AudioInputCost        float64 `json:"audio_input_cost"`
	AudioOutputCost       float64 `json:"audio_output_cost"`
	ReasoningCost         float64 `json:"reasoning_cost"`
	CachedInputCost       float64 `json:"cached_input_cost"`
	ExplicitCacheReadCost float64 `json:"explicit_cache_read_cost"`
	CacheCreationCost     float64 `json:"cache_creation_cost"`
	CachedOutputCost      float64 `json:"cached_output_cost"`
	PredictionCost        float64 `json:"prediction_cost"`
	ImageCost             float64 `json:"image_cost"`
	VideoInputCost        float64 `json:"video_input_cost"`
	WebSearchCost         float64 `json:"web_search_cost"`
	WebFetchCost          float64 `json:"web_fetch_cost"`
	XSearchCost           float64 `json:"x_search_cost"`
	CodeExecutionCost     float64 `json:"code_execution_cost"`
	AttachmentSearchCost  float64 `json:"attachment_search_cost"`
	CollectionsSearchCost float64 `json:"collections_search_cost"`
	ImageToolCost         float64 `json:"image_tool_cost"`
	// ToolUsageCost sums web_search_cost and the other tool costs above; it is
	// a breakdown figure already contained in total_cost.
	ToolUsageCost float64 `json:"tool_usage_cost"`
	TotalCost     float64 `json:"total_cost"`
	// ProviderReportedCost is the provider's own cost of the request (xAI
	// cost_in_usd_ticks, aggregators' usage.cost) for reconciliation; absent
	// (NULL in ClickHouse) when the provider did not report one. Not part of
	// total_cost.
	ProviderReportedCost *float64 `json:"provider_reported_cost,omitempty"`

	// BillingPriceSource, BillingProfileID, BillingProfileSHA256 and
	// BillingProfileVersion identify the tariff actually used to price this
	// request, the same way LiteLLM_SpendLogs.metadata's spend_logs_metadata
	// object already does (see addOrganizationPolicySpendMetadata) -- set
	// only for an organization with custom pricing (HasCustomPricing()), so
	// a request billed from the default price list carries none of them.
	// BillingPriceSource is "file" (an organization's model_prices_link) or
	// "db" (an air_price_profile row selected by canary/full rollout, or a
	// DB-only organization's own baseline); BillingProfileVersion is the
	// air_price_profile version and is empty for the file source, which has
	// no notion of one.
	BillingPriceSource    string `json:"billing_price_source,omitempty"`
	BillingProfileID      string `json:"billing_profile_id,omitempty"`
	BillingProfileSHA256  string `json:"billing_profile_sha256,omitempty"`
	BillingProfileVersion string `json:"billing_profile_version,omitempty"`

	// VATIncluded marks this request's billed amount as including VAT, per
	// the organization's own vat_included setting (OrganizationPolicy.
	// IncludesVAT) -- independent of custom pricing, so unlike the billing_*
	// fields above this is always present, never omitted: it is a plain
	// yes/no on every row, not an optional identity that only applies to
	// some of them. The router never computes or applies a VAT rate itself;
	// this only records the organization's own configured setting.
	VATIncluded bool `json:"vat_included"`

	APIKeyHash        string `json:"api_key_hash"`
	UserID            string `json:"user_id"`
	TeamID            string `json:"team_id"`
	OrganizationID    string `json:"organization_id"`
	EndUser           string `json:"end_user"`
	KeyAlias          string `json:"key_alias,omitempty"`
	UserAlias         string `json:"user_alias,omitempty"`
	TeamAlias         string `json:"team_alias,omitempty"`
	OrganizationAlias string `json:"organization_alias,omitempty"`

	RequesterIP string  `json:"requester_ip"`
	UserAgent   string  `json:"user_agent"`
	SessionID   string  `json:"session_id"`
	OverheadMs  float64 `json:"overhead_ms"`

	// CacheEligibilitySource is the client-supplied signal, if any, that made
	// this request eligible for the router's automatic Anthropic
	// cache_control injection: "session_header", "session_body",
	// "safety_identifier", "user_field", "previous_response_id", "prompt_hash"
	// (session_sticky_prompt_hash), or empty
	// when the client sent none of those. safety_identifier and user_field
	// are kept apart because the latter is routinely just an
	// application-level end-user id with no session intent at all.
	CacheEligibilitySource string `json:"cache_eligibility_source,omitempty"`
	// CacheControlOutcome is "client_supplied" (the client's own request
	// already carried cache_control), "router_injected" (this router added
	// it), "none" (neither happened, though the request/model shape could
	// have supported it), or empty when the credential's wire protocol
	// doesn't use cache_control at all (non-Anthropic-family provider).
	CacheControlOutcome string `json:"cache_control_outcome,omitempty"`

	// CacheMarkersIn* count cache_control markers on the client's own
	// request body, by where they sit -- CacheControlOutcome only looks at
	// messages/system, so these are what catches a marker the client placed
	// on a tool definition instead (Anthropic allows that, and the router's
	// own tool converter forwards it verbatim -- it reaches the provider and
	// can cause real cache reads/writes that CacheControlOutcome's "none"
	// can't explain). Counted once per request, independent of which
	// credential serves it. CacheMarkersInTTL1h is how many of the three
	// counts specify the 1h extended TTL rather than the 5m default.
	CacheMarkersInSystem   int `json:"cache_markers_in_system"`
	CacheMarkersInMessages int `json:"cache_markers_in_messages"`
	CacheMarkersInTools    int `json:"cache_markers_in_tools"`
	CacheMarkersInTTL1h    int `json:"cache_markers_in_ttl_1h"`
	// CacheMarkersOut* are the same four counts, but on the final body this
	// attempt actually sent to its Anthropic-wire credential -- zero across
	// all four when no Anthropic-wire credential was ever attempted.
	// Comparing In and Out answers what the diagnosis in #381 alone could
	// not: whether a marker the client sent actually survived the router's
	// conversion pipeline to reach the provider.
	CacheMarkersOutSystem   int `json:"cache_markers_out_system"`
	CacheMarkersOutMessages int `json:"cache_markers_out_messages"`
	CacheMarkersOutTools    int `json:"cache_markers_out_tools"`
	CacheMarkersOutTTL1h    int `json:"cache_markers_out_ttl_1h"`

	// Placeholder fields for the deferred request/response body capture PR.
	// Always false/0 — no capture logic exists yet.
	BodyCaptured      bool `json:"body_captured"`
	BodyRequestBytes  int  `json:"body_request_bytes"`
	BodyResponseBytes int  `json:"body_response_bytes"`

	// FinishReason is what the CLIENT received: stop, length, tool_calls,
	// content_filter (or the provider's own value on a route that passes it
	// through, such as /v1/messages). Empty when the answer never reached a
	// terminal event (a transport failure, a client abort).
	FinishReason string `json:"finish_reason,omitempty"`
	// ProviderStopReason is the provider's own value, untranslated: Anthropic's
	// stop_reason, Gemini's finishReason, an OpenAI finish_reason, a Responses
	// status. Kept apart from FinishReason because the router's conversion
	// flattens several provider values into one OpenAI value (Gemini's SAFETY,
	// PROHIBITED_CONTENT and IMAGE_SAFETY all become content_filter).
	ProviderStopReason string `json:"provider_stop_reason,omitempty"`
	// StopCategory is the provider-specific category behind a refusal:
	// Anthropic's stop_details.category, Gemini's finishReason or
	// promptFeedback.blockReason, Azure's filtered content_filter_results
	// categories. Never the provider's explanation text.
	StopCategory string `json:"stop_category,omitempty"`
	// Outcome is the request's single-word verdict: stop, max_tokens,
	// tool_calls, refusal, content_filter, guardrail, error, other.
	Outcome string `json:"outcome,omitempty"`
	// GuardrailAction is Bedrock's amazon-bedrock-guardrailAction: INTERVENED or
	// NONE. Empty when no guardrail assessed the request.
	GuardrailAction string `json:"guardrail_action,omitempty"`
	// ErrorCode is the classifier's code for a failed request
	// (content_policy_violation, invalid_image, invalid_image_format,
	// too_many_images, image_too_large, ...), independent of error_class, which
	// is derived from the HTTP status alone.
	ErrorCode string `json:"error_code,omitempty"`

	// InputImageCount counts the images in the CLIENT's request: parts of the
	// conversation, not images the model was asked to generate (that is
	// ImageCount). InputDocumentCount counts PDFs and other documents.
	InputImageCount    int `json:"input_image_count"`
	InputDocumentCount int `json:"input_document_count"`
	// InputImageBytes is the decoded size of the request's inline images (a
	// base64 payload's length, not the encoded one); images given by URL add
	// nothing here.
	InputImageBytes int64 `json:"input_image_bytes"`
	// InputImageFormats lists the distinct media types of the request's inline
	// images, e.g. ["image/png","image/jpeg"].
	InputImageFormats []string `json:"input_image_formats,omitempty"`
	// InputImageURLCount counts images given by URL rather than inline.
	InputImageURLCount int `json:"input_image_url_count"`
	// InputImageSHA256 holds the sha256 of each inline image (base64 or data
	// URL), in request order. Calculated in the background after the request is
	// sent; images by URL are not fetched and never hashed. The images
	// themselves are not stored, so this is the only way to correlate two
	// requests carrying the same picture.
	InputImageSHA256 []string `json:"input_image_sha256,omitempty"`

	// OutputChars is the length of the answer text in characters, taken from the
	// same accumulator the completion-token estimate uses. It tells an answer
	// with completion_tokens: 0 (a provider that reports none, or reports zero)
	// apart from a request that produced nothing at all.
	OutputChars int `json:"output_chars"`
	// UsageSource is where the billed usage came from: provider, estimated or
	// missing.
	UsageSource string `json:"usage_source,omitempty"`

	// ModerationObservation is the verdict or error of the request's content
	// moderation, when the request was screened. The spend row carries it so
	// that an enforce-mode deployment without the router-response topic still
	// has a record of the score and questions behind a blocked or allowed
	// request; the router-response event carries the same observation.
	*ModerationObservation
}

// Attempt is one upstream attempt of a request.
type Attempt struct {
	Credential  string `json:"credential"`
	Exit        string `json:"exit,omitempty"`
	Kind        string `json:"kind"` // "first" | "retry" | "fallback"
	RetryReason string `json:"retry_reason,omitempty"`
	HTTPStatus  int    `json:"http_status"`
	// ThrottleKind is the subtype of the provider's 429 this attempt ended
	// on -- "per_minute", "daily_quota", "billing_cap", "capacity" and the
	// rest of the classifier's vocabulary (see the router's 429
	// classifier). It is "" for an attempt that ended on anything else.
	//
	// The status alone cannot tell a window that clears in seconds from a
	// quota that clears tomorrow, and the two need opposite reactions, so
	// the kind travels with the attempt: it is what makes the history in
	// air.attempts say WHICH limit was hit.
	ThrottleKind string `json:"throttle_kind,omitempty"`
	// ThrottleCode and ThrottleMessage are the provider's own error code and
	// message for that 429, from the same body. The kind is a fixed
	// vocabulary; these are what the provider actually said, kept because a
	// recovered 429 leaves no saved response body.
	ThrottleCode      string    `json:"throttle_code,omitempty"`
	ThrottleMessage   string    `json:"throttle_message,omitempty"`
	UpstreamRequestID string    `json:"upstream_request_id,omitempty"`
	ErrorType         string    `json:"error_type,omitempty"`
	ErrorMessage      string    `json:"error_message,omitempty"`
	StartTime         time.Time `json:"start_time"`
	DurationMs        int64     `json:"duration_ms"`
	TTFBMs            *int64    `json:"ttfb_ms,omitempty"`
	ConnReused        *bool     `json:"conn_reused,omitempty"`
	IsFinal           bool      `json:"is_final"`
}

// Key returns the Kafka record key (request_id), guaranteeing all events for
// the same request land on the same partition.
func (e *SpendEvent) Key() []byte {
	if e == nil {
		return nil
	}
	return []byte(e.RequestID)
}

// RawBodyEvent is a separate, independently-toggleable event published to
// its own Kafka topic (default "raw-bodies", see KafkaRawBodiesConfig)
// carrying the untruncated request/response bodies for a *failed* request
// only. Deliberately not part of SpendEvent/air.spend_logs: those rows are
// kept far longer (billing/analytics) and are meant to stay light, while raw
// bodies are bulky, only useful for a short debugging window, and need their
// own, independently configurable retention. Join back to the matching
// SpendEvent/air.errors row on (request_id, server_router_id) -- request_id
// alone can collide across hops of a chained request that land in the same
// millisecond (see air.logs' ORDER BY, which includes server_router_id for
// the same reason).
type RawBodyEvent struct {
	// ScopedBytes charges full capture against the manager's in-flight budget.
	ScopedBytes    int `json:"-"`
	owner          *DefaultRawBodyManager
	RequestID      string    `json:"request_id"`
	ServerRouterID string    `json:"server_router_id"`
	StartTime      time.Time `json:"start_time"`
	// EndTime is when this router finished processing the request -- for a
	// failure row, effectively when the error was finalized/detected (exact
	// moment for a direct 4xx/5xx response, end of stream processing for a
	// mid-stream SSE error). Same value as the matching SpendEvent.EndTime
	// for this request, computed at the same call site (logSpendToLiteLLMDB),
	// not independently -- so the two never drift for one logical request.
	EndTime    time.Time `json:"end_time"`
	HTTPStatus int       `json:"http_status"`
	ErrorClass string    `json:"error_class,omitempty"`
	// ErrorOrigin names the specific code path that produced this failure
	// (see proxy.ErrorOrigin's doc comment) -- deliberately only published
	// here, not on SpendEvent/LiteLLM_SpendLogs: several of its values
	// (all_attempts_exhausted, proxy_forward_error, response_too_large) mean
	// ResponseBody is empty (the upstream never actually responded), and this
	// raw-bodies pipeline is exactly the debugging-focused, short-retention
	// event meant to answer "why" for that case -- the long-retention
	// billing/analytics event stays free of an operational-debugging-only tag.
	ErrorOrigin string `json:"error_origin,omitempty"`
	// ResponseBody is the raw upstream provider error body, capped at
	// maxErrorBodyRawBytes. Same capture sites as SpendEvent.ErrorMessage
	// used to populate before this event type existed, just uncapped at 512
	// bytes.
	//
	// Published verbatim: it is the provider describing its own failure, and
	// it is the only field that says WHY a request failed ("usage limit
	// reached", "content policy violation", ...). The one exception is a
	// credential whose error text echoes the caller's own credential back
	// (CometAPI, ProMan) -- that body is reduced to a byte count, so the
	// credential does not ride along with it.
	ResponseBody string `json:"response_body,omitempty"`
	// RequestBody is the client's own request body (e.g. the prompt),
	// capped like ResponseBody except during scoped capture. Populated when
	// KafkaRawBodiesConfig.StoreRawBody is explicitly enabled -- off by
	// default, since this is a materially bigger privacy commitment than
	// shipping a provider's own error text and must be an explicit,
	// separate opt-in, not a side effect of turning RawBodies on.
	RequestBody string `json:"request_body,omitempty"`
	// ClientResponseBody is what the router actually sent back to the client
	// for this failure -- which is usually NOT the same as ResponseBody.
	// maskedUpstreamErrorBody replaces the provider's own error text with a
	// short, pre-vetted message for essentially every 4xx/5xx response
	// (unconditionally, not just for specific credential types -- see
	// internal/proxy/errors.go), specifically so provider internals are never
	// echoed back to the client. This field lets an operator see both sides:
	// what the provider actually said (ResponseBody) and what the client was
	// told instead (ClientResponseBody). The two are identical only when a
	// mid-stream error was detected after the response had already committed
	// (nothing left to mask at that point -- the client already received
	// those exact bytes as they streamed through).
	//
	// Published verbatim: the router masked this body before writing it to
	// the client, so what lands here is a classified message from a fixed
	// list, a code and a param -- never the provider's free text. The
	// CometAPI/ProMan exception of ResponseBody applies here as well: on a
	// mid-stream failure this body IS the provider's raw bytes, so
	// publishing it verbatim would publish the credential with them.
	ClientResponseBody string `json:"client_response_body,omitempty"`
}

// Key returns the Kafka record key (request_id), matching SpendEvent's
// partitioning so a request's spend event and raw-body event -- when both
// are published -- land on the same partition and stay orderable.
func (e *RawBodyEvent) Key() []byte {
	if e == nil {
		return nil
	}
	return []byte(e.RequestID)
}

// RouterResponseEvent is what the router ANSWERED to the client, published
// to its own Kafka topic (default "router-responses", see
// KafkaRouterResponsesConfig) and its own ClickHouse table.
//
// It is deliberately a separate event type from RawBodyEvent rather than
// another field on it: the two carry different streams with different
// volumes and different retentions. Raw-body events are the rare error path
// (a failed request's bodies); these are every request's answer, which is a
// high-volume stream an operator usually enables only for a debugging
// window. Keeping them apart lets the retention of each be sized on its own
// and keeps the spend log -- billed on, kept for years -- free of response
// bodies.
//
// The body is the response AFTER the router's own transformations: model
// alias resolution, the Responses/Chat shape conversion, the cost injection.
// That is the point of the event -- it answers "what did this key actually
// get", which neither the spend log nor the request body can.
type RouterResponseEvent struct {
	RequestID      string    `json:"request_id"`
	AirEventID     string    `json:"air_event_id,omitempty"`
	ServerRouterID string    `json:"server_router_id"`
	StartTime      time.Time `json:"start_time"`
	EndTime        time.Time `json:"end_time"`
	HTTPStatus     int       `json:"http_status"`
	// Status is the canonical "success"/"failure" the spend log uses for
	// the same request, so the two can be joined and compared without
	// inferring the outcome from the HTTP status (a mid-stream error is a
	// failure with a 2xx HTTP status).
	Status string `json:"status"`
	// ErrorClass and ErrorOrigin carry the same values the spend log's
	// failure rows carry, for the failed requests -- so a response body can
	// be read next to why it failed.
	ErrorClass  string `json:"error_class,omitempty"`
	ErrorOrigin string `json:"error_origin,omitempty"`
	// Model is the client-facing model name (the one the client asked
	// for), and RealModel the provider-side one, so a row explains which
	// alias produced which answer.
	Model     string `json:"model,omitempty"`
	RealModel string `json:"real_model,omitempty"`
	// Credential is the credential that served the request.
	Credential string `json:"credential,omitempty"`
	// ResponseBody is the body the client received, capped at
	// maxRouterResponseBodyBytes. Masked per
	// KafkaRouterResponsesConfig.RedactSensitiveFields: the model's own
	// text becomes "REDACTED" while the structure survives.
	ResponseBody string `json:"response_body,omitempty"`
	// IsStreaming is true when the client asked for a stream. The captured
	// body for a streamed request is the reassembled (non-stream) shape the
	// router produced for it -- for a client that asked for a stream, that is
	// NOT what the client received, and the field says so.
	IsStreaming bool `json:"is_streaming,omitempty"`
	*ModerationObservation
}

// ModerationObservation pairs a moderation decision or error with the provider outcome.
type ModerationObservation struct {
	Mode                 string             `json:"moderation_mode"`
	ModerationModel      string             `json:"moderation_model"`
	Score                *float64           `json:"moderation_score"`
	Scores               map[string]float64 `json:"moderation_scores,omitempty"`
	Threshold            *float64           `json:"moderation_threshold"`
	QuestionsVersion     string             `json:"moderation_questions_version"`
	ErrorKind            string             `json:"moderation_error_kind,omitempty"`
	ErrorMessage         string             `json:"moderation_error_message,omitempty"`
	ModerationHTTPStatus int                `json:"moderation_http_status"`
	OrganizationID       string             `json:"organization_id"`
	RequestPath          string             `json:"request_path"`
	Source               string             `json:"moderation_source"`
	Outcome              string             `json:"moderation_outcome"`
	RuleID               string             `json:"moderation_rule_id,omitempty"`
	Safety               string             `json:"moderation_safety,omitempty"`
	Categories           string             `json:"moderation_categories,omitempty"`
	DurationMS           int64              `json:"moderation_duration_ms"`
	WouldBlock           bool               `json:"would_block"`
	ProviderOutcome      string             `json:"provider_outcome"`
	ProviderHTTPStatus   int                `json:"provider_http_status,omitempty"`
	// SkippedAttachments names the attachments that could not be read and so
	// were not screened, so a consumer can tell "the text was clean" apart from
	// "part of this request was never looked at". Each entry is the content
	// position, the part's type and a label (filename, file_id or host), never
	// the attachment's own bytes.
	SkippedAttachments []string `json:"moderation_skipped_attachments,omitempty"`
}

// Key returns the Kafka record key (request_id), matching the other event
// types' partitioning so a request's spend, raw-body and response events
// land on the same partition and stay orderable.
func (e *RouterResponseEvent) Key() []byte {
	if e == nil {
		return nil
	}
	return []byte(e.RequestID)
}
