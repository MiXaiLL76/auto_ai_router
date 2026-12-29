// Package config loads, validates and represents the router's YAML configuration.
package config

import (
	"fmt"
	"log/slog"
	"os"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/scope"
	"gopkg.in/yaml.v3"
)

const DefaultMaxAttempts = 3
const DefaultBanDuration time.Duration = 0

// FallbackPriorityGroup is the primary-selection priority group assigned to every
// is_fallback credential. It is intentionally a large number so fallback credentials
// always sort into the last priority group (tried after every explicit tier) and read
// that way on the dashboard. Credentials may not set an explicit `priority:` alongside
// `is_fallback: true` — this value is assigned automatically (see Config.Validate).
const FallbackPriorityGroup = 999

// DefaultModelPricesSyncInterval is how often model prices are re-fetched from model_prices_link.
const DefaultModelPricesSyncInterval = 5 * time.Minute

// DefaultShutdownTimeout is how long a stopping server waits for in-flight requests before it cancels them.
const DefaultShutdownTimeout = 30 * time.Second

// DurationOptOut is the canonical negative value for the layered duration
// overrides (response_header_timeout, attempt_timeout_ban): -1s. Zero always
// means "inherit the next level" (model -> credential -> built-in default),
// while this value means "explicitly off, even if a higher level sets one".
// Validation rejects any other negative value rather than silently accepting,
// say, -999999s as an opt-out.
const DurationOptOut = -time.Second

// Realtime protocol identifiers. A realtime model is served over a long-lived
// WebSocket session on GET /v1/realtime, and the value names the provider's
// native wire protocol -- the router relays frames verbatim instead of
// translating them, so the client's SDK speaks the provider's protocol.
const (
	// RealtimeProtocolQwen is Alibaba Model Studio's native realtime protocol
	// (OpenAI-Realtime-style events: session.update, input_audio_buffer.append,
	// session.finish) over a WebSocket.
	RealtimeProtocolQwen = "qwen-livetranslate"
	// RealtimeProtocolGemini is Google's Live API protocol
	// (BidiGenerateContent over a WebSocket).
	RealtimeProtocolGemini = "gemini-live"
)

// DefaultRealtimeMaxSessionDuration caps one realtime session when neither the
// model nor server.realtime_max_session_duration sets a cap. It stays below
// the gateway's request timeout (960s) so the session is closed by the router,
// with a clear reason, rather than being cut off mid-stream by the gateway.
const DefaultRealtimeMaxSessionDuration = 15 * time.Minute

// Default realtime limits. They are deliberately on by default: a realtime
// session is a long-lived WebSocket that holds memory, CPU and a provider
// connection and produces spend rows while it runs, so an unbounded pool is
// one client mistake or one script away from exhausting a pod. Realtime
// sessions do not count against max_in_flight_requests; the caps below are
// what bounds them.
//
// Every limit can be overridden:
//   - MaxConcurrentRealtimeSessions is per router cluster when Redis is
//     configured (shared by every replica through the Redis lease counter),
//     and per process without Redis; 0 = default, -1 = unlimited.
//   - RealtimeKeySessionLimit is per API key per cluster (per process without
//     Redis); 0 = default, -1 = unlimited; a key's LiteLLM metadata can
//     override it per key/team/organization.
//   - RealtimeSessionLimit is per credential per cluster (per process without
//     Redis); 0 = default, -1 = unlimited.
//   - RealtimeMaxFrameMB bounds one WebSocket message; 0 = default.
//   - RealtimeMaxMessagesPerSecond and RealtimeMaxMBPerSecond bound how fast
//     one client may send messages/bytes into its session; 0 = default,
//     -1 = unlimited.
//   - RealtimeMaxSessionDuration is the server default; a model's
//     max_session_duration overrides it.
//   - RealtimeShutdownGrace bounds how long CloseRealtimeSessions waits on
//     shutdown; 0 = default.
const (
	DefaultMaxConcurrentRealtimeSessions = 50
	DefaultRealtimeKeySessionLimit       = 5
	DefaultRealtimeSessionLimit          = 10
	DefaultRealtimeMaxFrameMB            = 4
	DefaultRealtimeMaxMessagesPerSecond  = 100
	DefaultRealtimeMaxMBPerSecond        = 4
	DefaultRealtimeShutdownGrace         = 30 * time.Second
	// MaxRealtimeMaxFrameMB bounds server.realtime_max_frame_mb so the
	// byte limit cannot overflow and silently disable gorilla/websocket's
	// positive-only read limit. 1 GiB is far above any legitimate frame.
	MaxRealtimeMaxFrameMB = 1024
	// MaxRealtimeMaxMessagesPerSecond and MaxRealtimeMaxMBPerSecond keep the
	// per-session token buckets from being configured into absurd values.
	MaxRealtimeMaxMessagesPerSecond = 10000
	MaxRealtimeMaxMBPerSecond       = 1024
	// DefaultRealtimeLocalFallbackLimit is the conservative per-process cap
	// used when Redis is configured but unavailable: without it a Redis outage
	// would multiply the cluster cap by the number of replicas (6 x 50 = 300
	// sessions, above what the spend pipeline was measured to absorb).
	DefaultRealtimeLocalFallbackLimit = 10
)

var DefaultErrorCodes = []int{429}

// ProviderType represents the type of AI provider
type ProviderType string

const (
	ProviderTypeOpenAI    ProviderType = "openai"
	ProviderTypeVertexAI  ProviderType = "vertex-ai"
	ProviderTypeGemini    ProviderType = "gemini"
	ProviderTypeAnthropic ProviderType = "anthropic"
	ProviderTypeCometAPI  ProviderType = "cometapi"
	ProviderTypeProMan    ProviderType = "proman"
	ProviderTypeBedrock   ProviderType = "bedrock"
	ProviderTypeProxy     ProviderType = "proxy"
	ProviderTypeAIR       ProviderType = "air"
	// ProviderTypeVLLM is a self-hosted vLLM server (LiteLLM's "hosted_vllm").
	// It speaks the OpenAI wire protocol (see EffectiveProviderType) but keeps its
	// own identity so spend logs and daily aggregates record custom_llm_provider
	// "vllm", and so vLLM-only behaviour (per-model default sampling params)
	// never leaks into other OpenAI-compatible providers.
	ProviderTypeVLLM ProviderType = "vllm"
)

// LogValue implements slog.LogValuer so structured log backends (e.g. the
// OTEL bridge) serialize ProviderType as a plain string instead of an
// unhandled custom type.
func (p ProviderType) LogValue() slog.Value {
	return slog.StringValue(string(p))
}

// IsValid checks if the provider type is valid
func (p ProviderType) IsValid() bool {
	switch p {
	case ProviderTypeOpenAI, ProviderTypeVertexAI, ProviderTypeGemini, ProviderTypeAnthropic, ProviderTypeCometAPI, ProviderTypeProMan, ProviderTypeBedrock, ProviderTypeProxy, ProviderTypeAIR, ProviderTypeVLLM:
		return true
	}
	return false
}

// googleGeminiProviderAliases lists provider-identifier substrings
// (custom_llm_provider from LiteLLM DB config, litellm_provider from price
// files) that refer to Google's Gemini model family, regardless of which
// auth mechanism reaches it: AI Studio ("gemini", "google",
// "google_ai_studio") or Vertex AI ("vertex", "vertex_ai"). Kept as the
// single source of truth so DB provider-type routing and Gemini-specific
// billing rules can't silently drift apart, as they did before this list
// existed (billing only recognized "gemini"/"vertex" while routing already
// accepted "google"/"google_ai_studio").
var googleGeminiProviderAliases = []string{"gemini", "vertex", "google"}

// IsGoogleGeminiProvider reports whether provider matches any known Google
// Gemini/Vertex AI alias. The match is a case-insensitive substring check
// against googleGeminiProviderAliases.
func IsGoogleGeminiProvider(provider string) bool {
	p := strings.ToLower(provider)
	for _, alias := range googleGeminiProviderAliases {
		if strings.Contains(p, alias) {
			return true
		}
	}
	return false
}

// IsProxyLike reports whether the provider uses AIR's proxy forwarding path:
// OpenAI-compatible request forwarding, remote /health model discovery, and
// proxy-chain fallback semantics.
func (p ProviderType) IsProxyLike() bool {
	return p == ProviderTypeProxy || p == ProviderTypeAIR
}

func normalizeProviderType(raw string) ProviderType {
	value := strings.ToLower(strings.TrimSpace(raw))
	switch value {
	case "comet-api", "comet_api":
		return ProviderTypeCometAPI
	case "aar", "auto-ai-router", "auto_ai_router":
		return ProviderTypeAIR
	case "pro-man", "pro_man":
		return ProviderTypeProMan
	default:
		if IsVLLMProviderName(value) {
			return ProviderTypeVLLM
		}
		return ProviderType(value)
	}
}

// VLLMLiteLLMProvider is LiteLLM's name for the vLLM provider: custom_llm_provider
// "hosted_vllm" and the "hosted_vllm/<model>" model prefix.
const VLLMLiteLLMProvider = "hosted_vllm"

// vllmProviderNames are the spellings of the vLLM provider accepted in configuration and
// in a LiteLLM database, and the prefixes that may precede a model id.
var vllmProviderNames = []string{"vllm", VLLMLiteLLMProvider, "hosted-vllm"}

// IsVLLMProviderName reports whether name is a spelling of the vLLM provider
// (case-insensitive).
func IsVLLMProviderName(name string) bool {
	name = strings.ToLower(strings.TrimSpace(name))
	return slices.Contains(vllmProviderNames, name)
}

// TrimVLLMProviderPrefix removes the LiteLLM provider prefix ("hosted_vllm/model") that
// the upstream vLLM server does not know. Only the vLLM prefixes are touched: other
// slashes are part of real model ids (for example "Qwen/Qwen3-8B").
func TrimVLLMProviderPrefix(model string) string {
	for _, name := range vllmProviderNames {
		if rest, ok := strings.CutPrefix(model, name+"/"); ok {
			return rest
		}
	}
	return model
}

// LiteLLMProviderPrefix maps a provider type to the prefix LiteLLM puts in front of the model id
// ("vertex_ai/gemini-2.0-flash", "bedrock/anthropic.claude-…"), which a database row may carry as its real model name.
var LiteLLMProviderPrefix = map[ProviderType]string{
	ProviderTypeOpenAI:    "openai",
	ProviderTypeVertexAI:  "vertex_ai",
	ProviderTypeGemini:    "gemini",
	ProviderTypeAnthropic: "anthropic",
	ProviderTypeCometAPI:  "cometapi",
	ProviderTypeProMan:    "proman",
	ProviderTypeBedrock:   "bedrock",
	ProviderTypeProxy:     "openai",
	ProviderTypeAIR:       "openai",
	ProviderTypeVLLM:      VLLMLiteLLMProvider,
}

// TrimProviderPrefix removes the prefix LiteLLM's own spelling of the provider puts in front of a model id, for the
// providers whose converters build the request from the bare model: a Vertex converter asks aiplatform for
// project/location/publisher/model, and a Bedrock one for the model id alone, so "vertex_ai/gemini-3" would name a
// model the provider does not have. Only a prefix this type owns is removed, so "Qwen/Qwen3-8B" stays as it is.
func TrimProviderPrefix(providerType ProviderType, model string) string {
	if prefix, ok := LiteLLMProviderPrefix[providerType]; ok && prefix != "" {
		if rest, cut := strings.CutPrefix(model, prefix+"/"); cut {
			return rest
		}
	}
	return model
}

// ModelRPMConfig represents RPM and TPM limits for a specific model
type ModelRPMConfig struct {
	Name       string `yaml:"name"`
	Model      string `yaml:"model,omitempty"` // Real model name sent to provider (alias for Name if different)
	RPM        int    `yaml:"rpm"`
	TPM        int    `yaml:"tpm"`
	Weight     int    `yaml:"weight"`               // Weighted round-robin weight (0 = use credential default / 1)
	Credential string `yaml:"credential,omitempty"` // If set, model is only available for this credential

	// Priority overrides the serving credential's primary-selection priority
	// group for this (model, credential) pair, the same way Weight overrides
	// its weight: lower groups are selected first, so e.g. a credential in
	// group 50 moves to group 20 for this model. 0 is a real group (the
	// default group every credential without an explicit priority shares), so
	// a pointer keeps "unset" (inherit the credential's own priority) distinct
	// from an explicit 0. Ignored for proxy/AIR credentials, whose per-model
	// tier is learned from the upstream's /health (Design B), and for
	// is_fallback credentials, which are always tried last.
	Priority *int `yaml:"priority,omitempty"`

	// ServiceTier is a top-level service_tier sent to an OpenAI-compatible Chat
	// Completions or Responses upstream for this model and credential only.
	ServiceTier string `yaml:"service_tier,omitempty"`

	// ResponseHeaderTimeout overrides, for this model only, both the serving
	// credential's response_header_timeout and the server-level default. The
	// resolution order is model -> credential -> server. Unset (0) inherits
	// the credential's own value (which in turn inherits the server default);
	// DurationOptOut (-1s) opts this model out even when the credential or the
	// server default is positive, and any other negative value is rejected at
	// startup. Accepts a Go duration ("2.5s", "900ms") or a bare number of
	// seconds ("2.5", "8") -- fractional values are supported on purpose:
	// 2.5s is a meaningful budget for a provider whose headers arrive only
	// with the first token.
	//
	// Like the credential-level field it only applies to attempts actually
	// sent upstream with "stream": true (see Proxy.attemptClient).
	ResponseHeaderTimeout time.Duration `yaml:"response_header_timeout,omitempty"`

	// AttemptTimeoutBan overrides how long the serving credential is banned
	// for this model after a response_header_timeout miss (the attempt never
	// got response headers within the budget). Zero/omitted inherits the
	// credential's own value and then the built-in 30s default. A positive
	// value replaces that ban duration; DurationOptOut (-1s) disables the
	// LOCAL ban for this model -- the attempt is still retried on the next
	// credential, but this one stays in rotation; any other negative value is
	// rejected at startup. When ban decisions are external (account_events /
	// banDecisionsExternal), this value is only the retry-after hint sent to
	// the health worker, whose error_code_rules remain authoritative and can
	// still ban on the attempt_timeout/408 signal. Accepts a Go duration
	// ("90s", "1.5m") or a bare number of seconds ("45").
	AttemptTimeoutBan time.Duration `yaml:"attempt_timeout_ban,omitempty"`

	// FirstTokenTimeout bounds how long a streaming attempt may go without
	// producing its first generated token (time-to-first-token) before the
	// attempt is abandoned and retried on the next credential. Unlike
	// ResponseHeaderTimeout, which only bounds the wait for response headers,
	// this catches a provider that sends headers promptly and then stalls
	// before the first token -- the failure mode that otherwise reaches the
	// client as a multi-second (or >10s) response. The resolution order is
	// model -> credential -> server; unset (0) inherits the next level, and
	// DurationOptOut (-1s) opts this model out even when the credential or
	// server default is positive; any other negative value is rejected at
	// startup, as is a positive value whose sum with ResponseHeaderTimeout
	// exceeds request_timeout (both run sequentially in one attempt). Only
	// enforced for attempts that produce a streaming response (the router
	// sends non-streaming chat requests upstream as streams to measure TTFT,
	// see force_stream_for_ttft); a miss is retried with the next credential
	// and banned for this model like a response_header_timeout miss. Not
	// enforced on Bedrock credentials, the loop-gate restart path, or the
	// native Responses WebSocket transport. Accepts a Go duration ("5s") or a
	// bare number of seconds ("5").
	FirstTokenTimeout time.Duration `yaml:"first_token_timeout,omitempty"`

	// DrainUpstreamOnAbort keeps reading the upstream response after the client
	// disconnects, instead of dropping the connection with the client's context,
	// so the provider's real usage chunk still lands and the spend log records
	// what the provider billed. A provider does not stop generating when AIR's
	// client goes away: a 499 that AIR logs as zero tokens (or as a prompt-side
	// estimate) is money the provider charges and AIR never bills.
	//
	// The resolution order is model -> credential -> server, like
	// ResponseHeaderTimeout. Unset inherits the credential's value, which in
	// turn inherits the server default; an explicit false needs DrainUpstreamOnAbortSet.
	DrainUpstreamOnAbort    bool `yaml:"drain_upstream_on_abort,omitempty"`
	DrainUpstreamOnAbortSet bool `yaml:"-"`

	// DrainTimeout bounds how long the drain above may keep reading the
	// upstream after the client disconnects (the built-in default is
	// StreamDrainTimeout, 60s). A provider that keeps generating for minutes
	// after its client leaves needs a budget longer than the generation tail,
	// or the drain gives up before the usage chunk arrives and the request is
	// billed from a local estimate again. The resolution order is
	// model -> credential -> server; unset (0) inherits the next level.
	// A negative value is rejected at startup.
	DrainTimeout time.Duration `yaml:"drain_timeout,omitempty"`

	// CommitDeadline bounds the wall-clock time from request arrival to the
	// first generated token, summed across every retry attempt -- unlike
	// FirstTokenTimeout, which is a per-attempt budget and therefore does not
	// bound a request that cascades over several slow credentials. It is the
	// commitment half of this model's latency SLA: a request cannot reach its
	// first token later than this no matter how many attempts it took, so the
	// client-visible ttft is bounded end to end. Unset (0) disables the whole
	// mechanism for this model (the server default may still apply); a
	// positive value must be <= request_timeout. A miss is retried on the next
	// credential and banned like an attempt_timeout, but only while the budget
	// can still fit another attempt: see AttemptReserve. When the budget is
	// exhausted and every attempt still stalled, the request is reported as a
	// timeout -- the router never fabricates an empty success. Accepts a Go
	// duration ("1.2s") or bare seconds ("1.2").
	CommitDeadline time.Duration `yaml:"commit_deadline,omitempty"`

	// AttemptReserve is the minimum budget that must remain before another
	// retry attempt is started. It keeps a miss from burning the last of the
	// commit budget on an attempt that is already guaranteed to answer past
	// the deadline. With CommitDeadline T and elapsed e, a retry starts only
	// while T-e >= AttemptReserve; the attempt itself is then capped at
	// T-e-AttemptReserve (never below a 1ms floor). Unset (0) reserves nothing
	// and every retry is capped at the bare remaining budget. Only meaningful
	// together with CommitDeadline. Accepts a duration ("2s") or seconds.
	AttemptReserve time.Duration `yaml:"attempt_reserve,omitempty"`

	// PassthroughResponses controls whether Responses API requests for this model
	// are forwarded as-is to the provider's native /v1/responses endpoint instead
	// of being converted to Chat Completions format.
	// nil (omitted in config) = auto-detect: true for codex models, false otherwise.
	// Explicit true/false overrides the auto-detection.
	PassthroughResponses *bool `yaml:"passthrough_responses,omitempty"`
	WebSocketResponses   bool  `yaml:"websocket_responses,omitempty"`

	// Realtime marks the model as served over a long-lived WebSocket session
	// on GET /v1/realtime. The value names the provider's native realtime
	// protocol (RealtimeProtocolQwen / RealtimeProtocolGemini); empty means
	// the model is not a realtime model and must not be opened on
	// /v1/realtime, while a realtime model is refused on the HTTP endpoints
	// with a 400.
	//
	// A realtime session is not a request/response exchange: it carries audio
	// in both directions for minutes, so the router bills it by usage
	// deltas instead of one spend row per request (see internal/proxy/realtime.go).
	Realtime string `yaml:"realtime,omitempty"`

	// MaxSessionDuration caps one realtime session (default
	// DefaultRealtimeMaxSessionDuration). The session is closed with a
	// clear reason when the limit is reached.
	MaxSessionDuration time.Duration `yaml:"max_session_duration,omitempty"`

	// PassthroughMessages controls whether /v1/messages requests for this model are
	// forwarded as-is to an Anthropic-wire-compatible provider's native /v1/messages
	// endpoint instead of the Messages->Chat->Messages round trip.
	// nil (omitted in config) = provider default: true for ProviderTypeAnthropic, and
	// for a plain ProviderTypeCometAPI credential (neither openai_proto nor
	// google_proto set); false otherwise.
	// Explicit true/false overrides the default, except that Bedrock, Vertex AI and
	// Gemini credentials never pass through.
	PassthroughMessages *bool `yaml:"passthrough_messages,omitempty"`

	// ReasoningEffortMap rewrites the client's reasoning effort (chat
	// reasoning_effort, chat_template_kwargs.reasoning_effort, Responses
	// reasoning.effort) into a value this model accepts. nil = sent as is.
	ReasoningEffortMap *ReasoningEffortMap `yaml:"reasoning_effort_map,omitempty"`

	// MessagesReasoning is supplied by the account catalog for this route.
	MessagesReasoning *MessagesReasoning `yaml:"-"`

	// ResponsesOnly marks a model whose upstream only accepts OpenAI's native
	// /v1/responses endpoint and rejects /v1/chat/completions outright (some
	// OpenAI reasoning-tier deployments are Responses-API-exclusive). When
	// true, a client request to /v1/chat/completions for this model is
	// converted to a Responses API request, sent to the provider's
	// /v1/responses, and the Responses API response/stream is converted back
	// to Chat Completions shape before reaching the client -- the mirror
	// image of PassthroughResponses/the existing Responses->Chat conversion,
	// in the opposite direction. Default false: nil/omitted means the model
	// is called via /v1/chat/completions as normal.
	//
	// Coverage: only /v1/chat/completions and /v1/responses are handled. A
	// client calling this model via /v1/messages still gets converted to
	// /v1/chat/completions and sent to the (Responses-API-exclusive)
	// upstream, which will reject it -- there is no Messages<->Responses
	// path for this flag.
	ResponsesOnly bool `yaml:"responses_only,omitempty"`

	// SupportsVision declares whether the model accepts image inputs. nil = unknown:
	// images are forwarded as-is. false = image inputs are handled by the top-level
	// vision_fallback policy (reject / strip / describe) before the upstream call.
	// From the database it is read from LiteLLM's model_info.supports_vision.
	SupportsVision *bool `yaml:"supports_vision,omitempty"`

	// SupportsAudioInput, SupportsVideoClient and SupportsVideoServer are
	// per (model, credential) media capabilities. nil = unknown: requests are
	// routed to the credential as before. false = the credential is excluded
	// from routing for a request that needs that capability (audio input,
	// client-mode video via video_read/input_video_reference, server-mode video
	// via video_read execution: server). true = the credential accepts it; the
	// other credentials of the same alias are unaffected, so an alias can keep
	// one audio-capable route beside a text-only one. From the database the
	// values come from the catalog's air_supports_audio_input /
	// air_supports_video_client / air_supports_video_server keys in
	// LiteLLM_ProxyModelTable.litellm_params.
	SupportsAudioInput  *bool `yaml:"supports_audio_input,omitempty"`
	SupportsVideoClient *bool `yaml:"supports_video_client,omitempty"`
	SupportsVideoServer *bool `yaml:"supports_video_server,omitempty"`

	// LoopGate overrides the loop_gate settings for this model (on its
	// credential, or on every credential when the entry has none). Wins over
	// the credential's loop_gate block.
	LoopGate *LoopGateOverride `yaml:"loop_gate,omitempty"`

	// DefaultParams are request-body defaults applied to a vLLM deployment when the
	// client did not send the same key (LiteLLM deployment litellm_params such as
	// chat_template_kwargs, temperature, top_k). Populated only by the database
	// loader and never accepted from YAML.
	DefaultParams map[string]any `yaml:"-"`
}

// UnmarshalYAML implements custom unmarshaling for ModelRPMConfig with env variable support.
func (m *ModelRPMConfig) UnmarshalYAML(value *yaml.Node) error {
	type tempConfig struct {
		Name                  string              `yaml:"name"`
		Model                 string              `yaml:"model,omitempty"`
		RPM                   string              `yaml:"rpm"`
		TPM                   string              `yaml:"tpm"`
		Weight                string              `yaml:"weight"`
		Priority              string              `yaml:"priority,omitempty"`
		Credential            string              `yaml:"credential,omitempty"`
		ServiceTier           string              `yaml:"service_tier,omitempty"`
		ResponseHeaderTimeout string              `yaml:"response_header_timeout,omitempty"`
		AttemptTimeoutBan     string              `yaml:"attempt_timeout_ban,omitempty"`
		FirstTokenTimeout     string              `yaml:"first_token_timeout,omitempty"`
		DrainUpstreamOnAbort  string              `yaml:"drain_upstream_on_abort,omitempty"`
		DrainTimeout          string              `yaml:"drain_timeout,omitempty"`
		CommitDeadline        string              `yaml:"commit_deadline,omitempty"`
		AttemptReserve        string              `yaml:"attempt_reserve,omitempty"`
		PassthroughResponses  string              `yaml:"passthrough_responses,omitempty"`
		WebSocketResponses    string              `yaml:"websocket_responses,omitempty"`
		Realtime              string              `yaml:"realtime,omitempty"`
		MaxSessionDuration    string              `yaml:"max_session_duration,omitempty"`
		PassthroughMessages   string              `yaml:"passthrough_messages,omitempty"`
		ResponsesOnly         string              `yaml:"responses_only,omitempty"`
		ReasoningEffortMap    *ReasoningEffortMap `yaml:"reasoning_effort_map,omitempty"`
		SupportsVision        string              `yaml:"supports_vision,omitempty"`
		SupportsAudioInput    string              `yaml:"supports_audio_input,omitempty"`
		SupportsVideoClient   string              `yaml:"supports_video_client,omitempty"`
		SupportsVideoServer   string              `yaml:"supports_video_server,omitempty"`
		LoopGate              *LoopGateOverride   `yaml:"loop_gate,omitempty"`
	}

	var temp tempConfig
	if err := value.Decode(&temp); err != nil {
		return err
	}

	m.Name = resolveEnvString(temp.Name)
	m.Model = resolveEnvString(temp.Model)
	m.Credential = resolveEnvString(temp.Credential)
	m.ServiceTier = resolveEnvString(temp.ServiceTier)
	m.LoopGate = temp.LoopGate
	m.ReasoningEffortMap = nil
	if !temp.ReasoningEffortMap.IsEmpty() {
		m.ReasoningEffortMap = temp.ReasoningEffortMap
	}

	var err error
	if m.WebSocketResponses, err = parseField(temp.WebSocketResponses, false, strconv.ParseBool, "websocket_responses"); err != nil {
		return err
	}
	m.Realtime = strings.ToLower(strings.TrimSpace(resolveEnvString(temp.Realtime)))
	switch m.Realtime {
	case "", RealtimeProtocolQwen, RealtimeProtocolGemini:
	default:
		return fmt.Errorf("unknown realtime protocol %q for model '%s' (want %q or %q)",
			m.Realtime, m.Name, RealtimeProtocolQwen, RealtimeProtocolGemini)
	}
	if m.MaxSessionDuration, err = parseField(temp.MaxSessionDuration, time.Duration(0), time.ParseDuration, "max_session_duration for model '"+m.Name+"'"); err != nil {
		return err
	}
	if m.MaxSessionDuration < 0 {
		return fmt.Errorf("max_session_duration for model '%s' must not be negative", m.Name)
	}
	if m.ResponsesOnly, err = parseField(temp.ResponsesOnly, false, strconv.ParseBool, "responses_only for model '"+m.Name+"'"); err != nil {
		return err
	}
	if m.RPM, err = parseField(temp.RPM, 0, strconv.Atoi, "rpm for model '"+m.Name+"'"); err != nil {
		return err
	}
	if m.TPM, err = parseField(temp.TPM, 0, strconv.Atoi, "tpm for model '"+m.Name+"'"); err != nil {
		return err
	}
	if m.Weight, err = parseField(temp.Weight, 0, strconv.Atoi, "weight for model '"+m.Name+"'"); err != nil {
		return err
	}
	// Priority is optional and 0 is a real group, so presence has to survive parsing:
	// parseField would turn an unset field into 0, which would silently make every
	// model override its credential's tier to the default group.
	m.Priority = nil
	if rawPriority := resolveEnvString(temp.Priority); rawPriority != "" {
		priority, err := strconv.Atoi(rawPriority)
		if err != nil {
			return fmt.Errorf("invalid priority for model '%s': %w", m.Name, err)
		}
		m.Priority = &priority
	}
	if m.ResponseHeaderTimeout, err = parseField(temp.ResponseHeaderTimeout, 0, parseDurationOrSeconds, "response_header_timeout for model '"+m.Name+"'"); err != nil {
		return err
	}
	if m.AttemptTimeoutBan, err = parseField(temp.AttemptTimeoutBan, 0, parseDurationOrSeconds, "attempt_timeout_ban for model '"+m.Name+"'"); err != nil {
		return err
	}
	if m.FirstTokenTimeout, err = parseField(temp.FirstTokenTimeout, 0, parseDurationOrSeconds, "first_token_timeout for model '"+m.Name+"'"); err != nil {
		return err
	}
	// A bool cannot express "unset" on its own, so the Set flag records whether
	// the model spelled the field out at all; the resolution order needs that to
	// tell "inherit" from an explicit false.
	if m.DrainUpstreamOnAbort, err = parseField(temp.DrainUpstreamOnAbort, false, strconv.ParseBool, "drain_upstream_on_abort for model '"+m.Name+"'"); err != nil {
		return err
	}
	m.DrainUpstreamOnAbortSet = resolveEnvString(temp.DrainUpstreamOnAbort) != ""
	if m.DrainTimeout, err = parseField(temp.DrainTimeout, 0, parseDurationOrSeconds, "drain_timeout for model '"+m.Name+"'"); err != nil {
		return err
	}
	if m.CommitDeadline, err = parseField(temp.CommitDeadline, 0, parseDurationOrSeconds, "commit_deadline for model '"+m.Name+"'"); err != nil {
		return err
	}
	if m.AttemptReserve, err = parseField(temp.AttemptReserve, 0, parseDurationOrSeconds, "attempt_reserve for model '"+m.Name+"'"); err != nil {
		return err
	}

	if m.PassthroughResponses, err = parseOptionalBool(temp.PassthroughResponses, "passthrough_responses for model '"+m.Name+"'"); err != nil {
		return err
	}
	if m.PassthroughMessages, err = parseOptionalBool(temp.PassthroughMessages, "passthrough_messages for model '"+m.Name+"'"); err != nil {
		return err
	}
	if m.SupportsVision, err = parseOptionalBool(temp.SupportsVision, "supports_vision for model '"+m.Name+"'"); err != nil {
		return err
	}
	if m.SupportsAudioInput, err = parseOptionalBool(temp.SupportsAudioInput, "supports_audio_input for model '"+m.Name+"'"); err != nil {
		return err
	}
	if m.SupportsVideoClient, err = parseOptionalBool(temp.SupportsVideoClient, "supports_video_client for model '"+m.Name+"'"); err != nil {
		return err
	}
	if m.SupportsVideoServer, err = parseOptionalBool(temp.SupportsVideoServer, "supports_video_server for model '"+m.Name+"'"); err != nil {
		return err
	}

	return nil
}

type Config struct {
	Server               ServerConfig               `yaml:"server"`
	Fail2Ban             Fail2BanConfig             `yaml:"fail2ban,omitempty"`
	Retry                RetryConfig                `yaml:"retry,omitempty"`
	Credentials          []CredentialConfig         `yaml:"credentials"`
	Monitoring           MonitoringConfig           `yaml:"monitoring"`
	Models               []ModelRPMConfig           `yaml:"models,omitempty"`
	ModelAlias           map[string]string          `yaml:"model_alias,omitempty"`
	ClientModelIDs       []string                   `yaml:"client_model_ids,omitempty"`
	PublicModelAlias     map[string]string          `yaml:"public_model_alias,omitempty"`
	AcceptedModelAlias   map[string]string          `yaml:"accepted_model_alias,omitempty"`
	OrganizationPolicies []OrganizationPolicyConfig `yaml:"organization_policies,omitempty"`
	LiteLLMDB            LiteLLMDBConfig            `yaml:"litellm_db,omitempty"`
	Redis                RedisConfig                `yaml:"redis,omitempty"`
	// AccountEvents configures publishing outcome events to the health
	// worker's Kafka topic (brokers/SASL/TLS come from the kafka section);
	// with it enabled the router reads the worker's bans from Redis for
	// the ban reader (see internal/banreader).
	AccountEvents  AccountEventsConfig  `yaml:"account_events,omitempty"`
	OTEL           OTELConfig           `yaml:"otel,omitempty"`
	Kafka          KafkaConfig          `yaml:"kafka,omitempty"`
	Video          VideoConfig          `yaml:"video,omitempty"`
	YandexSearch   YandexSearchConfig   `yaml:"yandex_search,omitempty"`
	VisionFallback VisionFallbackConfig `yaml:"vision_fallback,omitempty"`
	ImageDownload  ImageDownloadConfig  `yaml:"image_download,omitempty"`
	LoopGate       LoopGateConfig       `yaml:"loop_gate,omitempty"`
	Moderation     ModerationConfig     `yaml:"moderation,omitempty"`
	// ProviderMessages lists the provider messages the router may relay to a
	// client: the provider's own words, and the router's answer to them.
	// Without it the router relays the ones it ships with.
	ProviderMessages ProviderMessagesConfig `yaml:"provider_messages,omitempty"`
	// ModelTemplates stores x-model-templates entries as raw interface{} so that
	// both single-model mappings and lists of models can be defined as YAML anchors
	// without type errors. The actual model data is extracted via anchor expansion.
	ModelTemplates map[string]interface{} `yaml:"x-model-templates,omitempty"`
}

// UnmarshalYAML implements custom unmarshaling for Config with YAML anchor/alias support.
// This allows using YAML anchors (&) and aliases (*) for x-model-templates.
func (c *Config) UnmarshalYAML(value *yaml.Node) error {
	// First, resolve all aliases in the YAML document
	resolvedData, err := resolveYAMLAliases(value)
	if err != nil {
		return fmt.Errorf("failed to resolve YAML aliases: %w", err)
	}

	// Then unmarshal the resolved data into Config
	type RawConfig struct {
		Server               ServerConfig               `yaml:"server"`
		Fail2Ban             Fail2BanConfig             `yaml:"fail2ban,omitempty"`
		Retry                RetryConfig                `yaml:"retry,omitempty"`
		Credentials          []CredentialConfig         `yaml:"credentials"`
		Monitoring           MonitoringConfig           `yaml:"monitoring"`
		Models               []ModelRPMConfig           `yaml:"models,omitempty"`
		ModelAlias           map[string]string          `yaml:"model_alias,omitempty"`
		ClientModelIDs       []string                   `yaml:"client_model_ids,omitempty"`
		PublicModelAlias     map[string]string          `yaml:"public_model_alias,omitempty"`
		AcceptedModelAlias   map[string]string          `yaml:"accepted_model_alias,omitempty"`
		OrganizationPolicies []OrganizationPolicyConfig `yaml:"organization_policies,omitempty"`
		LiteLLMDB            LiteLLMDBConfig            `yaml:"litellm_db,omitempty"`
		Redis                RedisConfig                `yaml:"redis,omitempty"`
		AccountEvents        AccountEventsConfig        `yaml:"account_events,omitempty"`
		OTEL                 OTELConfig                 `yaml:"otel,omitempty"`
		Kafka                KafkaConfig                `yaml:"kafka,omitempty"`
		Video                VideoConfig                `yaml:"video,omitempty"`
		YandexSearch         YandexSearchConfig         `yaml:"yandex_search,omitempty"`
		VisionFallback       VisionFallbackConfig       `yaml:"vision_fallback,omitempty"`
		ImageDownload        ImageDownloadConfig        `yaml:"image_download,omitempty"`
		LoopGate             LoopGateConfig             `yaml:"loop_gate,omitempty"`
		Moderation           ModerationConfig           `yaml:"moderation,omitempty"`
		ProviderMessages     ProviderMessagesConfig     `yaml:"provider_messages,omitempty"`
		ModelTemplates       map[string]interface{}     `yaml:"x-model-templates,omitempty"`
	}

	var raw RawConfig
	if err := yaml.Unmarshal(resolvedData, &raw); err != nil {
		return fmt.Errorf("failed to unmarshal config: %w", err)
	}

	// Copy values to actual config
	c.Server = raw.Server
	c.Fail2Ban = raw.Fail2Ban
	c.Retry = raw.Retry
	c.Credentials = raw.Credentials
	c.Monitoring = raw.Monitoring
	c.Models = raw.Models
	c.ModelAlias = raw.ModelAlias
	c.ClientModelIDs = raw.ClientModelIDs
	c.PublicModelAlias = raw.PublicModelAlias
	c.AcceptedModelAlias = raw.AcceptedModelAlias
	c.OrganizationPolicies = raw.OrganizationPolicies
	c.LiteLLMDB = raw.LiteLLMDB
	c.Redis = raw.Redis
	c.AccountEvents = raw.AccountEvents
	c.OTEL = raw.OTEL
	c.Kafka = raw.Kafka
	c.Video = raw.Video
	c.YandexSearch = raw.YandexSearch
	c.VisionFallback = raw.VisionFallback
	c.ImageDownload = raw.ImageDownload
	c.LoopGate = raw.LoopGate
	c.Moderation = raw.Moderation
	c.ProviderMessages = raw.ProviderMessages
	c.ModelTemplates = raw.ModelTemplates

	return nil
}

// resolveYAMLAliases takes raw YAML data, parses it, resolves aliases, and returns the resolved YAML.
func resolveYAMLAliases(node *yaml.Node) ([]byte, error) {
	// Collect all anchors from the document
	anchors := make(map[string]*yaml.Node)
	collectAnchors(node, anchors)

	// Replace aliases with their anchor values
	resolveAliasesInNode(node, anchors)

	// Flatten nested sequences that result from list-anchor expansion.
	// e.g. "- *list-anchor" in a sequence becomes a nested sequence after alias
	// resolution; flattenSequences collapses those into the parent sequence so
	// that model lists behave as expected.
	flattenSequences(node)

	// Marshal back to YAML
	return yaml.Marshal(node)
}

// collectAnchors collects all anchor definitions from the YAML node tree
func collectAnchors(node *yaml.Node, anchors map[string]*yaml.Node) {
	if node == nil {
		return
	}

	// If this node has an anchor, store it
	if node.Anchor != "" {
		anchors[node.Anchor] = node
	}

	for _, child := range node.Content {
		collectAnchors(child, anchors)
	}
}

// flattenSequences collapses nested sequences that arise when a list anchor is
// used as an item inside another sequence:
//
//	models:
//	  - *my-model-list   # after alias resolution this becomes a nested sequence
//	  - name: other      # ordinary mapping item
//
// After flattening the nested sequence items are promoted to the parent level,
// so the result is a flat list of model mappings.
func flattenSequences(root *yaml.Node) {
	if root == nil {
		return
	}
	queue := make([]*yaml.Node, 0, 16)
	queue = append(queue, root)
	for len(queue) > 0 {
		node := queue[0]
		queue = queue[1:]
		if node.Kind == yaml.SequenceNode {
			flat := make([]*yaml.Node, 0, len(node.Content))
			for _, child := range node.Content {
				if child.Kind == yaml.SequenceNode {
					flat = append(flat, child.Content...)
				} else {
					flat = append(flat, child)
				}
			}
			node.Content = flat
		}
		queue = append(queue, node.Content...)
	}
}

// resolveAliasesInNode replaces alias nodes with their anchor values
func resolveAliasesInNode(node *yaml.Node, anchors map[string]*yaml.Node) {
	if node == nil {
		return
	}

	if node.Kind == yaml.AliasNode {
		// Replace the alias with the anchor's value
		if anchor, ok := anchors[node.Value]; ok {
			// Copy all fields from anchor to this node
			node.Kind = anchor.Kind
			node.Style = anchor.Style
			node.Tag = anchor.Tag
			node.Value = anchor.Value
			node.Anchor = anchor.Anchor
			node.Content = anchor.Content
			node.HeadComment = anchor.HeadComment
			node.LineComment = anchor.LineComment
		}
		return
	}

	for _, child := range node.Content {
		resolveAliasesInNode(child, anchors)
	}
}

// DeepSeekToolsConfig holds the settings of the router-run DeepSeek
// Search/Fetch adapter.
//
// DeepSeek's flash model cannot run the built-in web_search/web_fetch tools
// itself, so the router runs them: it calls DeepSeek's own
// /v1/tools/search and /v1/tools/fetch endpoints with the credential's key
// and bills the calls separately from the model's tokens.
type DeepSeekToolsConfig struct {
	// Enabled turns the adapter on. Unset means on: the adapter only ever
	// engages for a DeepSeek credential that was asked for one of the
	// built-in tools, so it costs nothing on every other request. False is
	// the kill-switch -- for a provider outage or a runaway cost.
	Enabled *bool `yaml:"enabled"`
	// RequestTimeout bounds one Search or Fetch call (default: 30s).
	RequestTimeout time.Duration `yaml:"request_timeout"`
	// SearchQPS is the per-account Search limit (default: 100, the
	// provider's own limit). The limit is per DeepSeek account, shared by
	// the account's keys and platforms.
	SearchQPS int `yaml:"search_qps"`
	// FetchQPS is the per-account Fetch limit (default: 25, the provider's
	// own limit).
	FetchQPS int `yaml:"fetch_qps"`
	// MaxSteps bounds the router-run tool loop (default: 8): the model may
	// call the tools this many times before the router stops and returns
	// the last answer.
	MaxSteps int `yaml:"max_steps"`
	// MaxRetries is how many times a Search or Fetch call is retried after
	// a 429 or a 5xx (default: 2). Other 4xx answers are not retried.
	MaxRetries int `yaml:"max_retries"`
}

// UnmarshalYAML implements custom unmarshaling for DeepSeekToolsConfig with
// env variable support.
func (d *DeepSeekToolsConfig) UnmarshalYAML(value *yaml.Node) error {
	type temp struct {
		Enabled        string `yaml:"enabled"`
		RequestTimeout string `yaml:"request_timeout"`
		SearchQPS      string `yaml:"search_qps"`
		FetchQPS       string `yaml:"fetch_qps"`
		MaxSteps       string `yaml:"max_steps"`
		MaxRetries     string `yaml:"max_retries"`
	}
	var t temp
	if err := value.Decode(&t); err != nil {
		return err
	}
	var err error
	if d.Enabled, err = parseOptionalBool(t.Enabled, "deepseek_tools.enabled"); err != nil {
		return err
	}
	if d.RequestTimeout, err = parseField(t.RequestTimeout, DefaultDeepSeekToolsRequestTimeout, time.ParseDuration, "deepseek_tools.request_timeout"); err != nil {
		return err
	}
	if d.SearchQPS, err = parseField(t.SearchQPS, DefaultDeepSeekSearchQPS, strconv.Atoi, "deepseek_tools.search_qps"); err != nil {
		return err
	}
	if d.FetchQPS, err = parseField(t.FetchQPS, DefaultDeepSeekFetchQPS, strconv.Atoi, "deepseek_tools.fetch_qps"); err != nil {
		return err
	}
	if d.MaxSteps, err = parseField(t.MaxSteps, DefaultDeepSeekToolsMaxSteps, strconv.Atoi, "deepseek_tools.max_steps"); err != nil {
		return err
	}
	if d.MaxRetries, err = parseField(t.MaxRetries, DefaultDeepSeekToolsMaxRetries, strconv.Atoi, "deepseek_tools.max_retries"); err != nil {
		return err
	}
	return nil
}

// MoonshotToolsConfig holds the settings of the router-run Moonshot
// Search/Search Pro/Fetch adapter.
//
// The built-in $web_search was switched off on 2026-10-20; its replacement is
// Moonshot's own REST APIs, which a model cannot reach by itself. So the
// router runs them: it calls /v1/tools/search, /v1/tools/search_pro and
// /v1/tools/fetch with the credential's key and bills the calls separately
// from the model's tokens.
type MoonshotToolsConfig struct {
	// Enabled turns the adapter on. Unset means on: the adapter only ever
	// engages for a Moonshot credential that was asked for one of the
	// built-in tools, so it costs nothing on every other request. False is
	// the kill-switch -- for a provider outage or a runaway cost.
	Enabled *bool `yaml:"enabled"`
	// RequestTimeout bounds one Search, Search Pro or Fetch call
	// (default: 30s).
	RequestTimeout time.Duration `yaml:"request_timeout"`
	// SearchQPS is the per-account Basic search limit (default: 100).
	SearchQPS int `yaml:"search_qps"`
	// SearchProQPS is the per-account Pro search limit (default: 100).
	SearchProQPS int `yaml:"search_pro_qps"`
	// FetchQPS is the per-account Fetch limit (default: 25).
	FetchQPS int `yaml:"fetch_qps"`
	// MaxSteps bounds the router-run tool loop (default: 8): the model may
	// call the tools this many times before the router stops and returns
	// the last answer.
	MaxSteps int `yaml:"max_steps"`
	// MaxRetries is how many times a call is retried after a 429 or a 5xx
	// (default: 2). Other 4xx answers are not retried.
	MaxRetries int `yaml:"max_retries"`
}

// UnmarshalYAML implements custom unmarshaling for MoonshotToolsConfig with
// env variable support.
func (m *MoonshotToolsConfig) UnmarshalYAML(value *yaml.Node) error {
	type temp struct {
		Enabled        string `yaml:"enabled"`
		RequestTimeout string `yaml:"request_timeout"`
		SearchQPS      string `yaml:"search_qps"`
		SearchProQPS   string `yaml:"search_pro_qps"`
		FetchQPS       string `yaml:"fetch_qps"`
		MaxSteps       string `yaml:"max_steps"`
		MaxRetries     string `yaml:"max_retries"`
	}
	var t temp
	if err := value.Decode(&t); err != nil {
		return err
	}
	var err error
	if m.Enabled, err = parseOptionalBool(t.Enabled, "moonshot_tools.enabled"); err != nil {
		return err
	}
	if m.RequestTimeout, err = parseField(t.RequestTimeout, DefaultMoonshotToolsRequestTimeout, time.ParseDuration, "moonshot_tools.request_timeout"); err != nil {
		return err
	}
	if m.SearchQPS, err = parseField(t.SearchQPS, DefaultMoonshotSearchQPS, strconv.Atoi, "moonshot_tools.search_qps"); err != nil {
		return err
	}
	if m.SearchProQPS, err = parseField(t.SearchProQPS, DefaultMoonshotSearchProQPS, strconv.Atoi, "moonshot_tools.search_pro_qps"); err != nil {
		return err
	}
	if m.FetchQPS, err = parseField(t.FetchQPS, DefaultMoonshotFetchQPS, strconv.Atoi, "moonshot_tools.fetch_qps"); err != nil {
		return err
	}
	if m.MaxSteps, err = parseField(t.MaxSteps, DefaultMoonshotToolsMaxSteps, strconv.Atoi, "moonshot_tools.max_steps"); err != nil {
		return err
	}
	if m.MaxRetries, err = parseField(t.MaxRetries, DefaultMoonshotToolsMaxRetries, strconv.Atoi, "moonshot_tools.max_retries"); err != nil {
		return err
	}
	return nil
}

// DefaultDeepSeekToolsRequestTimeout is the default timeout of one
// Search/Fetch call.
const DefaultDeepSeekToolsRequestTimeout = 30 * time.Second

// DefaultDeepSeekToolsMaxSteps is the default bound of the router-run tool
// loop.
const DefaultDeepSeekToolsMaxSteps = 8

// DefaultMoonshotToolsRequestTimeout is the default timeout of one
// Search/Search Pro/Fetch call.
const DefaultMoonshotToolsRequestTimeout = 30 * time.Second

// DefaultMoonshotToolsMaxSteps is the default bound of the router-run tool
// loop: the model may call the tools this many times before the router
// stops and returns the last answer.
const DefaultMoonshotToolsMaxSteps = 8

// DefaultMoonshotToolsMaxRetries is the default number of retries of a
// call after a 429 or a 5xx. Other 4xx answers are not retried.
const DefaultMoonshotToolsMaxRetries = 2

// DefaultDeepSeekToolsMaxRetries is the default number of retries of a
// Search/Fetch call.
const DefaultDeepSeekToolsMaxRetries = 2

// The per-account QPS limits the providers themselves publish: DeepSeek's
// 100 for Search and 25 for Fetch, Moonshot's 100 for Search, 100 for Search
// Pro and 25 for Fetch.
const (
	DefaultDeepSeekSearchQPS    = 100
	DefaultDeepSeekFetchQPS     = 25
	DefaultMoonshotSearchQPS    = 100
	DefaultMoonshotSearchProQPS = 100
	DefaultMoonshotFetchQPS     = 25
)

// RedisConfig holds configuration for Redis/Valkey-backed distributed rate limiting.
// When Enabled=false the rate limiter falls back to in-process counters.
type RedisConfig struct {
	Enabled bool `yaml:"enabled"`

	// InitAddress is the list of Redis/Valkey node addresses (host:port).
	// If a single address is given and it is not a cluster node, the client
	// falls back to standalone mode automatically.
	InitAddresses []string `yaml:"addresses"`

	Username string `yaml:"username,omitempty"`
	Password string `yaml:"password,omitempty"`

	// SelectDB is the Redis database index (default: 0).
	SelectDB int `yaml:"select_db,omitempty"`

	// KeyPrefix is prepended to every rate-limit key (default: "rl:").
	KeyPrefix string `yaml:"key_prefix,omitempty"`

	// BalancerKeyPrefix overrides KeyPrefix for the balancer's credential/model
	// RPM/TPM counters only (default: KeyPrefix, i.e. current behaviour). Deployments that
	// call the same upstream credentials should set the same value so the
	// provider quota is counted jointly, while budget, auth and response-store
	// keys stay isolated under each deployment's KeyPrefix. The shared value must
	// differ from the KeyPrefix of every such deployment: counters are treated as
	// shared (never deleted) only where BalancerKeyPrefix != KeyPrefix.
	BalancerKeyPrefix string `yaml:"balancer_key_prefix,omitempty"`

	// HealthKeyPrefix is the namespace under which the ban reader looks for
	// the health worker's keys ({prefix}{provider}:bans + {prefix}providers).
	// It deliberately overrides KeyPrefix for this subsystem only: budget,
	// auth, response-store, rate-limit and hybrid keys keep their own
	// namespace (default KeyPrefix). Defaults to "hc:" (the worker's scheme),
	// so it must differ from KeyPrefix when other subsystems use "hc:".
	HealthKeyPrefix string `yaml:"health_key_prefix,omitempty"`

	TLSEnabled bool `yaml:"tls_enabled,omitempty"`

	ConnectTimeout   time.Duration `yaml:"connect_timeout,omitempty"`    // default: 5s
	ConnWriteTimeout time.Duration `yaml:"conn_write_timeout,omitempty"` // default: 10s

	// ForceSingleClient disables cluster detection (useful for single-node / Valkey).
	ForceSingleClient bool `yaml:"force_single_client,omitempty"`

	// Pool settings
	MinIdleConns    int           `yaml:"min_idle_conns,omitempty"`    // default: 10
	MaxIdleConns    int           `yaml:"max_idle_conns,omitempty"`    // default: 100
	MaxConnLifetime time.Duration `yaml:"max_conn_lifetime,omitempty"` // default: 30m

	// KeyTTL is the TTL for rate limit keys in seconds (default: 120).
	KeyTTL int `yaml:"key_ttl,omitempty"`

	// CommandTimeout is the timeout for individual Redis commands (default: 3s).
	CommandTimeout time.Duration `yaml:"command_timeout,omitempty"`

	// Hybrid enables the hybrid backend: rate-limit decisions are made locally
	// (zero added latency) and Redis is updated asynchronously in batches.
	// Recommended when Redis latency is high or for single-instance deployments.
	Hybrid bool `yaml:"hybrid,omitempty"`

	// SyncInterval controls how often the hybrid backend pulls aggregated stats
	// from Redis to account for traffic from other instances (default: 5s).
	SyncInterval time.Duration `yaml:"sync_interval,omitempty"`
}

// AccountEventsConfig enables publishing upstream outcome events to the
// health worker's Kafka topic. Broker/SASL/TLS settings are inherited from
// the kafka section; only the topic is specific to account events.
type AccountEventsConfig struct {
	Enabled bool `yaml:"enabled"`
	// Topic is the account-events topic (e.g. "account-events").
	Topic string `yaml:"topic"`
	// ReaderInterval is how often the ban reader polls the worker's bans
	// from Redis. Its own knob, deliberately not redis.sync_interval: that
	// one is shared by the budget/rate-limit hybrid backends.
	ReaderInterval time.Duration `yaml:"reader_interval,omitempty"` // default: 2s
}

func defaultAccountEventsConfig() AccountEventsConfig {
	return AccountEventsConfig{Enabled: false, Topic: "account-events", ReaderInterval: 2 * time.Second}
}

func (a *AccountEventsConfig) UnmarshalYAML(value *yaml.Node) error {
	type temp struct {
		Enabled        string `yaml:"enabled"`
		Topic          string `yaml:"topic"`
		ReaderInterval string `yaml:"reader_interval,omitempty"`
	}
	var t temp
	if err := value.Decode(&t); err != nil {
		return err
	}
	var err error
	if a.Enabled, err = parseField(t.Enabled, false, strconv.ParseBool, "account_events.enabled"); err != nil {
		return err
	}
	a.Topic = resolveEnvString(t.Topic)
	if a.Topic == "" {
		a.Topic = "account-events"
	}
	if a.ReaderInterval, err = parseField(t.ReaderInterval, 2*time.Second, time.ParseDuration, "account_events.reader_interval"); err != nil {
		return err
	}
	return nil
}

// UnmarshalYAML implements custom unmarshaling for RedisConfig with env variable support.
func (r *RedisConfig) UnmarshalYAML(value *yaml.Node) error {
	type tempConfig struct {
		Enabled           string   `yaml:"enabled"`
		InitAddresses     []string `yaml:"addresses"`
		Username          string   `yaml:"username,omitempty"`
		Password          string   `yaml:"password,omitempty"`
		SelectDB          string   `yaml:"select_db,omitempty"`
		KeyPrefix         string   `yaml:"key_prefix,omitempty"`
		BalancerKeyPrefix string   `yaml:"balancer_key_prefix,omitempty"`
		HealthKeyPrefix   string   `yaml:"health_key_prefix,omitempty"`
		TLSEnabled        string   `yaml:"tls_enabled,omitempty"`
		ConnectTimeout    string   `yaml:"connect_timeout,omitempty"`
		ConnWriteTimeout  string   `yaml:"conn_write_timeout,omitempty"`
		ForceSingleClient string   `yaml:"force_single_client,omitempty"`
		MinIdleConns      string   `yaml:"min_idle_conns,omitempty"`
		MaxIdleConns      string   `yaml:"max_idle_conns,omitempty"`
		MaxConnLifetime   string   `yaml:"max_conn_lifetime,omitempty"`
		KeyTTL            string   `yaml:"key_ttl,omitempty"`
		CommandTimeout    string   `yaml:"command_timeout,omitempty"`
		Hybrid            string   `yaml:"hybrid,omitempty"`
		SyncInterval      string   `yaml:"sync_interval,omitempty"`
	}

	var temp tempConfig
	if err := value.Decode(&temp); err != nil {
		return err
	}

	var err error

	if r.Enabled, err = parseField(temp.Enabled, false, strconv.ParseBool, "redis.enabled"); err != nil {
		return err
	}

	// Resolve env variables in each address
	r.InitAddresses = make([]string, 0, len(temp.InitAddresses))
	for _, addr := range temp.InitAddresses {
		r.InitAddresses = append(r.InitAddresses, resolveEnvString(addr))
	}

	r.Username = resolveEnvString(temp.Username)
	r.Password = resolveEnvString(temp.Password)
	r.KeyPrefix = resolveEnvString(temp.KeyPrefix)
	r.BalancerKeyPrefix = resolveEnvString(temp.BalancerKeyPrefix)
	r.HealthKeyPrefix = resolveEnvString(temp.HealthKeyPrefix)

	if r.SelectDB, err = parseField(temp.SelectDB, 0, strconv.Atoi, "redis.select_db"); err != nil {
		return err
	}
	if r.TLSEnabled, err = parseField(temp.TLSEnabled, false, strconv.ParseBool, "redis.tls_enabled"); err != nil {
		return err
	}
	if r.ForceSingleClient, err = parseField(temp.ForceSingleClient, false, strconv.ParseBool, "redis.force_single_client"); err != nil {
		return err
	}
	if r.ConnectTimeout, err = parseField(temp.ConnectTimeout, 5*time.Second, time.ParseDuration, "redis.connect_timeout"); err != nil {
		return err
	}
	if r.ConnWriteTimeout, err = parseField(temp.ConnWriteTimeout, 10*time.Second, time.ParseDuration, "redis.conn_write_timeout"); err != nil {
		return err
	}

	// Pool settings
	if r.MinIdleConns, err = parseField(temp.MinIdleConns, 10, strconv.Atoi, "redis.min_idle_conns"); err != nil {
		return err
	}
	if r.MaxIdleConns, err = parseField(temp.MaxIdleConns, 100, strconv.Atoi, "redis.max_idle_conns"); err != nil {
		return err
	}
	if r.MaxConnLifetime, err = parseField(temp.MaxConnLifetime, 30*time.Minute, time.ParseDuration, "redis.max_conn_lifetime"); err != nil {
		return err
	}

	// Key TTL
	if r.KeyTTL, err = parseField(temp.KeyTTL, 120, strconv.Atoi, "redis.key_ttl"); err != nil {
		return err
	}

	// Command timeout
	if r.CommandTimeout, err = parseField(temp.CommandTimeout, 3*time.Second, time.ParseDuration, "redis.command_timeout"); err != nil {
		return err
	}

	if r.Hybrid, err = parseField(temp.Hybrid, false, strconv.ParseBool, "redis.hybrid"); err != nil {
		return err
	}
	if r.SyncInterval, err = parseField(temp.SyncInterval, 5*time.Second, time.ParseDuration, "redis.sync_interval"); err != nil {
		return err
	}

	// Apply default key prefix
	if r.KeyPrefix == "" {
		r.KeyPrefix = "rl:"
	}
	if r.BalancerKeyPrefix == "" {
		r.BalancerKeyPrefix = r.KeyPrefix
	}
	if r.HealthKeyPrefix == "" {
		r.HealthKeyPrefix = "hc:"
	}

	return nil
}

// AnthropicDefaultMaxTokens is the max_tokens sent to a Claude model when the client
// sends no limit. A small limit is spent on thinking before the answer starts; 32000
// fits the output limit of every Claude the router serves (Opus 4 / 4.1: 32000).
const AnthropicDefaultMaxTokens = 32000

type ServerConfig struct {
	Port                          int                   `yaml:"port"`
	MaxBodySizeMB                 int                   `yaml:"max_body_size_mb"`
	ResponseBodyMultiplier        int                   `yaml:"response_body_multiplier"` // Multiplier for response body size limit relative to max_body_size_mb (default: 10)
	ResponseCompatibility         string                `yaml:"response_compatibility"`
	RequestTimeout                time.Duration         `yaml:"request_timeout"`
	LoggingLevel                  string                `yaml:"logging_level"`
	StdoutLogsEnabled             bool                  `yaml:"stdout_logs_enabled"` // Write logs to stdout (default: true); disable to ship logs only via OTEL
	MasterKey                     string                `yaml:"master_key"`
	DefaultModelsRPM              int                   `yaml:"default_models_rpm"`
	MaxIdleConns                  int                   `yaml:"max_idle_conns"`
	MaxIdleConnsPerHost           int                   `yaml:"max_idle_conns_per_host"`
	IdleConnTimeout               time.Duration         `yaml:"idle_conn_timeout"`
	ResponseHeaderTimeout         time.Duration         `yaml:"response_header_timeout"`           // Max time to wait for a provider's response headers on one upstream attempt, not counting body/stream read. Only enforced for attempts actually sent upstream with "stream": true (see Proxy.streamingClient) — a credential that misses this is retried with the next one and, when external ban decisions aren't wired, banned for this model for 30s. Opt-in: unset (default 0) falls back to request_timeout, i.e. no behavior change — a short value (e.g. 4s) is only safe to pick with enough fallback credentials per model that one false-positive retry doesn't surface as an error. DurationOptOut (-1s) is the same as unset but explicit; any other negative value is rejected at startup, as is a positive value above request_timeout (it could never fire). Accepts a Go duration ("2.5s") or a bare number of seconds ("2.5").
	FirstTokenTimeout             time.Duration         `yaml:"first_token_timeout"`               // Max time for a streaming attempt to produce its first generated token (time-to-first-token), not counting response headers or the rest of the stream. Unlike response_header_timeout this catches a provider that answers quickly and then stalls before the first token. Opt-in: unset (default 0) disables it; DurationOptOut (-1s) is the same as unset but explicit; any other negative value is rejected at startup, as is a positive value above request_timeout (it could never fire) or one whose sum with response_header_timeout exceeds request_timeout (both run sequentially in one attempt). A credential that misses it is retried with the next one and, when external ban decisions aren't wired, banned for this model for 30s. Per-credential and per-model overrides share the model -> credential -> server chain. Not enforced on Bedrock credentials, the loop-gate restart path, or the native Responses WebSocket transport. Accepts a Go duration ("5s") or a bare number of seconds ("5").
	CommitDeadline                time.Duration         `yaml:"commit_deadline"`                   // Fleet-wide default for a model's commit_deadline: the wall-clock budget from request arrival to the first generated token, summed across every retry attempt. Bounds client-visible TTFT end to end no matter how many attempts a request cascaded over, which first_token_timeout (a per-attempt budget) cannot. Opt-in: unset (default 0) disables it; DurationOptOut (-1s) is the same as unset but explicit; any other negative value is rejected at startup, as is a positive value above request_timeout (it could never fire). Per-model and per-credential overrides share the model -> credential -> server chain. On a miss the request is reported as a timeout (408), never as a fabricated empty success. Accepts a Go duration ("1.2s") or bare seconds ("1.2").
	AttemptReserve                time.Duration         `yaml:"attempt_reserve"`                   // Fleet-wide default for a model's attempt_reserve: the minimum commit budget that must remain before another retry attempt is started, so a miss cannot burn the last of the budget on an attempt already destined to answer past the deadline. Unset (0) reserves nothing. Only meaningful with commit_deadline. Accepts a duration ("2s") or seconds.
	HTTP2IdlePingTimeout          time.Duration         `yaml:"http2_idle_ping_timeout"`           // How long a provider HTTP/2 connection may go without any frame before a liveness PING is sent (default: 15s; a negative duration, e.g. -1s, disables the check — either this or http2_ping_timeout alone turns it off)
	HTTP2PingTimeout              time.Duration         `yaml:"http2_ping_timeout"`                // How long to wait for a liveness PING to be acked before closing the connection (default: 10s; a negative duration, e.g. -1s, disables the check — same as http2_idle_ping_timeout, either field alone turns it off)
	MaxConnectionLifetime         time.Duration         `yaml:"max_connection_lifetime"`           // How long a provider connection takes new requests; it closes once its last request ends (default: 0, reused for as long as requests come)
	MaxInFlightRequests           int                   `yaml:"max_in_flight_requests"`            // API requests served at once; more are answered 503 with Retry-After before their body is read (default: 0, no cap)
	MaxConcurrentRealtimeSessions int                   `yaml:"max_concurrent_realtime_sessions"`  // Concurrent realtime sessions (GET /v1/realtime); more are answered 429 before the WebSocket upgrade (default: 50; 0 = default, -1 = unlimited; cluster-wide with Redis, per process without, local fallback 10 when Redis fails)
	RealtimeKeySessionLimit       int                   `yaml:"realtime_key_session_limit"`        // Concurrent realtime sessions per API key; a key/team/organization metadata "realtime_session_limit" overrides it (default: 5; 0 = default, -1 = unlimited; master key is exempt; cluster-wide with Redis, per process without)
	RealtimeMaxFrameMB            int                   `yaml:"realtime_max_frame_mb"`             // Largest WebSocket message a realtime session accepts, in MB, independent of max_body_size_mb (default: 4; 0 = default; at most 1024)
	RealtimeMaxMessagesPerSecond  int                   `yaml:"realtime_max_messages_per_second"`  // Client-to-provider realtime messages per second per session (default: 100; 0 = default, -1 = unlimited)
	RealtimeMaxMBPerSecond        int                   `yaml:"realtime_max_mb_per_second"`        // Client-to-provider realtime bytes per second per session, in MB (default: 4; 0 = default, -1 = unlimited)
	RealtimeMaxSessionDuration    time.Duration         `yaml:"realtime_max_session_duration"`     // Default cap on one realtime session when the model sets no max_session_duration (default: 15m; 0 = default)
	RealtimeShutdownGrace         time.Duration         `yaml:"realtime_shutdown_grace"`           // How long live realtime sessions get to close and book their last usage on shutdown (default: 30s; 0 = default)
	ReadTimeout                   time.Duration         `yaml:"-"`                                 // HTTP server read timeout (equals request_timeout, not configurable via YAML)
	WriteTimeout                  time.Duration         `yaml:"write_timeout"`                     // HTTP server write timeout (default: 60s)
	IdleTimeout                   time.Duration         `yaml:"idle_timeout"`                      // HTTP server idle timeout (default: 2*write_timeout)
	MaxProviderRetries            int                   `yaml:"max_provider_retries"`              // Max same-type credential retries on provider errors (default: 2, meaning 3 total attempts)
	MaxFallbackAttempts           int                   `yaml:"max_fallback_attempts"`             // Max fallback proxy hops per request chain (default: 5)
	ImagePolicyCacheEnabled       bool                  `yaml:"image_policy_cache_enabled"`        // Cache image content-policy refusals in Redis (default: false)
	ImagePolicyCacheTTL           time.Duration         `yaml:"image_policy_cache_ttl"`            // How long a cached refusal lives from its first write (default: 5m when unset)
	AnthropicDefaultMaxTokens     int                   `yaml:"anthropic_default_max_tokens"`      // max_tokens sent to a Claude model when the client sends none (default: 32000, 0 = default)
	DeepSeekTools                 DeepSeekToolsConfig   `yaml:"deepseek_tools,omitempty"`          // The router-run DeepSeek Search/Fetch adapter (see DeepSeekToolsConfig)
	MoonshotTools                 MoonshotToolsConfig   `yaml:"moonshot_tools,omitempty"`          // The router-run Moonshot Search/Search Pro/Fetch adapter (see MoonshotToolsConfig)
	SessionStickyEnabled          bool                  `yaml:"session_sticky_enabled"`            // Enable session-sticky credential routing (default: true)
	SessionStickyTTL              int                   `yaml:"session_sticky_ttl_minutes"`        // Session binding TTL in minutes (0 = default 6)
	SessionStickyAutoCacheCtrl    bool                  `yaml:"session_sticky_auto_cache_control"` // Auto-inject Anthropic cache_control when session is active (default: true)
	SessionStickyPromptHash       bool                  `yaml:"session_sticky_prompt_hash"`        // Bind requests with explicit cache_control and no session marker by a hash of the prompt prefix (default: true)
	ModelPricesLink               string                `yaml:"model_prices_link,omitempty"`       // URL or file path to model prices JSON - supports os.environ/VAR_NAME
	ModelPricesSyncInterval       time.Duration         `yaml:"model_prices_sync_interval"`        // How often model prices are re-fetched from model_prices_link (default: 5m)
	ToolPricesPath                string                `yaml:"tool_prices_path,omitempty"`        // Path to the tool price document: the price of the tools the ROUTER runs on the model's behalf (the provider's own Search/Fetch APIs), as opposed to the model's token prices. Supports os.environ/VAR_NAME
	ShutdownDelay                 time.Duration         `yaml:"shutdown_delay"`                    // Delay between readiness=false and server.Shutdown (default: 5s)
	ShutdownTimeout               time.Duration         `yaml:"shutdown_timeout"`                  // How long server.Shutdown waits for in-flight requests before the rest are cancelled (default: 30s)
	DrainUpstreamOnAbort          bool                  `yaml:"drain_upstream_on_abort"`           // When true, keep reading upstream after client disconnect to capture real usage chunk (default: false — estimate from delta text)
	ForceStreamForTTFT            bool                  `yaml:"force_stream_for_ttft"`             // Force `"stream": true` upstream for non-streaming chat-shaped requests and reassemble the response back into non-stream JSON so every request gets a measurable TTFT (default: false)
	ResponseCostInBody            bool                  `yaml:"response_cost_in_body"`             // Add the request's billed cost as usage.cost to every client response of the text endpoints, for every key (default: false)
	TiktokenEnabled               bool                  `yaml:"tiktoken_enabled"`                  // Enable local tiktoken-based prompt/completion token estimation as a fallback when a provider omits usage (default: true; disable if all configured providers always report usage)
	StrictAllTeamModelsACL        bool                  `yaml:"strict_all_team_models_acl"`        // Enforce key/team/user model ACLs (default: false)
	StrictBudgetRetryDecline      bool                  `yaml:"strict_budget_retry_decline"`       // When true, decline the whole request (402) the instant a retry candidate's extra budget reservation fails, instead of skipping that candidate and trying the next one in the pool (legacy pre-#515-fix behavior; default: false — try the rest of the pool first, decline only once it is exhausted)
	CredentialNameAsTeamID        bool                  `yaml:"credential_name_as_team_id"`        // Use provider credential name as team_id when auth has no team_id (default: false)
	ProxyHealthTimeout            time.Duration         `yaml:"proxy_health_timeout"`              // Timeout for fetching /health from remote proxy credentials (default: 15s)
	ResponseHeaders               ResponseHeadersConfig `yaml:"response_headers"`
	// MirrorCacheWriteTokens mirrors a cache write reported only under a
	// provider's own naming (Anthropic-type credentials' cache_creation_tokens,
	// Requesty's caching_tokens) into cache_write_tokens and the Alibaba-spelled
	// cache_creation too, so a client whose own accounting reads only one of
	// those names still sees the write (default: true — this is the behavior
	// PR #355 already shipped unconditionally for Anthropic-type credentials;
	// this flag only adds Requesty to it and gives deployments a way to turn
	// the whole thing off, not a way to opt in from a stricter default).
	MirrorCacheWriteTokens bool `yaml:"mirror_cache_write_tokens"`
}

type ResponseHeaderMode string

const (
	ResponseHeaderModePassthrough ResponseHeaderMode = "passthrough"
	ResponseHeaderModeAllowlist   ResponseHeaderMode = "allowlist"
)

type ResponseHeadersConfig struct {
	Mode ResponseHeaderMode `yaml:"mode"`
}

func (c *ResponseHeadersConfig) UnmarshalYAML(value *yaml.Node) error {
	type rawConfig struct {
		Mode string `yaml:"mode"`
	}

	var raw rawConfig
	if err := value.Decode(&raw); err != nil {
		return err
	}

	rawMode := strings.TrimSpace(raw.Mode)
	if strings.HasPrefix(rawMode, "os.environ/") {
		envName := strings.TrimPrefix(rawMode, "os.environ/")
		envValue, ok := os.LookupEnv(envName)
		if !ok || strings.TrimSpace(envValue) == "" {
			return fmt.Errorf("environment variable %q is required for response_headers.mode", envName)
		}
		rawMode = envValue
	}

	mode := strings.ToLower(strings.TrimSpace(rawMode))
	if mode == "" {
		mode = string(ResponseHeaderModePassthrough)
	}
	c.Mode = ResponseHeaderMode(mode)
	return nil
}

// ErrorCodeRuleConfig defines per-error-code ban rules
type ErrorCodeRuleConfig struct {
	Code        int    `yaml:"code,omitempty"`
	MaxAttempts int    `yaml:"max_attempts,omitempty"`
	BanDuration string `yaml:"ban_duration,omitempty"`
}

type Fail2BanConfig struct {
	MaxAttempts    int                   `yaml:"max_attempts,omitempty"`
	BanDuration    time.Duration         `yaml:"ban_duration,omitempty"`
	ErrorCodes     []int                 `yaml:"error_codes,omitempty"`
	ErrorCodeRules []ErrorCodeRuleConfig `yaml:"error_code_rules,omitempty"`

	// CredentialOverrides replaces error_codes/error_code_rules for one
	// specific credential, keyed by CredentialConfig.Name. Use this when a
	// single upstream behind a credential signals failure differently from
	// the rest of the pool (e.g. a reseller returning 400 instead of 429/5xx
	// on a blocked account) — without it, banning on that code globally would
	// also ban unrelated credentials on an ordinary bad client request.
	CredentialOverrides map[string]ErrorCodeOverrideConfig `yaml:"credential_overrides,omitempty"`
}

// ErrorCodeOverrideConfig is the per-credential form of Fail2BanConfig's
// error_codes/error_code_rules — same shape, scoped to one credential.
type ErrorCodeOverrideConfig struct {
	ErrorCodes     []int                 `yaml:"error_codes,omitempty"`
	ErrorCodeRules []ErrorCodeRuleConfig `yaml:"error_code_rules,omitempty"`
}

// UnmarshalYAML implements custom unmarshaling for ServerConfig with env variable support
func (s *ServerConfig) UnmarshalYAML(value *yaml.Node) error {
	// Create a temporary struct with all string fields
	type tempConfig struct {
		Port                          string                `yaml:"port"`
		MaxBodySizeMB                 string                `yaml:"max_body_size_mb"`
		ResponseBodyMultiplier        string                `yaml:"response_body_multiplier"`
		ResponseCompatibility         string                `yaml:"response_compatibility"`
		RequestTimeout                string                `yaml:"request_timeout"`
		LoggingLevel                  string                `yaml:"logging_level"`
		StdoutLogsEnabled             string                `yaml:"stdout_logs_enabled"`
		MasterKey                     string                `yaml:"master_key"`
		DefaultModelsRPM              string                `yaml:"default_models_rpm"`
		MaxIdleConns                  string                `yaml:"max_idle_conns"`
		MaxIdleConnsPerHost           string                `yaml:"max_idle_conns_per_host"`
		IdleConnTimeout               string                `yaml:"idle_conn_timeout"`
		ResponseHeaderTimeout         string                `yaml:"response_header_timeout"`
		FirstTokenTimeout             string                `yaml:"first_token_timeout"`
		CommitDeadline                string                `yaml:"commit_deadline"`
		AttemptReserve                string                `yaml:"attempt_reserve"`
		HTTP2IdlePingTimeout          string                `yaml:"http2_idle_ping_timeout"`
		HTTP2PingTimeout              string                `yaml:"http2_ping_timeout"`
		MaxConnectionLifetime         string                `yaml:"max_connection_lifetime"`
		MaxInFlightRequests           string                `yaml:"max_in_flight_requests"`
		MaxConcurrentRealtimeSessions string                `yaml:"max_concurrent_realtime_sessions"`
		RealtimeKeySessionLimit       string                `yaml:"realtime_key_session_limit"`
		RealtimeMaxFrameMB            string                `yaml:"realtime_max_frame_mb"`
		RealtimeMaxMessagesPerSecond  string                `yaml:"realtime_max_messages_per_second"`
		RealtimeMaxMBPerSecond        string                `yaml:"realtime_max_mb_per_second"`
		RealtimeMaxSessionDuration    string                `yaml:"realtime_max_session_duration"`
		RealtimeShutdownGrace         string                `yaml:"realtime_shutdown_grace"`
		WriteTimeout                  string                `yaml:"write_timeout"`
		IdleTimeout                   string                `yaml:"idle_timeout"`
		MaxProviderRetries            string                `yaml:"max_provider_retries"`
		MaxFallbackAttempts           string                `yaml:"max_fallback_attempts"`
		ImagePolicyCacheEnabled       string                `yaml:"image_policy_cache_enabled"`
		ImagePolicyCacheTTL           string                `yaml:"image_policy_cache_ttl"`
		AnthropicDefaultMaxTokens     string                `yaml:"anthropic_default_max_tokens"`
		SessionStickyEnabled          string                `yaml:"session_sticky_enabled"`
		SessionStickyTTL              string                `yaml:"session_sticky_ttl_minutes"`
		SessionStickyAutoCacheCtrl    string                `yaml:"session_sticky_auto_cache_control"`
		SessionStickyPromptHash       string                `yaml:"session_sticky_prompt_hash"`
		ModelPricesLink               string                `yaml:"model_prices_link,omitempty"`
		ToolPricesPath                string                `yaml:"tool_prices_path,omitempty"`
		ModelPricesSyncInterval       string                `yaml:"model_prices_sync_interval"`
		ShutdownDelay                 string                `yaml:"shutdown_delay"`
		ShutdownTimeout               string                `yaml:"shutdown_timeout"`
		DrainUpstreamOnAbort          string                `yaml:"drain_upstream_on_abort"`
		ForceStreamForTTFT            string                `yaml:"force_stream_for_ttft"`
		ResponseCostInBody            string                `yaml:"response_cost_in_body"`
		TiktokenEnabled               string                `yaml:"tiktoken_enabled"`
		StrictAllTeamModelsACL        string                `yaml:"strict_all_team_models_acl"`
		StrictBudgetRetryDecline      string                `yaml:"strict_budget_retry_decline"`
		CredentialNameAsTeamID        string                `yaml:"credential_name_as_team_id"`
		ProxyHealthTimeout            string                `yaml:"proxy_health_timeout"`
		ResponseHeaders               ResponseHeadersConfig `yaml:"response_headers"`
		MirrorCacheWriteTokens        string                `yaml:"mirror_cache_write_tokens"`
		DeepSeekTools                 DeepSeekToolsConfig   `yaml:"deepseek_tools,omitempty"`
		MoonshotTools                 MoonshotToolsConfig   `yaml:"moonshot_tools,omitempty"`
	}

	var temp tempConfig
	if err := value.Decode(&temp); err != nil {
		return err
	}

	// The router-run tool adapters' own sections: each has its own
	// unmarshaling (the kill-switch and the limits), so they are decoded
	// from the node directly.
	if node := mappingValue(value, "deepseek_tools"); node != nil {
		if err := node.Decode(&s.DeepSeekTools); err != nil {
			return err
		}
	}
	if node := mappingValue(value, "moonshot_tools"); node != nil {
		if err := node.Decode(&s.MoonshotTools); err != nil {
			return err
		}
	}

	// Resolve and parse each field
	var err error

	// Integer fields
	if s.Port, err = parseField(temp.Port, 8080, strconv.Atoi, "port"); err != nil {
		return err
	}
	if s.MaxBodySizeMB, err = parseField(temp.MaxBodySizeMB, 100, strconv.Atoi, "max_body_size_mb"); err != nil {
		return err
	}
	if s.ResponseBodyMultiplier, err = parseField(temp.ResponseBodyMultiplier, 10, strconv.Atoi, "response_body_multiplier"); err != nil {
		return err
	}
	if s.DefaultModelsRPM, err = parseField(temp.DefaultModelsRPM, -1, strconv.Atoi, "default_models_rpm"); err != nil {
		return err
	}
	// Defaults sized for sustained several-hundred-RPS proxy traffic against a
	// handful of upstream hosts: too low a per-host cap forces the transport to
	// close and re-dial TCP connections instead of reusing idle ones, which
	// shows up as a syscall.connect hot path under load.
	if s.MaxIdleConns, err = parseField(temp.MaxIdleConns, 1024, strconv.Atoi, "max_idle_conns"); err != nil {
		return err
	}
	if s.MaxIdleConnsPerHost, err = parseField(temp.MaxIdleConnsPerHost, 256, strconv.Atoi, "max_idle_conns_per_host"); err != nil {
		return err
	}
	if s.MaxInFlightRequests, err = parseField(temp.MaxInFlightRequests, 0, strconv.Atoi, "max_in_flight_requests"); err != nil {
		return err
	}
	if s.MaxConcurrentRealtimeSessions, err = parseField(temp.MaxConcurrentRealtimeSessions, DefaultMaxConcurrentRealtimeSessions, strconv.Atoi, "max_concurrent_realtime_sessions"); err != nil {
		return err
	}
	if s.RealtimeKeySessionLimit, err = parseField(temp.RealtimeKeySessionLimit, DefaultRealtimeKeySessionLimit, strconv.Atoi, "realtime_key_session_limit"); err != nil {
		return err
	}
	if s.RealtimeMaxFrameMB, err = parseField(temp.RealtimeMaxFrameMB, DefaultRealtimeMaxFrameMB, strconv.Atoi, "realtime_max_frame_mb"); err != nil {
		return err
	}
	if s.RealtimeMaxMessagesPerSecond, err = parseField(temp.RealtimeMaxMessagesPerSecond, DefaultRealtimeMaxMessagesPerSecond, strconv.Atoi, "realtime_max_messages_per_second"); err != nil {
		return err
	}
	if s.RealtimeMaxMBPerSecond, err = parseField(temp.RealtimeMaxMBPerSecond, DefaultRealtimeMaxMBPerSecond, strconv.Atoi, "realtime_max_mb_per_second"); err != nil {
		return err
	}

	// Duration fields
	if s.RequestTimeout, err = parseField(temp.RequestTimeout, 60*time.Second, time.ParseDuration, "request_timeout"); err != nil {
		return err
	}
	if s.RealtimeMaxSessionDuration, err = parseField(temp.RealtimeMaxSessionDuration, DefaultRealtimeMaxSessionDuration, parseDurationOrSeconds, "realtime_max_session_duration"); err != nil {
		return err
	}
	if s.RealtimeShutdownGrace, err = parseField(temp.RealtimeShutdownGrace, DefaultRealtimeShutdownGrace, parseDurationOrSeconds, "realtime_shutdown_grace"); err != nil {
		return err
	}
	if s.IdleConnTimeout, err = parseField(temp.IdleConnTimeout, 120*time.Second, time.ParseDuration, "idle_conn_timeout"); err != nil {
		return err
	}
	if s.ResponseHeaderTimeout, err = parseField(temp.ResponseHeaderTimeout, 0, parseDurationOrSeconds, "response_header_timeout"); err != nil {
		return err
	}
	if s.FirstTokenTimeout, err = parseField(temp.FirstTokenTimeout, 0, parseDurationOrSeconds, "first_token_timeout"); err != nil {
		return err
	}
	if s.CommitDeadline, err = parseField(temp.CommitDeadline, 0, parseDurationOrSeconds, "commit_deadline"); err != nil {
		return err
	}
	if s.AttemptReserve, err = parseField(temp.AttemptReserve, 0, parseDurationOrSeconds, "attempt_reserve"); err != nil {
		return err
	}
	if s.HTTP2IdlePingTimeout, err = parseField(temp.HTTP2IdlePingTimeout, 15*time.Second, time.ParseDuration, "http2_idle_ping_timeout"); err != nil {
		return err
	}
	if s.HTTP2PingTimeout, err = parseField(temp.HTTP2PingTimeout, 10*time.Second, time.ParseDuration, "http2_ping_timeout"); err != nil {
		return err
	}
	if s.MaxConnectionLifetime, err = parseField(temp.MaxConnectionLifetime, 0, time.ParseDuration, "max_connection_lifetime"); err != nil {
		return err
	}
	if s.WriteTimeout, err = parseField(temp.WriteTimeout, 60*time.Second, time.ParseDuration, "write_timeout"); err != nil {
		return err
	}
	if s.IdleTimeout, err = parseField(temp.IdleTimeout, 2*time.Minute, time.ParseDuration, "idle_timeout"); err != nil {
		return err
	}

	// Max provider retries (default: 2 = 3 total attempts)
	if s.MaxProviderRetries, err = parseField(temp.MaxProviderRetries, 2, strconv.Atoi, "max_provider_retries"); err != nil {
		return err
	}
	// Max fallback proxy hops per request chain (default: 5)
	if s.MaxFallbackAttempts, err = parseField(temp.MaxFallbackAttempts, 5, strconv.Atoi, "max_fallback_attempts"); err != nil {
		return err
	}
	if s.ImagePolicyCacheEnabled, err = parseField(temp.ImagePolicyCacheEnabled, false, strconv.ParseBool, "image_policy_cache_enabled"); err != nil {
		return err
	}
	if s.ImagePolicyCacheTTL, err = parseField(temp.ImagePolicyCacheTTL, 0, time.ParseDuration, "image_policy_cache_ttl"); err != nil {
		return err
	}
	// max_tokens for a Claude model when the client sends none (default: 32000)
	if s.AnthropicDefaultMaxTokens, err = parseField(temp.AnthropicDefaultMaxTokens, AnthropicDefaultMaxTokens, strconv.Atoi, "anthropic_default_max_tokens"); err != nil {
		return err
	}
	if s.SessionStickyEnabled, err = parseField(temp.SessionStickyEnabled, true, strconv.ParseBool, "session_sticky_enabled"); err != nil {
		return err
	}
	if s.SessionStickyTTL, err = parseField(temp.SessionStickyTTL, 0, strconv.Atoi, "session_sticky_ttl_minutes"); err != nil {
		return err
	}
	if s.SessionStickyAutoCacheCtrl, err = parseField(temp.SessionStickyAutoCacheCtrl, true, strconv.ParseBool, "session_sticky_auto_cache_control"); err != nil {
		return err
	}
	if s.SessionStickyPromptHash, err = parseField(temp.SessionStickyPromptHash, true, strconv.ParseBool, "session_sticky_prompt_hash"); err != nil {
		return err
	}
	if s.MirrorCacheWriteTokens, err = parseField(temp.MirrorCacheWriteTokens, true, strconv.ParseBool, "mirror_cache_write_tokens"); err != nil {
		return err
	}
	if s.StdoutLogsEnabled, err = parseField(temp.StdoutLogsEnabled, true, strconv.ParseBool, "stdout_logs_enabled"); err != nil {
		return err
	}

	if s.ShutdownDelay, err = parseField(temp.ShutdownDelay, 5*time.Second, time.ParseDuration, "shutdown_delay"); err != nil {
		return err
	}
	if s.ShutdownTimeout, err = parseField(temp.ShutdownTimeout, DefaultShutdownTimeout, time.ParseDuration, "shutdown_timeout"); err != nil {
		return err
	}
	if s.DrainUpstreamOnAbort, err = parseField(temp.DrainUpstreamOnAbort, false, strconv.ParseBool, "drain_upstream_on_abort"); err != nil {
		return err
	}
	if s.ForceStreamForTTFT, err = parseField(temp.ForceStreamForTTFT, false, strconv.ParseBool, "force_stream_for_ttft"); err != nil {
		return err
	}
	if s.ResponseCostInBody, err = parseField(temp.ResponseCostInBody, false, strconv.ParseBool, "response_cost_in_body"); err != nil {
		return err
	}
	if s.TiktokenEnabled, err = parseField(temp.TiktokenEnabled, true, strconv.ParseBool, "tiktoken_enabled"); err != nil {
		return err
	}
	if s.StrictAllTeamModelsACL, err = parseField(temp.StrictAllTeamModelsACL, false, strconv.ParseBool, "strict_all_team_models_acl"); err != nil {
		return err
	}
	if s.StrictBudgetRetryDecline, err = parseField(temp.StrictBudgetRetryDecline, false, strconv.ParseBool, "strict_budget_retry_decline"); err != nil {
		return err
	}
	if s.CredentialNameAsTeamID, err = parseField(temp.CredentialNameAsTeamID, false, strconv.ParseBool, "credential_name_as_team_id"); err != nil {
		return err
	}
	if s.ProxyHealthTimeout, err = parseField(temp.ProxyHealthTimeout, 15*time.Second, time.ParseDuration, "proxy_health_timeout"); err != nil {
		return err
	}
	if s.ModelPricesSyncInterval, err = parseField(temp.ModelPricesSyncInterval, DefaultModelPricesSyncInterval, time.ParseDuration, "model_prices_sync_interval"); err != nil {
		return err
	}
	s.ResponseHeaders = temp.ResponseHeaders

	// String fields
	s.LoggingLevel = resolveEnvString(temp.LoggingLevel)
	s.MasterKey = resolveEnvString(temp.MasterKey)
	s.ModelPricesLink = resolveEnvString(temp.ModelPricesLink)
	s.ToolPricesPath = resolveEnvString(temp.ToolPricesPath)
	s.ResponseCompatibility = strings.ToLower(strings.TrimSpace(resolveEnvString(temp.ResponseCompatibility)))

	return nil
}

type CredentialConfig struct {
	Name     string       `yaml:"name"`
	Type     ProviderType `yaml:"type"`
	APIKey   string       `yaml:"api_key"`
	BaseURL  string       `yaml:"base_url"`
	ProxyURL string       `yaml:"proxy_url,omitempty"`
	AuthType string       `yaml:"auth_type,omitempty"`
	// RoutingID is the provider-neutral reference used in LiteLLM metadata.
	RoutingID string `yaml:"routing_id,omitempty" json:"-"`
	// InlineImageURLs embeds remote images for OpenAI endpoints that require data URLs.
	InlineImageURLs bool `yaml:"inline_image_urls,omitempty"`
	// OpenAIProtocol switches a cometapi credential from CometAPI's
	// Anthropic-compatible wire protocol (/v1/messages) to its
	// OpenAI-compatible one (/v1/chat/completions). Only valid when
	// Type == ProviderTypeCometAPI. See EffectiveProviderType.
	OpenAIProtocol bool `yaml:"openai_proto,omitempty"`
	// GoogleProtocol switches a cometapi credential from CometAPI's
	// Anthropic-compatible wire protocol (/v1/messages) to its Google
	// GenAI-compatible one (/v1beta/models/{model}:generateContent).
	// Only valid when Type == ProviderTypeCometAPI and mutually exclusive
	// with OpenAIProtocol. See EffectiveProviderType.
	GoogleProtocol   bool `yaml:"google_proto,omitempty"`
	RPM              int  `yaml:"rpm"`
	TPM              int  `yaml:"tpm"`
	Weight           int  `yaml:"weight"` // Default weighted round-robin weight for this credential (0 = 1)
	FallbackPriority int  `yaml:"fallback_priority,omitempty"`
	// Priority is the primary-selection priority group (lower selects first).
	// See EffectivePriority for the resolution chain against FallbackPriority.
	Priority int `yaml:"priority,omitempty"`
	// DeepSeekTools marks the credential as one whose provider runs its own
	// Search and Fetch tools (POST {base_url}/v1/tools/search and
	// /v1/tools/fetch). The router calls them with this credential's key and
	// bills the calls apart from the model's tokens.
	//
	// It is an explicit opt-in rather than a guess from the base URL: the
	// router must not start calling a provider's endpoints because its
	// address happens to look like DeepSeek's.
	DeepSeekTools bool `yaml:"deepseek_tools,omitempty"`

	// MoonshotTools marks the credential as one whose provider runs its own
	// Search, Search Pro and Fetch tools (POST {base_url}/v1/tools/search,
	// /v1/tools/search_pro and /v1/tools/fetch). The router calls them
	// with this credential's key and bills the calls apart from the model's
	// tokens.
	//
	// The built-in $web_search was switched off on 2026-10-20 and its
	// replacement is these separate REST APIs, which a model cannot reach by
	// itself -- so the router has to run them.
	//
	// It is an explicit opt-in, for the same reason as DeepSeekTools above.
	MoonshotTools bool `yaml:"moonshot_tools,omitempty"`

	// ResponseHeaderTimeout overrides server.response_header_timeout for this
	// one credential. Unset (0) inherits the server-level value (itself 0 by
	// default, i.e. no per-attempt header budget at all). The fleet-wide
	// distribution of this credential's own successful time-to-first-token
	// is the thing to check before setting this: pick a value above its own
	// p99, not a borrowed number from another credential or model -- a 20-30x
	// spread between credentials' normal latency is common here, so there is
	// no one value safe for all of them (see the 2026-11-06 gpt-6-luna
	// incident, caused by exactly that). DurationOptOut (-1s) explicitly opts
	// this credential out even if the server-level default is ever turned on
	// fleet-wide; any other negative value is rejected at startup. Accepts a
	// Go duration ("2.5s") or a bare number of seconds ("2.5"); a model entry
	// can override it per model (see ModelRPMConfig.ResponseHeaderTimeout).
	ResponseHeaderTimeout time.Duration `yaml:"response_header_timeout,omitempty"`

	// AttemptTimeoutBan overrides the built-in 30s ban applied to this
	// credential for the model that just missed its response_header_timeout.
	// Unset (0) keeps the 30s default; a positive value replaces it, and
	// DurationOptOut (-1s) disables the local ban for this credential (the
	// attempt is still retried on the next credential); any other negative
	// value is rejected at startup. A model entry can override it per model.
	// With external ban decisions this value is only the retry-after hint;
	// the health worker's error_code_rules remain authoritative. Accepts a Go
	// duration ("90s") or a bare number of seconds ("45").
	AttemptTimeoutBan time.Duration `yaml:"attempt_timeout_ban,omitempty"`

	// FirstTokenTimeout overrides server.first_token_timeout for this one
	// credential. Unset (0) inherits the server-level value (itself 0 by
	// default, i.e. no first-token budget). It bounds how long a streaming
	// attempt may go without producing its first generated token before the
	// attempt is abandoned and retried on the next credential -- catching a
	// provider that sends headers promptly and then stalls before the first
	// token, which response_header_timeout cannot see. DurationOptOut (-1s)
	// explicitly opts this credential out even if the server-level default is
	// turned on fleet-wide; any other negative value is rejected at startup,
	// as is a positive value whose sum with response_header_timeout exceeds
	// request_timeout. Not enforced on Bedrock credentials, the loop-gate
	// restart path, or the native Responses WebSocket transport. A model entry
	// can override it per model (see ModelRPMConfig.FirstTokenTimeout). Accepts
	// a Go duration ("5s") or a bare number of seconds ("5").
	FirstTokenTimeout time.Duration `yaml:"first_token_timeout,omitempty"`

	// DrainUpstreamOnAbort overrides server.drain_upstream_on_abort for this one
	// credential: keep reading the upstream response after the client
	// disconnects, so the provider's real usage chunk lands and the spend log
	// records what the provider billed (see ModelRPMConfig.DrainUpstreamOnAbort).
	// Unset inherits the server default; a model entry can override it per
	// model. Enabling it fleet-wide would hold every aborted request's upstream
	// open for up to streamDrainTimeout, which is why the per-credential and
	// per-model levels exist -- a provider that keeps generating after the
	// client leaves needs this, most providers do not.
	DrainUpstreamOnAbort    bool `yaml:"drain_upstream_on_abort,omitempty"`
	DrainUpstreamOnAbortSet bool `yaml:"-"`
	// DrainTimeout overrides server.drain_timeout for this one credential: how
	// long the drain may keep reading the upstream after the client disconnects
	// (see ModelRPMConfig.DrainTimeout). Unset (0) inherits the server default;
	// a model entry can override it per model. A negative value is rejected.
	DrainTimeout time.Duration `yaml:"drain_timeout,omitempty"`

	// CommitDeadline overrides server.commit_deadline for this one credential:
	// the wall-clock budget from request arrival to the first generated token,
	// summed across every retry attempt (see ModelRPMConfig.CommitDeadline for
	// the mechanism). Unset (0) inherits the server-level value; a positive
	// value replaces it; DurationOptOut (-1s) opts this credential out even if
	// the server-level default is later turned on fleet-wide. A model entry can
	// override it per model. Accepts a Go duration ("1.2s") or bare seconds.
	CommitDeadline time.Duration `yaml:"commit_deadline,omitempty"`

	// AttemptReserve overrides server.attempt_reserve for this one credential:
	// the minimum budget that must remain before another retry attempt starts
	// (see ModelRPMConfig.AttemptReserve). Unset (0) inherits the server-level
	// value; a model entry can override it per model.
	AttemptReserve time.Duration `yaml:"attempt_reserve,omitempty"`

	ReasoningOnly           bool              `yaml:"reasoning_only,omitempty"`
	Scopes                  []string          `yaml:"scopes,omitempty"`
	DeniedScopes            []string          `yaml:"denied_scopes,omitempty"`
	ProviderScopes          []string          `yaml:"-"`
	ProviderDeniedScopes    []string          `yaml:"-"`
	ProviderScopeExpression *scope.Expression `yaml:"-"`
	ProviderScopeKnown      bool              `yaml:"-"`

	// Models associated with this credential (used for x-model-templates)
	Models []ModelRPMConfig `yaml:"models,omitempty"`

	// Vertex AI specific fields
	ProjectID       string `yaml:"project_id,omitempty"`
	Location        string `yaml:"location,omitempty"`
	CredentialsFile string `yaml:"credentials_file,omitempty"`
	CredentialsJSON string `yaml:"credentials_json,omitempty"`

	// Proxy/AIR remote-router specific fields
	IsFallback bool `yaml:"is_fallback,omitempty"`

	// RealtimeBaseURL is the provider's WebSocket endpoint for realtime
	// models. It is separate from BaseURL because the realtime endpoint
	// lives on another host and path than the OpenAI-compatible one (e.g.
	// Alibaba's wss://.../api-ws/v1/realtime versus .../compatible-mode/v1).
	// Empty means the credential cannot serve realtime sessions.
	RealtimeBaseURL string `yaml:"realtime_base_url,omitempty"`

	// RealtimeSessionLimit caps the number of concurrent realtime sessions
	// on this credential per router process (default DefaultRealtimeSessionLimit,
	// 0 = default, -1 = unlimited). It mirrors the provider's own limit
	// (Vertex allows 20 concurrent Bidi sessions per project), so the router
	// refuses the session instead of letting the provider reject it with an
	// opaque error. The counter is per process: with N replicas sharing one
	// account the effective cap is N x limit; set it to at most quota / N.
	RealtimeSessionLimit int `yaml:"realtime_session_limit,omitempty"`

	// SystemOne marks a credential that speaks only the native System One API
	// (POST /v1/systemone). Such a credential serves nothing else, and
	// /v1/systemone requests go only to credentials with this flag (or to
	// proxy-like credentials, whose peer router decides). Only OpenAI-wire
	// credentials (openai, vllm) may set it: they forward the request path as is.
	SystemOne bool `yaml:"system_one,omitempty"`

	// RequestHeaders are set on every upstream request sent with this direct
	// provider credential (not air/proxy), replacing whatever the client sent
	// under the same name; an empty value removes the header instead. Keys are
	// canonical header names.
	// Typical use: a fixed User-Agent for a provider whose WAF rejects some
	// client User-Agents (Novita's Cloudflare answers Python-urllib with 403/1010).
	RequestHeaders map[string]string `yaml:"request_headers,omitempty"`

	// ResponseHeaders are public values returned with this provider's final HTTP response.
	ResponseHeaders map[string]string `yaml:"response_headers,omitempty"`

	// LoopGate overrides the loop_gate settings for every model of this
	// credential. A model's own loop_gate block wins over it.
	LoopGate *LoopGateOverride `yaml:"loop_gate,omitempty"`
}

func (c CredentialConfig) VisibleTo(visibility scope.Context) bool {
	if visibility.HasCredentialRestriction() &&
		(c.IsProxyLike() || !visibility.AllowsCredentialID(c.RoutingID) || !visibility.AllowsCredentialName(c.Name)) {
		return false
	}
	return visibility.AllowsExpression(c.ScopeExpression())
}

func (c CredentialConfig) ScopeExpression() *scope.Expression {
	providerExpression := c.ProviderScopeExpression
	if providerExpression == nil {
		providerExpression = scope.FromScopes(c.ProviderScopes, c.ProviderDeniedScopes)
	}
	return scope.And(
		scope.FromScopes(c.Scopes, c.DeniedScopes),
		providerExpression,
	)
}

func (c CredentialConfig) IsProxyLike() bool {
	return c.Type.IsProxyLike()
}

// EffectivePriority resolves the primary-selection priority group for this credential:
// explicit Priority (if > 0), else FallbackPriority (if > 0, backward-compat with the
// retry-only priority field), else 0 — the default group, equivalent to today's flat pool.
// Lower values are selected before higher ones; see balancer priority-group selection.
func (c CredentialConfig) EffectivePriority() int {
	if c.Priority > 0 {
		return c.Priority
	}
	if c.FallbackPriority > 0 {
		return c.FallbackPriority
	}
	return 0
}

// NormalizeFallbackPriority pins an is_fallback credential to the last priority group
// (FallbackPriorityGroup) so it sorts after every explicit tier in the primary cascade
// and on the dashboard. The fallback pool itself is still a separate, flat weighted pool
// (see the balancer) — this only fixes the group *number* the credential carries.
//
// Config.Validate calls this after its priority/fallback_priority validation; callers
// that build credentials outside YAML (e.g. DB-sourced credentials that never pass
// through Validate) must call it themselves before handing the credential to the
// balancer — see NormalizeFallbackPriorities.
func (c *CredentialConfig) NormalizeFallbackPriority() {
	if c.IsFallback {
		c.Priority = FallbackPriorityGroup
	}
}

// NormalizeFallbackPriorities applies NormalizeFallbackPriority to every credential in
// the slice in place.
func NormalizeFallbackPriorities(creds []CredentialConfig) {
	for i := range creds {
		creds[i].NormalizeFallbackPriority()
	}
}

// EffectiveProviderType returns the ProviderType that should drive wire
// protocol decisions (converter selection, outbound URL/headers, streaming
// handler, Responses-API registry lookup) for this credential. It differs
// from Type only for a cometapi credential with OpenAIProtocol set (reports
// ProviderTypeOpenAI) or GoogleProtocol set (reports ProviderTypeGemini), so
// the credential reuses the existing OpenAI- or Google-compatible
// request/response path instead of CometAPI's default Anthropic-compatible
// one. Everything that identifies the credential as CometAPI (billing,
// upstream error masking, model discovery) must keep using Type directly, not
// this method.
func (c CredentialConfig) EffectiveProviderType() ProviderType {
	if c.Type == ProviderTypeCometAPI && c.OpenAIProtocol {
		return ProviderTypeOpenAI
	}
	if c.Type == ProviderTypeCometAPI && c.GoogleProtocol {
		return ProviderTypeGemini
	}
	if c.Type == ProviderTypeVLLM {
		return ProviderTypeOpenAI
	}
	return c.Type
}

// SameProviderIdentity reports whether learned provider metadata can be reused.
func (c CredentialConfig) SameProviderIdentity(other CredentialConfig) bool {
	return c.Name == other.Name &&
		c.Type == other.Type &&
		c.BaseURL == other.BaseURL &&
		c.ProxyURL == other.ProxyURL &&
		c.APIKey == other.APIKey &&
		c.AuthType == other.AuthType &&
		c.OpenAIProtocol == other.OpenAIProtocol &&
		c.GoogleProtocol == other.GoogleProtocol &&
		c.IsFallback == other.IsFallback
	// RequestHeaders are deliberately not part of the identity: the learned
	// metadata (remote models, provider scopes) exists only for air/proxy
	// credentials, which cannot have request_headers, and a new User-Agent does
	// not make a direct provider a different one.
}

// EffectiveRealtimeSessionLimit returns the concurrent realtime session cap
// for this credential on one router process: DefaultRealtimeSessionLimit when
// the field is unset (or explicitly 0), -1 for unlimited, or the configured
// positive limit. The counter is per process, so with N replicas sharing one
// account the effective cap is N x limit; size it to at most quota / N.
func (c *CredentialConfig) EffectiveRealtimeSessionLimit() int {
	if c == nil || c.RealtimeSessionLimit == 0 {
		return DefaultRealtimeSessionLimit
	}
	return c.RealtimeSessionLimit
}

// UnmarshalYAML implements custom unmarshaling for CredentialConfig with env variable support
func (c *CredentialConfig) UnmarshalYAML(value *yaml.Node) error {
	// Create a temporary struct with all string fields
	type tempConfig struct {
		Name                  string           `yaml:"name"`
		RoutingID             string           `yaml:"routing_id,omitempty"`
		Type                  string           `yaml:"type"`
		APIKey                string           `yaml:"api_key"`
		BaseURL               string           `yaml:"base_url"`
		InlineImageURLs       string           `yaml:"inline_image_urls,omitempty"`
		ProxyURL              string           `yaml:"proxy_url,omitempty"`
		AuthType              string           `yaml:"auth_type,omitempty"`
		OpenAIProtocol        string           `yaml:"openai_proto,omitempty"`
		GoogleProtocol        string           `yaml:"google_proto,omitempty"`
		RPM                   string           `yaml:"rpm"`
		TPM                   string           `yaml:"tpm"`
		Weight                string           `yaml:"weight"`
		FallbackPriority      string           `yaml:"fallback_priority,omitempty"`
		Priority              string           `yaml:"priority,omitempty"`
		ReasoningOnly         string           `yaml:"reasoning_only,omitempty"`
		SystemOne             string           `yaml:"system_one,omitempty"`
		DeepSeekTools         string           `yaml:"deepseek_tools,omitempty"`
		MoonshotTools         string           `yaml:"moonshot_tools,omitempty"`
		ResponseHeaderTimeout string           `yaml:"response_header_timeout,omitempty"`
		AttemptTimeoutBan     string           `yaml:"attempt_timeout_ban,omitempty"`
		FirstTokenTimeout     string           `yaml:"first_token_timeout,omitempty"`
		DrainUpstreamOnAbort  string           `yaml:"drain_upstream_on_abort,omitempty"`
		DrainTimeout          string           `yaml:"drain_timeout,omitempty"`
		CommitDeadline        string           `yaml:"commit_deadline,omitempty"`
		AttemptReserve        string           `yaml:"attempt_reserve,omitempty"`
		Scopes                []string         `yaml:"scopes,omitempty"`
		DeniedScopes          []string         `yaml:"denied_scopes,omitempty"`
		ForbiddenScopes       []string         `yaml:"forbidden_scopes,omitempty"`
		ProjectID             string           `yaml:"project_id,omitempty"`
		Location              string           `yaml:"location,omitempty"`
		CredentialsFile       string           `yaml:"credentials_file,omitempty"`
		CredentialsJSON       string           `yaml:"credentials_json,omitempty"`
		IsFallback            string           `yaml:"is_fallback,omitempty"`
		Models                []ModelRPMConfig `yaml:"models,omitempty"`

		RealtimeBaseURL      string `yaml:"realtime_base_url,omitempty"`
		RealtimeSessionLimit string `yaml:"realtime_session_limit,omitempty"`

		RequestHeaders  map[string]string `yaml:"request_headers,omitempty"`
		ResponseHeaders map[string]string `yaml:"response_headers,omitempty"`
		LoopGate        *LoopGateOverride `yaml:"loop_gate,omitempty"`
	}

	var temp tempConfig
	if err := value.Decode(&temp); err != nil {
		return err
	}
	if mappingValue(value, "proxy_usage_format") != nil {
		name := resolveEnvString(temp.Name)
		if name == "" {
			name = "<unnamed>"
		}
		return fmt.Errorf("credential %s: proxy_usage_format is no longer supported; use type: air for Auto AI Router upstreams or type: proxy for generic OpenAI-compatible APIs", name)
	}

	// Resolve string fields
	c.Name = resolveEnvString(temp.Name)
	c.RoutingID = temp.RoutingID
	c.Type = normalizeProviderType(resolveEnvString(temp.Type))
	c.APIKey = resolveEnvString(temp.APIKey)
	c.BaseURL = resolveEnvString(temp.BaseURL)
	c.ProxyURL = resolveEnvString(temp.ProxyURL)
	c.RealtimeBaseURL = resolveEnvString(temp.RealtimeBaseURL)
	c.AuthType = strings.ToLower(resolveEnvString(temp.AuthType))
	c.Scopes = scope.NormalizeList(temp.Scopes)
	c.DeniedScopes = scope.NormalizeList(append(temp.DeniedScopes, temp.ForbiddenScopes...))

	// Resolve Vertex AI specific fields
	c.ProjectID = resolveEnvString(temp.ProjectID)
	c.Location = resolveEnvString(temp.Location)
	c.CredentialsFile = resolveEnvString(temp.CredentialsFile)
	c.CredentialsJSON = resolveEnvString(temp.CredentialsJSON)

	// Resolve and parse integer fields
	var err error
	if c.RPM, err = parseField(temp.RPM, -1, strconv.Atoi, "rpm for credential '"+c.Name+"'"); err != nil {
		return err
	}
	if c.TPM, err = parseField(temp.TPM, -1, strconv.Atoi, "tpm for credential '"+c.Name+"'"); err != nil {
		return err
	}
	if c.Weight, err = parseField(temp.Weight, 0, strconv.Atoi, "weight for credential '"+c.Name+"'"); err != nil {
		return err
	}
	if c.RealtimeSessionLimit, err = parseField(temp.RealtimeSessionLimit, DefaultRealtimeSessionLimit, strconv.Atoi, "realtime_session_limit for credential '"+c.Name+"'"); err != nil {
		return err
	}
	if c.RealtimeSessionLimit < -1 {
		return fmt.Errorf("realtime_session_limit for credential '%s' must be -1 (unlimited) or >= 0 (0 = default)", c.Name)
	}
	if c.FallbackPriority, err = parseField(temp.FallbackPriority, 0, strconv.Atoi, "fallback_priority for credential '"+c.Name+"'"); err != nil {
		return err
	}
	if c.Priority, err = parseField(temp.Priority, 0, strconv.Atoi, "priority for credential '"+c.Name+"'"); err != nil {
		return err
	}
	if c.ReasoningOnly, err = parseField(temp.ReasoningOnly, false, strconv.ParseBool, "reasoning_only for credential '"+c.Name+"'"); err != nil {
		return err
	}
	if c.MoonshotTools, err = parseField(temp.MoonshotTools, false, strconv.ParseBool, "moonshot_tools for credential '"+c.Name+"'"); err != nil {
		return err
	}
	if c.DeepSeekTools, err = parseField(temp.DeepSeekTools, false, strconv.ParseBool, "deepseek_tools for credential '"+c.Name+"'"); err != nil {
		return err
	}
	if c.ResponseHeaderTimeout, err = parseField(temp.ResponseHeaderTimeout, 0, parseDurationOrSeconds, "response_header_timeout for credential '"+c.Name+"'"); err != nil {
		return err
	}
	if c.AttemptTimeoutBan, err = parseField(temp.AttemptTimeoutBan, 0, parseDurationOrSeconds, "attempt_timeout_ban for credential '"+c.Name+"'"); err != nil {
		return err
	}
	if c.FirstTokenTimeout, err = parseField(temp.FirstTokenTimeout, 0, parseDurationOrSeconds, "first_token_timeout for credential '"+c.Name+"'"); err != nil {
		return err
	}
	if c.DrainUpstreamOnAbort, err = parseField(temp.DrainUpstreamOnAbort, false, strconv.ParseBool, "drain_upstream_on_abort for credential '"+c.Name+"'"); err != nil {
		return err
	}
	c.DrainUpstreamOnAbortSet = resolveEnvString(temp.DrainUpstreamOnAbort) != ""
	if c.DrainTimeout, err = parseField(temp.DrainTimeout, 0, parseDurationOrSeconds, "drain_timeout for credential '"+c.Name+"'"); err != nil {
		return err
	}
	if c.CommitDeadline, err = parseField(temp.CommitDeadline, 0, parseDurationOrSeconds, "commit_deadline for credential '"+c.Name+"'"); err != nil {
		return err
	}
	if c.AttemptReserve, err = parseField(temp.AttemptReserve, 0, parseDurationOrSeconds, "attempt_reserve for credential '"+c.Name+"'"); err != nil {
		return err
	}
	if c.SystemOne, err = parseField(temp.SystemOne, false, strconv.ParseBool, "system_one for credential '"+c.Name+"'"); err != nil {
		return err
	}
	if c.InlineImageURLs, err = parseField(temp.InlineImageURLs, false, strconv.ParseBool, "inline_image_urls for credential '"+c.Name+"'"); err != nil {
		return err
	}
	if c.OpenAIProtocol, err = parseField(temp.OpenAIProtocol, false, strconv.ParseBool, "openai_proto for credential '"+c.Name+"'"); err != nil {
		return err
	}
	if c.GoogleProtocol, err = parseField(temp.GoogleProtocol, false, strconv.ParseBool, "google_proto for credential '"+c.Name+"'"); err != nil {
		return err
	}

	// Resolve and parse boolean field
	if c.IsFallback, err = parseField(temp.IsFallback, false, strconv.ParseBool, "is_fallback for credential '"+c.Name+"'"); err != nil {
		return err
	}
	if c.IsFallback && c.Priority > 0 {
		return fmt.Errorf("priority for credential '%s': fallback credentials are always tried last and cannot set an explicit priority", c.Name)
	}
	// Copy models decoded via YAML anchors / inline definitions
	c.Models = temp.Models
	c.LoopGate = temp.LoopGate

	if c.RequestHeaders, err = parseCredentialRequestHeaders(c.Name, c.Type, temp.RequestHeaders); err != nil {
		return err
	}

	c.ResponseHeaders = temp.ResponseHeaders
	if err := validateCredentialResponseHeaders(c.Name, c.Type, c.ResponseHeaders); err != nil {
		return err
	}

	for key, raw := range c.ResponseHeaders {
		value := resolveEnvString(raw)
		if !validHeaderFieldValue(value) {
			return fmt.Errorf("credential %s: invalid response_headers value for %q", c.Name, key)
		}
		if strings.HasPrefix(raw, "os.environ/") && strings.TrimSpace(value) == "" {
			delete(c.ResponseHeaders, key)
			continue
		}
		c.ResponseHeaders[key] = value
	}

	if _, err := ParseProxyURL(c.ProxyURL); err != nil {
		return fmt.Errorf("credential %s: %w", c.Name, err)
	}

	// Validate base_url for proxy and other provider types that require it
	if c.BaseURL != "" {
		if err := validateBaseURL(c.Name, c.BaseURL); err != nil {
			return err
		}
	}

	return nil
}

type MonitoringConfig struct {
	PrometheusEnabled bool   `yaml:"prometheus_enabled"`
	HealthCheckPath   string `yaml:"-"` // Fixed to "/health", not configurable via YAML
	LogErrors         bool   `yaml:"log_errors,omitempty"`
	ErrorsLogPath     string `yaml:"errors_log_path,omitempty"`
	// PprofEnabled turns on net/http/pprof profiling handlers on a separate
	// internal-only listener (see PprofPort). Opt-in and off by default:
	// pprof exposes heap contents, goroutine stacks and lets any caller
	// trigger a 30s CPU profile, so it must never be reachable from outside
	// the cluster (no Service/Ingress route to PprofPort).
	PprofEnabled bool `yaml:"pprof_enabled,omitempty"` // default: false
	PprofPort    int  `yaml:"pprof_port,omitempty"`    // default: 6060
	// KeyMetrics exposes per-API-key request counters; see KeyMetricsConfig.
	KeyMetrics KeyMetricsConfig `yaml:"key_metrics,omitempty"`
}

// KeyMetricsConfig configures per-API-key Prometheus metrics
// (auto_ai_router_key_requests_total + auto_ai_router_key_info). Keys are only
// known with litellm_db enabled; without it the feature stays off.
type KeyMetricsConfig struct {
	Enabled bool `yaml:"enabled"` // default: false
	// InfoLabels selects the owner labels on auto_ai_router_key_info
	// (key_alias, user_id, user_email, team_id, team_alias, organization_id,
	// organization_alias). Unset (nil) means
	// monitoring.DefaultKeyInfoLabels (everything but user_email); an
	// explicit empty list disables owner labels entirely.
	InfoLabels []string `yaml:"info_labels,omitempty"`
	// MaxKeys caps distinct key label values; keys first seen past the cap
	// are counted under key="__other__". 0 = unlimited. default: 5000
	MaxKeys int `yaml:"max_keys,omitempty"`
	// IdleTTL drops the series of keys without traffic for this long.
	// 0 = never. default: 24h
	IdleTTL time.Duration `yaml:"idle_ttl,omitempty"`
}

// KeyMetricsInfoLabels lists the accepted info_labels values. It mirrors
// monitoring.KeyInfoLabels (kept in sync by a test) so config does not pull in
// the metrics package.
var KeyMetricsInfoLabels = []string{"key_alias", "user_id", "user_email", "team_id", "team_alias", "organization_id", "organization_alias"}

const (
	defaultKeyMetricsMaxKeys = 5000
	defaultKeyMetricsIdleTTL = 24 * time.Hour
)

func defaultKeyMetricsConfig() KeyMetricsConfig {
	return KeyMetricsConfig{
		MaxKeys: defaultKeyMetricsMaxKeys,
		IdleTTL: defaultKeyMetricsIdleTTL,
	}
}

// UnmarshalYAML implements custom unmarshaling for KeyMetricsConfig with env variable support
func (k *KeyMetricsConfig) UnmarshalYAML(value *yaml.Node) error {
	type tempConfig struct {
		Enabled    string   `yaml:"enabled"`
		InfoLabels []string `yaml:"info_labels,omitempty"`
		MaxKeys    string   `yaml:"max_keys,omitempty"`
		IdleTTL    string   `yaml:"idle_ttl,omitempty"`
	}

	var temp tempConfig
	if err := value.Decode(&temp); err != nil {
		return err
	}

	var err error
	if k.Enabled, err = parseField(temp.Enabled, false, strconv.ParseBool, "monitoring.key_metrics.enabled"); err != nil {
		return err
	}
	if k.MaxKeys, err = parseField(temp.MaxKeys, defaultKeyMetricsMaxKeys, strconv.Atoi, "monitoring.key_metrics.max_keys"); err != nil {
		return err
	}
	if k.MaxKeys < 0 {
		return fmt.Errorf("invalid monitoring.key_metrics.max_keys: must be >= 0, got %d", k.MaxKeys)
	}
	if k.IdleTTL, err = parseField(temp.IdleTTL, defaultKeyMetricsIdleTTL, time.ParseDuration, "monitoring.key_metrics.idle_ttl"); err != nil {
		return err
	}
	if k.IdleTTL < 0 {
		return fmt.Errorf("invalid monitoring.key_metrics.idle_ttl: must be >= 0, got %s", k.IdleTTL)
	}

	k.InfoLabels = nil
	if temp.InfoLabels != nil {
		k.InfoLabels = make([]string, 0, len(temp.InfoLabels))
	}
	seen := make(map[string]bool, len(temp.InfoLabels))
	for _, raw := range temp.InfoLabels {
		label := strings.TrimSpace(resolveEnvString(raw))
		if label == "" || seen[label] {
			continue
		}
		if !slices.Contains(KeyMetricsInfoLabels, label) {
			return fmt.Errorf("invalid monitoring.key_metrics.info_labels: unknown label %q (allowed: %s)",
				label, strings.Join(KeyMetricsInfoLabels, ", "))
		}
		seen[label] = true
		k.InfoLabels = append(k.InfoLabels, label)
	}
	return nil
}

// LiteLLMDBConfig holds configuration for LiteLLM database integration
type LiteLLMDBConfig struct {
	// Enable/disable module
	Enabled bool `yaml:"enabled"`

	// IsRequired specifies whether LiteLLM DB is mandatory (fail startup on error)
	// or optional (degrade to NoopManager with warning on error)
	IsRequired bool `yaml:"is_required"` // default: false
	// LoadLitellmDBModels serves deployments from LiteLLM_ProxyModelTable,
	// reloaded every LitellmDBSyncInterval.
	LoadLitellmDBModels bool `yaml:"load_db_models"` // default: false
	// SyncConfig reads this router's air_* rows (price profiles, model
	// catalog, organization policies, rollout) from LiteLLM_Config on the
	// same LitellmDBSyncInterval, independently of LoadLitellmDBModels: a
	// deployment can sync one without the other.
	SyncConfig            bool          `yaml:"sync_config"`            // default: false
	LitellmDBSyncInterval time.Duration `yaml:"db_model_sync_interval"` // default: 1m

	// Database connection postgresql://[user[:password]@][netloc][:port][/dbname][?param1=value1&...]
	DatabaseURL string `yaml:"database_url"` // os.environ/LITELLM_DATABASE_URL
	MaxConns    int    `yaml:"max_conns"`    // default: 25
	MinConns    int    `yaml:"min_conns"`    // default: 5

	// Health check
	HealthCheckInterval time.Duration `yaml:"health_check_interval"` // default: 10s
	ConnectTimeout      time.Duration `yaml:"connect_timeout"`       // default: 5s

	// Auth cache
	AuthCacheTTL  time.Duration `yaml:"auth_cache_ttl"`  // default: 5s
	AuthCacheSize int           `yaml:"auth_cache_size"` // default: 10000

	// Spend logging
	LogQueueSize     int           `yaml:"log_queue_size"`     // default: 5000
	LogBatchSize     int           `yaml:"log_batch_size"`     // default: 100
	LogFlushInterval time.Duration `yaml:"log_flush_interval"` // default: 5s
	// LogQueueFullTimeout is how long a request waits for room in a full spend queue before its row is dropped.
	LogQueueFullTimeout time.Duration `yaml:"log_queue_full_timeout"` // default: 5s; 0 drops the row at once
	// LogWorkers is the number of goroutines concurrently draining the spend-log
	// queue into Postgres. Each worker batches and flushes independently, so a
	// slow INSERT or retry backoff in one worker doesn't stall the others.
	LogWorkers int `yaml:"log_workers"` // default: 4
	// SpendUpdatesSingleRoundTrip sends a batch's counter and daily updates as one pgx batch.
	SpendUpdatesSingleRoundTrip bool `yaml:"spend_updates_single_round_trip"` // default: false

	// DisableSpendLogsWrite disables writing SpendLogEntry/Daily* aggregates to
	// Postgres while leaving auth (ValidateToken) untouched. Intended for setups
	// where Kafka (see KafkaConfig) is the sole spend-analytics write-path.
	DisableSpendLogsWrite bool `yaml:"disable_spend_logs_write"` // default: false

	// IncludeTeamSpendInUserSpend controls whether team-bound events update the
	// user spend projections: cumulative LiteLLM_UserTable and LiteLLM_DailyUserSpend.
	// LiteLLM_UserTable takes a key its owner pays for regardless (PersonalOrganizationID).
	IncludeTeamSpendInUserSpend bool `yaml:"include_team_spend_in_user_spend"` // default: true

	// PersonalOrganizationID names the organization whose keys their owner's own
	// budget (LiteLLM_UserTable) pays for, team or no team, as for a key of no
	// organization. A key of any other organization is paid for and limited by
	// that organization alone: it neither adds to its owner's user spend nor is
	// limited by it. It must name an existing organization, or the router does
	// not start.
	PersonalOrganizationID string `yaml:"personal_organization_id"` // default: "" (every key, as LiteLLM)

	// EnforceBudgetReservation enables atomic Redis-backed budget pre-reservation
	// (prevents the overspend race described in todo_auth_billing.md P1.4).
	// Auto-disabled (safe no-op) if redis.enabled=false, regardless of this flag.
	EnforceBudgetReservation bool `yaml:"enforce_budget_reservation"` // default: false (opt-in)
	// BudgetReservationTTL bounds how long a Redis budget counter survives without
	// activity before it expires and is reseeded from the DB spend value on next use.
	// Also bounds how stale an out-of-band DB spend reset (e.g. admin resetting
	// budget_duration) can make the counter before it self-corrects.
	BudgetReservationTTL time.Duration `yaml:"budget_reservation_ttl"` // default: 15m
	// EnforceKeyRateLimits enables atomic Redis-backed RPM/TPM enforcement per
	// key/user/team/org/team-member/org-member (previously loaded but unused fields).
	EnforceKeyRateLimits bool `yaml:"enforce_key_rate_limits"` // default: false (opt-in)
	// DefaultEstimatedCompletionTokens is the completion-token estimate used for
	// budget pre-reservation when the request doesn't specify max_tokens.
	DefaultEstimatedCompletionTokens int `yaml:"default_estimated_completion_tokens"` // default: 1000

	// DailySpendTimezone sets the calendar day the Daily* spend tables are
	// grouped by. Only their date column follows it; every stored timestamp
	// stays UTC.
	DailySpendTimezone *time.Location `yaml:"daily_spend_timezone"` // default: UTC
	// EnforceKeyBudgetWindows enables LiteLLM key budget_limits checks and
	// window spend projection. Off by default for existing installations.
	EnforceKeyBudgetWindows bool `yaml:"enforce_key_budget_windows"`

	// BudgetTimezone sets the calendar the key budget windows (LiteLLM
	// budget_limits) start and end on: midnight, Monday, the 1st of the month.
	// It plays the role of LiteLLM's litellm_settings.timezone for these
	// windows. Stored timestamps stay UTC.
	BudgetTimezone *time.Location `yaml:"budget_timezone"` // default: UTC
	// BudgetResetTime is the time of day ("HH:MM" or "HH:MM:SS") day, week
	// and month budget windows reset at, LiteLLM's
	// litellm_settings.budget_reset_time. Hour and minute windows ignore it,
	// as in LiteLLM.
	BudgetResetTime time.Duration `yaml:"budget_reset_time"` // default: 00:00

	// EnableCostMargin applies metadata.cost_margin_config and
	// metadata.model_cost_margin_config of the key, user, team and organization
	// on top of the calculated cost. Off by default so an existing LiteLLM DB
	// with margins configured keeps billing the raw cost.
	EnableCostMargin bool `yaml:"enable_cost_margin"` // default: false (opt-in)
}

// KafkaConfig holds configuration for the Kafka spend-log analytics write-path
// (internal/kafkalog). When Enabled=false (default) no producer is started and
// spend events are only written to LiteLLM Postgres (unless disabled there too).
type KafkaConfig struct {
	Enabled bool `yaml:"enabled"`

	// Brokers is the list of Kafka bootstrap broker addresses (host:port).
	Brokers []string `yaml:"brokers"`

	// Topic is the Kafka topic spend events are published to.
	Topic string `yaml:"topic"` // default: "air.spend_logs"

	// ClientID identifies this producer to the Kafka cluster.
	ClientID string `yaml:"client_id"` // default: "auto_ai_router"

	// Async producer queue/batch settings (mirrors litellm_db.log_*).
	LogQueueSize     int           `yaml:"log_queue_size"`     // default: 5000
	LogBatchSize     int           `yaml:"log_batch_size"`     // default: 100
	LogFlushInterval time.Duration `yaml:"log_flush_interval"` // default: 5s
	// LogWorkers is the number of goroutines concurrently draining the queue
	// and producing to Kafka (mirrors litellm_db.log_workers).
	LogWorkers int `yaml:"log_workers"` // default: 4

	// TLS/SASL — optional, for production clusters.
	TLSEnabled    bool   `yaml:"tls_enabled,omitempty"`
	SASLMechanism string `yaml:"sasl_mechanism,omitempty"` // "" | "PLAIN" | "SCRAM-SHA-256" | "SCRAM-SHA-512"
	SASLUsername  string `yaml:"sasl_username,omitempty"`
	SASLPassword  string `yaml:"sasl_password,omitempty"`
	// TLSCACert is an optional path to a PEM-encoded CA certificate bundle
	// used to verify the broker's TLS certificate (e.g. Yandex Managed
	// Service for Kafka requires its own CA, not present in the OS default
	// trust store). Empty means the OS default trust store is used.
	TLSCACert string `yaml:"tls_ca_cert,omitempty"`

	// RawBodies configures the separate, independently-toggleable
	// write-path that publishes raw request/response bodies for *failed*
	// requests only (see kafkalog.RawBodyEvent). Off by default even when
	// kafka.enabled is true -- it is a second, optional producer, not a
	// field on the spend event, precisely so it can be enabled/disabled and
	// retained independently of spend-log analytics.
	RawBodies KafkaRawBodiesConfig `yaml:"raw_bodies,omitempty"`

	// RouterResponses configures the separate, independently-toggleable
	// write-path for the bodies the router sent back to the client.
	RouterResponses KafkaRouterResponsesConfig `yaml:"router_responses,omitempty"`
}

// KafkaRawBodiesConfig configures the raw-body Kafka write-path
// (internal/kafkalog.RawBodyManager). Reuses the parent KafkaConfig's
// brokers/TLS/SASL — only Enabled and Topic differ, since this is meant to be
// the same Kafka cluster, a different topic with its own retention.
type KafkaRawBodiesConfig struct {
	Enabled bool `yaml:"enabled"`

	// Topic is the Kafka topic raw raw-body events are published to.
	Topic string `yaml:"topic"` // default: "raw-bodies"

	// StoreRawBody additionally captures the client's own request body
	// (e.g. the prompt) into the event's RequestBody field. Off by default:
	// a provider's error text is one thing to ship off-box, the user's own
	// request content is a materially bigger privacy commitment, so this
	// needs an explicit, separate opt-in rather than riding along with
	// Enabled.
	StoreRawBody bool `yaml:"store_raw_body"` // default: false

	// AllowScopedCapture permits temporary full request logging from trusted identity metadata.
	AllowScopedCapture bool `yaml:"allow_scoped_capture,omitempty"`

	// StoreOnlyErrors restricts publishing to failed requests (status ==
	// "failure"), matching the feature's original scope. Set to false to
	// publish an event for every request regardless of outcome -- useful
	// once StoreRawBody is on and the goal is capturing request bodies
	// generally, not just alongside errors.
	StoreOnlyErrors bool `yaml:"store_only_errors"` // default: true

	// RedactSensitiveFields governs the CLIENT'S OWN REQUEST body: it controls
	// whether StoreRawBody's captured request body has prompt/message content
	// stripped before publishing (see redactRequestBodyForLogging:
	// messages/system/prompt/input/contents/instructions replaced with a
	// role/count-preserving placeholder, every other client-written string --
	// tool descriptions, user, metadata, ... -- masked, while model, tool
	// names, parameter shape and allowlisted numbers/booleans are kept).
	// Defaults to true. Set to false to capture the request verbatim, prompt
	// included -- e.g. for a short-lived, access-controlled debugging session
	// where the actual prompt is genuinely needed. This is a deliberate,
	// explicit escape hatch, not a recommended default: turning it off
	// reintroduces exactly the privacy exposure StoreRawBody's redaction
	// exists to avoid.
	//
	// It does NOT govern the two RESPONSE bodies (the event's response_body
	// and client_response_body), which are published verbatim either way:
	// response_body is the provider describing its own failure -- nothing else
	// says WHY a request failed -- and client_response_body is what the
	// client received, which the router had already masked into a classified
	// message before writing it to the client. The one exception is a
	// credential whose error text echoes the caller's own credential back
	// (CometAPI, ProMan) -- those bodies are reduced to a byte count
	// regardless of this toggle.
	RedactSensitiveFields bool `yaml:"redact_sensitive_fields"` // default: true
}

// KafkaRouterResponsesConfig configures the router-response write-path: the
// bodies the router sends back to the client, published to their own Kafka
// topic (default "router-responses") and their own ClickHouse table.
//
// It is a separate path from raw_bodies for a reason: raw-bodies carries
// the bodies of FAILED requests, and this one carries what the router
// ANSWERED. Mixing them would put a heavy, high-volume stream (every
// successful request) into a topic whose consumers -- and retention -- are
// sized for the rare error path. Keeping them apart also lets an operator
// enable the response capture without touching the debugging path they
// already rely on, and vice versa.
//
// The captured body is the response the CLIENT received, after the router's
// own transformations (model alias resolution, the Responses/Chat shape
// conversion, the cost injection). It is what an operator needs to answer
// "what did this key actually get", which the request body alone cannot.
type KafkaRouterResponsesConfig struct {
	// Enabled turns the write-path on. Off by default: the bodies are bulky
	// and they carry the model's own output, which for many providers is
	// the customer's data.
	Enabled bool `yaml:"enabled"`

	// Topic is the Kafka topic the response events are published to.
	Topic string `yaml:"topic"` // default: "router-responses"

	// RedactSensitiveFields masks the model's own text before publishing,
	// keeping the response's STRUCTURE (shape, model, usage, ids, finish
	// reasons) intact: the content fields become "REDACTED", everything the
	// provider reported about the exchange survives. That is the difference
	// from raw-bodies' redaction, which replaces the whole body with a
	// "[REDACTED body bytes=N]" placeholder -- fine for a provider's error
	// text, useless for a response whose whole point is its shape.
	//
	// Set to false to capture the bodies verbatim. That is a deliberate,
	// explicit escape hatch for a short-lived, access-controlled debugging
	// session: it ships the model's output -- the customer's data -- off-box.
	RedactSensitiveFields bool `yaml:"redact_sensitive_fields"` // default: true
}

// OTELConfig holds OpenTelemetry export configuration for logs, traces and metrics.
// When Enabled=false (default) no OTEL SDK components are initialized and the
// router behaves exactly as before (pretty stdout logs, no tracing).
type OTELConfig struct {
	Enabled bool `yaml:"enabled"`

	// Endpoint is the OTLP collector endpoint.
	// For grpc protocol: "host:port" (e.g. "localhost:4317").
	// For http protocol: "host:port" or full URL (e.g. "http://localhost:4318").
	Endpoint string `yaml:"endpoint"`

	// Protocol selects the OTLP transport: "grpc" (default) or "http" (http/protobuf).
	Protocol string `yaml:"protocol"`

	// Insecure disables TLS for the exporter connection (default: true,
	// matching the typical in-cluster collector setup).
	Insecure bool `yaml:"insecure"`

	// ServiceName is reported as service.name resource attribute (default: "auto-ai-router").
	ServiceName string `yaml:"service_name"`

	// Headers are added to every OTLP export request (e.g. auth tokens).
	// Values support os.environ/VAR_NAME resolution.
	Headers map[string]string `yaml:"headers,omitempty"`

	// LogsEnabled ships slog records via OTLP in addition to stdout (default: true).
	LogsEnabled bool `yaml:"logs_enabled"`

	// TracesEnabled creates server/client spans and propagates trace context
	// to upstream providers and chained routers (default: true).
	TracesEnabled bool `yaml:"traces_enabled"`

	// MetricExportInterval is the period between OTLP metric pushes (default: 60s).
	// OTLP metric export is driven by monitoring.prometheus_enabled (the metrics
	// master switch) — when OTEL is enabled and metrics are being collected, the
	// Prometheus registry is bridged to the collector and pushed on this interval.
	MetricExportInterval time.Duration `yaml:"metric_export_interval"`

	// TraceSampleRatio is the head sampling ratio in [0.0, 1.0] (default: 1.0).
	// The sampler is parent-based, so sampled upstream decisions are respected.
	TraceSampleRatio float64 `yaml:"trace_sample_ratio"`

	// TrustIncomingTraceparent controls whether the server adopts an incoming
	// W3C traceparent header and parents its span under it (default: true).
	// Enable when a trusted hop (e.g. a LiteLLM proxy with
	// forward_traceparent_to_llm_provider) sits in front, so the router's spans
	// nest inside that caller's trace. Disable for standalone or public-facing
	// deployments to ignore client-supplied trace context and start a fresh root
	// span per request. Outgoing traceparent propagation to upstreams is
	// unaffected either way.
	TrustIncomingTraceparent bool `yaml:"trust_incoming_traceparent"`
}

// UnmarshalYAML implements custom unmarshaling for OTELConfig with env variable support
func (o *OTELConfig) UnmarshalYAML(value *yaml.Node) error {
	type tempConfig struct {
		Enabled                  string            `yaml:"enabled"`
		Endpoint                 string            `yaml:"endpoint"`
		Protocol                 string            `yaml:"protocol"`
		Insecure                 string            `yaml:"insecure"`
		ServiceName              string            `yaml:"service_name"`
		Headers                  map[string]string `yaml:"headers,omitempty"`
		LogsEnabled              string            `yaml:"logs_enabled"`
		TracesEnabled            string            `yaml:"traces_enabled"`
		MetricExportInterval     string            `yaml:"metric_export_interval"`
		TraceSampleRatio         string            `yaml:"trace_sample_ratio"`
		TrustIncomingTraceparent string            `yaml:"trust_incoming_traceparent"`
	}

	var temp tempConfig
	if err := value.Decode(&temp); err != nil {
		return err
	}

	var err error
	if o.Enabled, err = parseField(temp.Enabled, false, strconv.ParseBool, "otel.enabled"); err != nil {
		return err
	}
	if o.Insecure, err = parseField(temp.Insecure, true, strconv.ParseBool, "otel.insecure"); err != nil {
		return err
	}
	if o.LogsEnabled, err = parseField(temp.LogsEnabled, true, strconv.ParseBool, "otel.logs_enabled"); err != nil {
		return err
	}
	if o.TracesEnabled, err = parseField(temp.TracesEnabled, true, strconv.ParseBool, "otel.traces_enabled"); err != nil {
		return err
	}
	if o.MetricExportInterval, err = parseField(temp.MetricExportInterval, 60*time.Second, time.ParseDuration, "otel.metric_export_interval"); err != nil {
		return err
	}
	parseFloat := func(s string) (float64, error) { return strconv.ParseFloat(s, 64) }
	if o.TraceSampleRatio, err = parseField(temp.TraceSampleRatio, 1.0, parseFloat, "otel.trace_sample_ratio"); err != nil {
		return err
	}
	if o.TrustIncomingTraceparent, err = parseField(temp.TrustIncomingTraceparent, true, strconv.ParseBool, "otel.trust_incoming_traceparent"); err != nil {
		return err
	}

	o.Endpoint = resolveEnvString(temp.Endpoint)
	o.Protocol = strings.ToLower(resolveEnvString(temp.Protocol))
	o.ServiceName = resolveEnvString(temp.ServiceName)

	if len(temp.Headers) > 0 {
		o.Headers = make(map[string]string, len(temp.Headers))
		for k, v := range temp.Headers {
			o.Headers[k] = resolveEnvString(v)
		}
	}

	o.applyDefaults()
	return nil
}

// applyDefaults fills in default values for empty OTEL config fields.
func (o *OTELConfig) applyDefaults() {
	if o.Protocol == "" {
		o.Protocol = "grpc"
	}
	if o.ServiceName == "" {
		o.ServiceName = "auto-ai-router"
	}
	if o.Endpoint == "" {
		if o.Protocol == "grpc" {
			o.Endpoint = "localhost:4317"
		} else {
			o.Endpoint = "localhost:4318"
		}
	}
}

// UnmarshalYAML implements custom unmarshaling for MonitoringConfig with env variable support
func (m *MonitoringConfig) UnmarshalYAML(value *yaml.Node) error {
	// Create a temporary struct with all string fields
	type tempConfig struct {
		PrometheusEnabled string    `yaml:"prometheus_enabled"`
		LogErrors         string    `yaml:"log_errors,omitempty"`
		ErrorsLogPath     string    `yaml:"errors_log_path,omitempty"`
		PprofEnabled      string    `yaml:"pprof_enabled,omitempty"`
		PprofPort         string    `yaml:"pprof_port,omitempty"`
		KeyMetrics        yaml.Node `yaml:"key_metrics,omitempty"`
	}

	var temp tempConfig
	if err := value.Decode(&temp); err != nil {
		return err
	}

	// Resolve and parse boolean fields
	var err error
	if m.PrometheusEnabled, err = parseField(temp.PrometheusEnabled, false, strconv.ParseBool, "prometheus_enabled"); err != nil {
		return err
	}
	if m.LogErrors, err = parseField(temp.LogErrors, false, strconv.ParseBool, "log_errors"); err != nil {
		return err
	}
	if m.PprofEnabled, err = parseField(temp.PprofEnabled, false, strconv.ParseBool, "pprof_enabled"); err != nil {
		return err
	}
	if m.PprofPort, err = parseField(temp.PprofPort, 6060, strconv.Atoi, "pprof_port"); err != nil {
		return err
	}

	// Resolve string fields
	m.HealthCheckPath = "/health" // Fixed path, not configurable via YAML
	m.ErrorsLogPath = resolveEnvString(temp.ErrorsLogPath)

	m.KeyMetrics = defaultKeyMetricsConfig()
	if temp.KeyMetrics.Kind != 0 {
		if err := temp.KeyMetrics.Decode(&m.KeyMetrics); err != nil {
			return err
		}
	}

	return nil
}

// UnmarshalYAML implements custom unmarshaling for LiteLLMDBConfig with env variable support
func (l *LiteLLMDBConfig) UnmarshalYAML(value *yaml.Node) error {
	type tempConfig struct {
		Enabled                     string `yaml:"enabled"`
		IsRequired                  string `yaml:"is_required"`
		LoadLitellmDBModels         string `yaml:"load_db_models"`
		SyncConfig                  string `yaml:"sync_config"`
		LitellmDBSyncInterval       string `yaml:"db_model_sync_interval"`
		DatabaseURL                 string `yaml:"database_url"`
		MaxConns                    string `yaml:"max_conns"`
		MinConns                    string `yaml:"min_conns"`
		HealthCheckInterval         string `yaml:"health_check_interval"`
		ConnectTimeout              string `yaml:"connect_timeout"`
		AuthCacheTTL                string `yaml:"auth_cache_ttl"`
		AuthCacheSize               string `yaml:"auth_cache_size"`
		LogQueueSize                string `yaml:"log_queue_size"`
		LogBatchSize                string `yaml:"log_batch_size"`
		LogFlushInterval            string `yaml:"log_flush_interval"`
		LogQueueFullTimeout         string `yaml:"log_queue_full_timeout"`
		LogWorkers                  string `yaml:"log_workers"`
		SpendUpdatesSingleRoundTrip string `yaml:"spend_updates_single_round_trip"`
		DisableSpendLogsWrite       string `yaml:"disable_spend_logs_write"`
		IncludeTeamSpendInUserSpend string `yaml:"include_team_spend_in_user_spend"`
		PersonalOrganizationID      string `yaml:"personal_organization_id"`

		EnforceBudgetReservation         string `yaml:"enforce_budget_reservation"`
		BudgetReservationTTL             string `yaml:"budget_reservation_ttl"`
		EnforceKeyRateLimits             string `yaml:"enforce_key_rate_limits"`
		DefaultEstimatedCompletionTokens string `yaml:"default_estimated_completion_tokens"`
		DailySpendTimezone               string `yaml:"daily_spend_timezone"`
		EnforceKeyBudgetWindows          string `yaml:"enforce_key_budget_windows"`
		BudgetTimezone                   string `yaml:"budget_timezone"`
		BudgetResetTime                  string `yaml:"budget_reset_time"`
		EnableCostMargin                 string `yaml:"enable_cost_margin"`
	}

	var temp tempConfig
	if err := value.Decode(&temp); err != nil {
		return err
	}

	var err error

	l.DatabaseURL = resolveEnvString(temp.DatabaseURL)
	l.PersonalOrganizationID = strings.TrimSpace(resolveEnvString(temp.PersonalOrganizationID))
	// An unset variable must not silently turn the setting off.
	if strings.HasPrefix(temp.PersonalOrganizationID, "os.environ/") && l.PersonalOrganizationID == "" {
		return fmt.Errorf("litellm_db.personal_organization_id: %s is unset or empty", temp.PersonalOrganizationID)
	}

	// Boolean fields
	if l.Enabled, err = parseField(temp.Enabled, false, strconv.ParseBool, "litellm_db.enabled"); err != nil {
		return err
	}
	if l.IsRequired, err = parseField(temp.IsRequired, false, strconv.ParseBool, "litellm_db.is_required"); err != nil {
		return err
	}
	if l.LoadLitellmDBModels, err = parseField(temp.LoadLitellmDBModels, false, strconv.ParseBool, "litellm_db.load_db_models"); err != nil {
		return err
	}
	if l.SyncConfig, err = parseField(temp.SyncConfig, false, strconv.ParseBool, "litellm_db.sync_config"); err != nil {
		return err
	}
	if l.DisableSpendLogsWrite, err = parseField(temp.DisableSpendLogsWrite, false, strconv.ParseBool, "litellm_db.disable_spend_logs_write"); err != nil {
		return err
	}
	if l.SpendUpdatesSingleRoundTrip, err = parseField(temp.SpendUpdatesSingleRoundTrip, false, strconv.ParseBool, "litellm_db.spend_updates_single_round_trip"); err != nil {
		return err
	}
	if l.IncludeTeamSpendInUserSpend, err = parseField(temp.IncludeTeamSpendInUserSpend, true, strconv.ParseBool, "litellm_db.include_team_spend_in_user_spend"); err != nil {
		return err
	}
	if l.EnforceBudgetReservation, err = parseField(temp.EnforceBudgetReservation, false, strconv.ParseBool, "litellm_db.enforce_budget_reservation"); err != nil {
		return err
	}
	if l.EnforceKeyRateLimits, err = parseField(temp.EnforceKeyRateLimits, false, strconv.ParseBool, "litellm_db.enforce_key_rate_limits"); err != nil {
		return err
	}
	if l.EnforceKeyBudgetWindows, err = parseField(temp.EnforceKeyBudgetWindows, false, strconv.ParseBool, "litellm_db.enforce_key_budget_windows"); err != nil {
		return err
	}
	if l.EnableCostMargin, err = parseField(temp.EnableCostMargin, false, strconv.ParseBool, "litellm_db.enable_cost_margin"); err != nil {
		return err
	}

	// Integer fields (defaults optimized for ~1000 requests/minute)
	if l.MaxConns, err = parseField(temp.MaxConns, 25, strconv.Atoi, "litellm_db.max_conns"); err != nil {
		return err
	}
	if l.MinConns, err = parseField(temp.MinConns, 5, strconv.Atoi, "litellm_db.min_conns"); err != nil {
		return err
	}
	if l.AuthCacheSize, err = parseField(temp.AuthCacheSize, 10000, strconv.Atoi, "litellm_db.auth_cache_size"); err != nil {
		return err
	}
	if l.LogQueueSize, err = parseField(temp.LogQueueSize, 5000, strconv.Atoi, "litellm_db.log_queue_size"); err != nil {
		return err
	}
	if l.LogBatchSize, err = parseField(temp.LogBatchSize, 100, strconv.Atoi, "litellm_db.log_batch_size"); err != nil {
		return err
	}
	if l.DefaultEstimatedCompletionTokens, err = parseField(temp.DefaultEstimatedCompletionTokens, 1000, strconv.Atoi, "litellm_db.default_estimated_completion_tokens"); err != nil {
		return err
	}
	if l.LogWorkers, err = parseField(temp.LogWorkers, 4, strconv.Atoi, "litellm_db.log_workers"); err != nil {
		return err
	}
	// Duration fields
	if l.HealthCheckInterval, err = parseField(temp.HealthCheckInterval, 10*time.Second, time.ParseDuration, "litellm_db.health_check_interval"); err != nil {
		return err
	}
	if l.LitellmDBSyncInterval, err = parseField(temp.LitellmDBSyncInterval, 1*time.Minute, time.ParseDuration, "litellm_db.db_model_sync_interval"); err != nil {
		return err
	}
	if l.ConnectTimeout, err = parseField(temp.ConnectTimeout, 5*time.Second, time.ParseDuration, "litellm_db.connect_timeout"); err != nil {
		return err
	}
	if l.AuthCacheTTL, err = parseField(temp.AuthCacheTTL, 5*time.Second, time.ParseDuration, "litellm_db.auth_cache_ttl"); err != nil {
		return err
	}
	if l.LogFlushInterval, err = parseField(temp.LogFlushInterval, 5*time.Second, time.ParseDuration, "litellm_db.log_flush_interval"); err != nil {
		return err
	}
	if l.LogQueueFullTimeout, err = parseField(temp.LogQueueFullTimeout, 5*time.Second, time.ParseDuration, "litellm_db.log_queue_full_timeout"); err != nil {
		return err
	}
	if l.BudgetReservationTTL, err = parseField(temp.BudgetReservationTTL, 15*time.Minute, time.ParseDuration, "litellm_db.budget_reservation_ttl"); err != nil {
		return err
	}
	// Timezone fields
	if l.DailySpendTimezone, err = parseField(temp.DailySpendTimezone, time.UTC, time.LoadLocation, "litellm_db.daily_spend_timezone"); err != nil {
		return err
	}
	if l.BudgetTimezone, err = parseField(temp.BudgetTimezone, time.UTC, time.LoadLocation, "litellm_db.budget_timezone"); err != nil {
		return err
	}
	if l.BudgetResetTime, err = parseField(temp.BudgetResetTime, time.Duration(0), parseTimeOfDay, "litellm_db.budget_reset_time"); err != nil {
		return err
	}

	return nil
}

// tempKafkaRawBodiesConfig mirrors KafkaRawBodiesConfig with string
// fields, the same env-variable-resolution convention as KafkaConfig itself.
type tempKafkaRawBodiesConfig struct {
	Enabled               string `yaml:"enabled"`
	Topic                 string `yaml:"topic"`
	AllowScopedCapture    string `yaml:"allow_scoped_capture"`
	StoreRawBody          string `yaml:"store_raw_body"`
	StoreOnlyErrors       string `yaml:"store_only_errors"`
	RedactSensitiveFields string `yaml:"redact_sensitive_fields"`
}

// tempKafkaRouterResponsesConfig mirrors KafkaRouterResponsesConfig with
// string fields, the same env-variable-resolution convention as KafkaConfig
// itself.
type tempKafkaRouterResponsesConfig struct {
	Enabled               string `yaml:"enabled"`
	Topic                 string `yaml:"topic"`
	RedactSensitiveFields string `yaml:"redact_sensitive_fields"`
}

// UnmarshalYAML implements custom unmarshaling for KafkaConfig with env variable support.
func (k *KafkaConfig) UnmarshalYAML(value *yaml.Node) error {
	type tempConfig struct {
		Enabled          string                   `yaml:"enabled"`
		Brokers          []string                 `yaml:"brokers"`
		Topic            string                   `yaml:"topic"`
		ClientID         string                   `yaml:"client_id"`
		LogQueueSize     string                   `yaml:"log_queue_size"`
		LogBatchSize     string                   `yaml:"log_batch_size"`
		LogFlushInterval string                   `yaml:"log_flush_interval"`
		LogWorkers       string                   `yaml:"log_workers"`
		TLSEnabled       string                   `yaml:"tls_enabled,omitempty"`
		SASLMechanism    string                   `yaml:"sasl_mechanism,omitempty"`
		SASLUsername     string                   `yaml:"sasl_username,omitempty"`
		SASLPassword     string                   `yaml:"sasl_password,omitempty"`
		TLSCACert        string                   `yaml:"tls_ca_cert,omitempty"`
		RawBodies        tempKafkaRawBodiesConfig `yaml:"raw_bodies,omitempty"`

		RouterResponses tempKafkaRouterResponsesConfig `yaml:"router_responses,omitempty"`
	}

	var temp tempConfig
	if err := value.Decode(&temp); err != nil {
		return err
	}

	var err error
	if k.Enabled, err = parseField(temp.Enabled, false, strconv.ParseBool, "kafka.enabled"); err != nil {
		return err
	}
	// Resolve env variables in each broker address. A single YAML entry can
	// resolve to a comma-separated list (documented KAFKA_BROKERS usage, e.g.
	// "kafka1:9092,kafka2:9092") -- franz-go's kgo.SeedBrokers is variadic and
	// does not split on commas itself, so each resolved value must be split
	// and trimmed here before being treated as one or more seed addresses.
	k.Brokers = make([]string, 0, len(temp.Brokers))
	for _, broker := range temp.Brokers {
		resolved := resolveEnvString(broker)
		for part := range strings.SplitSeq(resolved, ",") {
			part = strings.TrimSpace(part)
			if part != "" {
				k.Brokers = append(k.Brokers, part)
			}
		}
	}
	// Topic and ClientID are not mandatory here — defaults are applied by
	// ApplyDefaults()/kafkalog.Config.ApplyDefaults(), not during unmarshaling.
	k.Topic = resolveEnvString(temp.Topic)
	k.ClientID = resolveEnvString(temp.ClientID)
	if k.LogQueueSize, err = parseField(temp.LogQueueSize, 5000, strconv.Atoi, "kafka.log_queue_size"); err != nil {
		return err
	}
	if k.LogBatchSize, err = parseField(temp.LogBatchSize, 100, strconv.Atoi, "kafka.log_batch_size"); err != nil {
		return err
	}
	if k.LogFlushInterval, err = parseField(temp.LogFlushInterval, 5*time.Second, time.ParseDuration, "kafka.log_flush_interval"); err != nil {
		return err
	}
	if k.LogWorkers, err = parseField(temp.LogWorkers, 4, strconv.Atoi, "kafka.log_workers"); err != nil {
		return err
	}

	if k.TLSEnabled, err = parseField(temp.TLSEnabled, false, strconv.ParseBool, "kafka.tls_enabled"); err != nil {
		return err
	}
	k.SASLMechanism = resolveEnvString(temp.SASLMechanism)
	k.SASLUsername = resolveEnvString(temp.SASLUsername)
	k.SASLPassword = resolveEnvString(temp.SASLPassword)
	k.TLSCACert = resolveEnvString(temp.TLSCACert)

	if k.RawBodies.Enabled, err = parseField(temp.RawBodies.Enabled, false, strconv.ParseBool, "kafka.raw_bodies.enabled"); err != nil {
		return err
	}
	// Unlike Topic/ClientID on the parent KafkaConfig (whose defaults are
	// applied later by kafkalog.Config.ApplyDefaults), this one has no such
	// second pass -- Validate runs directly against this struct, so an
	// unresolved empty topic must fall back to the documented default here,
	// not silently become "" and fail "topic is required" at startup for
	// every deployment that (reasonably) omits it.
	k.RawBodies.Topic = resolveEnvString(temp.RawBodies.Topic)
	if k.RawBodies.Topic == "" {
		k.RawBodies.Topic = "raw-bodies"
	}
	if k.RawBodies.AllowScopedCapture, err = parseField(temp.RawBodies.AllowScopedCapture, false, strconv.ParseBool, "kafka.raw_bodies.allow_scoped_capture"); err != nil {
		return err
	}
	if k.RawBodies.StoreRawBody, err = parseField(temp.RawBodies.StoreRawBody, false, strconv.ParseBool, "kafka.raw_bodies.store_raw_body"); err != nil {
		return err
	}
	if k.RawBodies.StoreOnlyErrors, err = parseField(temp.RawBodies.StoreOnlyErrors, true, strconv.ParseBool, "kafka.raw_bodies.store_only_errors"); err != nil {
		return err
	}
	if k.RawBodies.RedactSensitiveFields, err = parseField(temp.RawBodies.RedactSensitiveFields, true, strconv.ParseBool, "kafka.raw_bodies.redact_sensitive_fields"); err != nil {
		return err
	}

	if k.RouterResponses.Enabled, err = parseField(temp.RouterResponses.Enabled, false, strconv.ParseBool, "kafka.router_responses.enabled"); err != nil {
		return err
	}
	// Same as RawBodies.Topic: the default is applied here, not in a later
	// ApplyDefaults pass -- Validate runs against this struct directly, so
	// an unresolved empty topic must fall back to the documented default
	// rather than fail "topic is required" at startup.
	k.RouterResponses.Topic = resolveEnvString(temp.RouterResponses.Topic)
	if k.RouterResponses.Topic == "" {
		k.RouterResponses.Topic = "router-responses"
	}
	if k.RouterResponses.RedactSensitiveFields, err = parseField(temp.RouterResponses.RedactSensitiveFields, true, strconv.ParseBool, "kafka.router_responses.redact_sensitive_fields"); err != nil {
		return err
	}
	return nil
}

// UnmarshalYAML implements custom unmarshaling for Fail2BanConfig
func (f *Fail2BanConfig) UnmarshalYAML(value *yaml.Node) error {
	// Create a temporary struct with string ban_duration
	type tempConfig struct {
		MaxAttempts         string                             `yaml:"max_attempts,omitempty"`
		BanDuration         string                             `yaml:"ban_duration,omitempty"`
		ErrorCodes          []int                              `yaml:"error_codes,omitempty"`
		ErrorCodeRules      []ErrorCodeRuleConfig              `yaml:"error_code_rules,omitempty"`
		CredentialOverrides map[string]ErrorCodeOverrideConfig `yaml:"credential_overrides,omitempty"`
	}
	var err error
	var temp tempConfig
	if err := value.Decode(&temp); err != nil {
		return err
	}

	if f.MaxAttempts, err = parseField(temp.MaxAttempts, DefaultMaxAttempts, strconv.Atoi, "fail2ban.max_attempts"); err != nil {
		return err
	}

	if temp.BanDuration == "permanent" {
		f.BanDuration = DefaultBanDuration
	} else {
		if f.BanDuration, err = parseField(temp.BanDuration, DefaultBanDuration, time.ParseDuration, "ban_duration"); err != nil {
			return err
		}
	}
	if len(temp.ErrorCodes) == 0 {
		f.ErrorCodes = DefaultErrorCodes
	} else {
		f.ErrorCodes = temp.ErrorCodes
	}

	f.ErrorCodeRules = temp.ErrorCodeRules
	f.CredentialOverrides = temp.CredentialOverrides

	return nil
}

func Load(path string) (*Config, error) {
	data, err := os.ReadFile(path) // #nosec G304 -- config path is operator-supplied (CLI flag / env)
	if err != nil {
		return nil, fmt.Errorf("failed to read config file: %w", err)
	}

	// Resolve YAML aliases first (for x-model-templates anchors)
	var root yaml.Node
	if err := yaml.Unmarshal(data, &root); err != nil {
		return nil, fmt.Errorf("failed to parse config file: %w", err)
	}

	var cfg Config
	if err := yaml.Unmarshal(data, &cfg); err != nil {
		return nil, fmt.Errorf("failed to parse config file: %w", err)
	}

	if mappingValue(&root, "fail2ban") == nil {
		cfg.Fail2Ban = defaultFail2BanConfig()
	}

	if mappingValue(&root, "monitoring") == nil {
		cfg.Monitoring = defaultMonitoringConfig()
	}

	if mappingValue(&root, "redis") == nil {
		cfg.Redis = defaultRedisConfig()
	}

	if mappingValue(&root, "account_events") == nil {
		cfg.AccountEvents = defaultAccountEventsConfig()
	}

	if mappingValue(&root, "litellm_db") == nil {
		cfg.LiteLLMDB = defaultLiteLLMDBConfig()
	}

	if mappingValue(&root, "otel") == nil {
		cfg.OTEL = defaultOTELConfig()
	}

	if mappingValue(&root, "kafka") == nil {
		cfg.Kafka = defaultKafkaConfig()
	}

	// A null value ("vision_fallback:" with every child commented out) is present
	// but never reaches VisionFallbackConfig.UnmarshalYAML, so it needs the defaults too.
	if node := mappingValue(&root, "vision_fallback"); node == nil || node.Tag == "!!null" {
		cfg.VisionFallback = defaultVisionFallbackConfig()
	}
	cfg.VisionFallback.ApplyDefaults()

	if node := mappingValue(&root, "loop_gate"); node == nil || node.Tag == "!!null" {
		cfg.LoopGate = DefaultLoopGateConfig()
	}
	cfg.LoopGate.ApplyDefaults()

	// A null value ("image_download:" with every child commented out) is present
	// but never reaches ImageDownloadConfig.UnmarshalYAML, so it needs the
	// defaults too.
	if node := mappingValue(&root, "image_download"); node == nil || node.Tag == "!!null" {
		cfg.ImageDownload = defaultImageDownloadConfig()
	}
	cfg.ImageDownload.ApplyDefaults()

	// Ensure HealthCheckPath is always set regardless of whether monitoring section exists.
	// MonitoringConfig.UnmarshalYAML is only called when a "monitoring:" key is present in YAML.
	cfg.Monitoring.HealthCheckPath = "/health"

	cfg.ModelAlias = resolveModelAliases(cfg.ModelAlias)
	cfg.PublicModelAlias = resolveModelAliases(cfg.PublicModelAlias)
	cfg.AcceptedModelAlias = resolveModelAliases(cfg.AcceptedModelAlias)
	for i, modelID := range cfg.ClientModelIDs {
		cfg.ClientModelIDs[i] = resolveEnvString(modelID)
	}

	if cfg.Credentials == nil {
		cfg.Credentials = []CredentialConfig{}
	}

	if cfg.Models == nil {
		cfg.Models = []ModelRPMConfig{}
	}

	cfg.expandCredentialModels()

	// Normalize credentials
	cfg.Normalize()

	if err := cfg.Validate(); err != nil {
		return nil, fmt.Errorf("config validation failed: %w", err)
	}

	return &cfg, nil
}

func resolveModelAliases(aliases map[string]string) map[string]string {
	resolved := make(map[string]string, len(aliases))
	for alias, target := range aliases {
		resolved[resolveEnvString(alias)] = resolveEnvString(target)
	}
	return resolved
}

func (c *Config) expandCredentialModels() {
	for i := range c.Credentials {
		cred := &c.Credentials[i]
		for _, model := range cred.Models {
			if model.Name == "" {
				continue
			}
			if model.Credential == "" {
				model.Credential = cred.Name
			}
			c.Models = append(c.Models, model)
		}
		cred.Models = nil
	}
}

func defaultFail2BanConfig() Fail2BanConfig {
	return Fail2BanConfig{
		MaxAttempts: DefaultMaxAttempts,
		BanDuration: DefaultBanDuration,
		ErrorCodes:  append([]int(nil), DefaultErrorCodes...),
	}
}

func defaultMonitoringConfig() MonitoringConfig {
	return MonitoringConfig{
		PrometheusEnabled: true,
		HealthCheckPath:   "/health",
		LogErrors:         false,
		ErrorsLogPath:     "logs/logs.jsonl",
		PprofEnabled:      false,
		PprofPort:         6060,
		KeyMetrics:        defaultKeyMetricsConfig(),
	}
}

func defaultRedisConfig() RedisConfig {
	r := RedisConfig{
		Enabled:           false,
		InitAddresses:     nil,
		Username:          "",
		Password:          "",
		SelectDB:          0,
		KeyPrefix:         "rl:",
		TLSEnabled:        false,
		ConnectTimeout:    5 * time.Second,
		ConnWriteTimeout:  10 * time.Second,
		ForceSingleClient: false,
		MinIdleConns:      10,
		MaxIdleConns:      100,
		MaxConnLifetime:   30 * time.Minute,
		KeyTTL:            120,
		CommandTimeout:    3 * time.Second,
	}
	r.BalancerKeyPrefix = r.KeyPrefix
	r.HealthKeyPrefix = "hc:"
	return r
}

func defaultLiteLLMDBConfig() LiteLLMDBConfig {
	return LiteLLMDBConfig{
		Enabled:                          false,
		IsRequired:                       false,
		LoadLitellmDBModels:              false,
		LitellmDBSyncInterval:            1 * time.Minute,
		DatabaseURL:                      "",
		MaxConns:                         25,
		MinConns:                         5,
		HealthCheckInterval:              10 * time.Second,
		ConnectTimeout:                   5 * time.Second,
		AuthCacheTTL:                     5 * time.Second,
		AuthCacheSize:                    10000,
		LogQueueSize:                     5000,
		LogBatchSize:                     100,
		LogFlushInterval:                 5 * time.Second,
		LogWorkers:                       4,
		IncludeTeamSpendInUserSpend:      true,
		EnforceBudgetReservation:         false,
		BudgetReservationTTL:             15 * time.Minute,
		EnforceKeyRateLimits:             false,
		DefaultEstimatedCompletionTokens: 1000,
		DailySpendTimezone:               time.UTC,
		BudgetTimezone:                   time.UTC,
		EnableCostMargin:                 false,
	}
}

func defaultKafkaConfig() KafkaConfig {
	return KafkaConfig{
		Enabled:          false,
		Brokers:          nil,
		Topic:            "air.spend_logs",
		ClientID:         "auto_ai_router",
		LogQueueSize:     5000,
		LogBatchSize:     100,
		LogFlushInterval: 5 * time.Second,
		LogWorkers:       4,
		RawBodies: KafkaRawBodiesConfig{
			Enabled:               false,
			Topic:                 "raw-bodies",
			StoreRawBody:          false,
			StoreOnlyErrors:       true,
			RedactSensitiveFields: true,
		},
	}
}

// MetricsCollectionEnabled reports whether request/token metrics should be
// recorded into the Prometheus registry. Collection is decoupled from how the
// metrics leave the process: it is needed both for the pull-based /metrics
// endpoint (monitoring.prometheus_enabled) and for OTLP push (otel.enabled),
// which bridges the same registry. Either sink alone is enough to require it.
func (c *Config) MetricsCollectionEnabled() bool {
	return c.Monitoring.PrometheusEnabled || c.OTEL.Enabled
}

// KeyMetricsEnabled reports whether per-key metrics are actually recorded:
// requested, some metrics sink is active, and litellm_db is enabled (keys are
// only identified through LiteLLM token validation).
func (c *Config) KeyMetricsEnabled() bool {
	return c.Monitoring.KeyMetrics.Enabled && c.MetricsCollectionEnabled() && c.LiteLLMDB.Enabled
}

func defaultOTELConfig() OTELConfig {
	cfg := OTELConfig{
		Enabled:                  false,
		Insecure:                 true,
		LogsEnabled:              true,
		TracesEnabled:            true,
		MetricExportInterval:     60 * time.Second,
		TraceSampleRatio:         1.0,
		TrustIncomingTraceparent: true,
	}
	cfg.applyDefaults()
	return cfg
}

// mappingValue returns the value node of key in the top-level mapping, or
// nil when the key is absent.
func mappingValue(node *yaml.Node, key string) *yaml.Node {
	if node == nil {
		return nil
	}
	if node.Kind == yaml.DocumentNode && len(node.Content) > 0 {
		node = node.Content[0]
	}
	if node.Kind != yaml.MappingNode {
		return nil
	}
	for i := 0; i+1 < len(node.Content); i += 2 {
		if node.Content[i].Value == key {
			return node.Content[i+1]
		}
	}
	return nil
}

// Normalize cleans up configuration values
func (c *Config) Normalize() {
	// Remove /v1 suffix from base_url to avoid duplication
	for i := range c.Credentials {
		c.Credentials[i].BaseURL = strings.TrimSuffix(c.Credentials[i].BaseURL, "/v1")
	}
}
