package proxy

// Provider-specific parts of a realtime session: which WebSocket endpoint is
// dialled, how the provider is authenticated, and (for the Live API) which
// model name the client has to put into its own setup message.
//
// The router relays the client's frames verbatim, so the client's SDK speaks
// the provider's native protocol (see the ТЗ's section 9, question 1). That
// means the router must know the provider's handshake exactly -- a wrong
// URL or a missing Authorization header costs the session before the first
// audio frame.

import (
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"strings"

	"github.com/mixaill76/auto_ai_router/internal/config"
)

// Gemini Live API endpoints. The Gemini API and Vertex AI expose the same
// service with different hosts and different model names in the setup
// message.
const (
	// realtimeGeminiAPIHost is the Gemini API host of the Live service.
	realtimeGeminiAPIHost = "generativelanguage.googleapis.com"
	// realtimeGeminiAPIPath is the Live service path of the Gemini API.
	realtimeGeminiAPIPath = "/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
	// realtimeVertexPath is the Live service path of Vertex AI (Agent
	// Platform).
	realtimeVertexPath = "/ws/google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent"
	// realtimeVertexGlobalHost is the host of Vertex's global endpoint --
	// the only one that serves the live-translate model.
	realtimeVertexGlobalHost = "aiplatform.googleapis.com"
)

// realtimeProvider is the resolved upstream of one realtime session.
type realtimeProvider struct {
	// url is the provider's WebSocket endpoint, model included.
	url string
	// headers carry the provider's authentication. The client's own headers
	// are never forwarded: they hold the client's key, not the provider's.
	headers http.Header
	// setupModel is the model name the client must send in its setup
	// message (the Live API takes the model there, not in the URL). Empty
	// for providers that take the model in the URL.
	setupModel string
	// proxyURL is the credential's egress proxy. A realtime session must
	// leave through the same exit as the credential's other traffic: the
	// provider then sees the account's IP, and the geo rules of Gemini
	// still hold.
	proxyURL *url.URL
}

// realtimeProviderFor resolves the upstream of a realtime session from the
// model's protocol and the chosen credential.
//
// The protocol comes from the model (config.RealtimeProtocolQwen /
// config.RealtimeProtocolGemini); the credential's provider type only
// decides between the Gemini API and Vertex AI, which differ in host,
// authentication and model name.
func (p *Proxy) realtimeProviderFor(
	protocol string,
	cred *config.CredentialConfig,
	realModel string,
) (*realtimeProvider, error) {
	switch protocol {
	case config.RealtimeProtocolQwen:
		return realtimeQwenProvider(cred, realModel)
	case config.RealtimeProtocolGemini:
		if cred.Type == config.ProviderTypeVertexAI {
			return p.realtimeVertexProvider(cred, realModel)
		}
		return realtimeGeminiAPIProvider(cred, realModel)
	default:
		return nil, fmt.Errorf("unsupported realtime protocol %q", protocol)
	}
}

// realtimeQwenProvider builds the Alibaba Model Studio endpoint.
//
// The realtime endpoint is not the OpenAI-compatible one: it lives under
// /api-ws/v1/realtime on the workspace host and takes the model in the
// query string, with the DashScope key as a bearer token.
func realtimeQwenProvider(cred *config.CredentialConfig, realModel string) (*realtimeProvider, error) {
	base := strings.TrimSpace(cred.RealtimeBaseURL)
	if base == "" {
		return nil, errors.New("credential has no realtime_base_url")
	}
	target, err := url.Parse(base)
	if err != nil {
		return nil, fmt.Errorf("invalid realtime_base_url: %w", err)
	}
	switch target.Scheme {
	case "https":
		target.Scheme = "wss"
	case "http":
		target.Scheme = "ws"
	case "wss", "ws":
	default:
		return nil, errors.New("realtime_base_url must be an http(s) or ws(s) URL")
	}
	if target.Host == "" || target.User != nil {
		return nil, errors.New("invalid realtime_base_url")
	}
	query := target.Query()
	query.Set("model", realModel)
	target.RawQuery = query.Encode()

	headers := http.Header{}
	headers.Set("Authorization", "Bearer "+cred.APIKey)

	proxyURL, err := config.ParseProxyURL(cred.ProxyURL)
	if err != nil {
		return nil, fmt.Errorf("invalid proxy_url: %w", err)
	}
	return &realtimeProvider{url: target.String(), headers: headers, proxyURL: proxyURL}, nil
}

// realtimeGeminiAPIProvider builds the Gemini API Live endpoint.
//
// The API key travels in a header, never in the query string: a URL ends up
// in the provider's and the proxy's access logs.
//
// A credential may name its own endpoint (realtime_base_url): a regional
// gateway or a mock of the Live API is then reachable. The URL is
// validated as the Qwen provider's is, and the built-in Live path is used
// when the URL names no path of its own.
func realtimeGeminiAPIProvider(cred *config.CredentialConfig, realModel string) (*realtimeProvider, error) {
	headers := http.Header{}
	headers.Set("x-goog-api-key", cred.APIKey)

	endpoint, err := realtimeGeminiAPIEndpoint(cred)
	if err != nil {
		return nil, err
	}

	proxyURL, err := config.ParseProxyURL(cred.ProxyURL)
	if err != nil {
		return nil, fmt.Errorf("invalid proxy_url: %w", err)
	}
	return &realtimeProvider{
		url:        endpoint,
		headers:    headers,
		setupModel: "models/" + realModel,
		proxyURL:   proxyURL,
	}, nil
}

// realtimeGeminiAPIEndpoint is the Live endpoint of the Gemini API: the
// credential's own one when it names it, the public host otherwise.
func realtimeGeminiAPIEndpoint(cred *config.CredentialConfig) (string, error) {
	base := strings.TrimSpace(cred.RealtimeBaseURL)
	if base == "" {
		return "wss://" + realtimeGeminiAPIHost + realtimeGeminiAPIPath, nil
	}
	target, err := url.Parse(base)
	if err != nil {
		return "", fmt.Errorf("invalid realtime_base_url: %w", err)
	}
	switch target.Scheme {
	case "https":
		target.Scheme = "wss"
	case "http":
		target.Scheme = "ws"
	case "wss", "ws":
	default:
		return "", errors.New("realtime_base_url must be an http(s) or ws(s) URL")
	}
	if target.Host == "" || target.User != nil {
		return "", errors.New("invalid realtime_base_url")
	}
	if target.Path == "" || target.Path == "/" {
		target.Path = realtimeGeminiAPIPath
	}
	return target.String(), nil
}

// realtimeVertexProvider builds the Vertex AI (Agent Platform) Live
// endpoint.
//
// Vertex authenticates with the service account's OAuth token, and the model
// name is fully qualified: projects/<project>/locations/<location>/
// publishers/google/models/<model>. The live-translate model is served by
// the global endpoint only, so a regional location is rejected here instead
// of failing later with an opaque provider error.
func (p *Proxy) realtimeVertexProvider(cred *config.CredentialConfig, realModel string) (*realtimeProvider, error) {
	endpoint, setupModel, err := realtimeVertexEndpoint(cred, realModel)
	if err != nil {
		return nil, err
	}
	token, err := p.tokenManager.GetToken(cred.Name, cred.CredentialsFile, cred.CredentialsJSON, cred.ProxyURL)
	if err != nil {
		return nil, fmt.Errorf("vertex token: %w", err)
	}

	headers := http.Header{}
	headers.Set("Authorization", "Bearer "+token)

	proxyURL, err := config.ParseProxyURL(cred.ProxyURL)
	if err != nil {
		return nil, fmt.Errorf("invalid proxy_url: %w", err)
	}
	return &realtimeProvider{
		url:        endpoint,
		headers:    headers,
		setupModel: setupModel,
		proxyURL:   proxyURL,
	}, nil
}

// realtimeVertexEndpoint is the Vertex Live endpoint and the fully
// qualified model name of a realtime model. It is separate from the token
// fetching, so the address can be checked without a service account.
func realtimeVertexEndpoint(cred *config.CredentialConfig, realModel string) (string, string, error) {
	location := strings.TrimSpace(cred.Location)
	if location == "" {
		location = "global"
	}
	if location != "global" {
		return "", "", fmt.Errorf("realtime model %q is served by Vertex's global endpoint only, not %q", realModel, location)
	}
	if cred.ProjectID == "" {
		return "", "", errors.New("vertex credential has no project_id")
	}
	endpoint := "wss://" + realtimeVertexGlobalHost + realtimeVertexPath
	setupModel := fmt.Sprintf("projects/%s/locations/%s/publishers/google/models/%s", cred.ProjectID, location, realModel)
	return endpoint, setupModel, nil
}
