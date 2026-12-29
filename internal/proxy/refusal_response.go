package proxy

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter"
	anthropicconv "github.com/mixaill76/auto_ai_router/internal/converter/anthropic"
	"github.com/mixaill76/auto_ai_router/internal/converter/publicrefusal"
)

// refusalErrorBody is the error a Claude refusal before any output becomes on
// Chat Completions and Responses, the same one a Gemini prompt block and an
// Azure prompt filter get.
const refusalErrorBody = `{"error":{"type":"invalid_request_error","code":"content_policy_violation","message":"The prompt was blocked by the provider's content policy"}}`

// refusalIsErrorOnPath reports whether the client's API answers a refusal
// before any output with an error. Messages clients expect Anthropic's own 200.
func refusalIsErrorOnPath(path string) bool {
	switch strings.TrimSuffix(path, "/") {
	case "/v1/chat/completions", "/v1/responses":
		return true
	}
	return false
}

// answerRefusalWithError reports whether the client gets refusalErrorBody
// instead of the provider's answer. Another AIR gets the answer unchanged, with
// a header naming the refusal: it bills the client from the usage that an error
// would drop, and answers the 400 itself.
func (logCtx *RequestLogContext) answerRefusalWithError(w http.ResponseWriter) bool {
	if logCtx == nil || !logCtx.refusedBeforeOutput || !logCtx.refusalIsError {
		return false
	}
	if logCtx.IsProxyRequest {
		w.Header().Set(HeaderAIRRefusalBeforeOutput, "1")
		return false
	}
	return true
}

// noteRelayedRefusal reads the next AIR's HeaderAIRRefusalBeforeOutput.
func (logCtx *RequestLogContext) noteRelayedRefusal(cred *config.CredentialConfig, resp *ProxyResponse) {
	if logCtx == nil {
		return
	}
	logCtx.refusedBeforeOutput = cred.IsProxyLike() && resp.StatusCode == http.StatusOK &&
		resp.Headers.Get(HeaderAIRRefusalBeforeOutput) == "1"
}

// noteStreamRefusal reads a Claude stream up to its first event that is not
// message_start or ping, which tells a refusal before any output from an
// answer. resp.Body then replays what was read, and ends there after a refusal.
// A stream that stalls before that event for longer than timeout is closed, and
// timedOut is true.
func (logCtx *RequestLogContext) noteStreamRefusal(resp *http.Response, cred *config.CredentialConfig, realModelID string, timeout time.Duration) (timedOut bool) {
	logCtx.refusedBeforeOutput = false
	if !logCtx.refusalIsError || resp.StatusCode != http.StatusOK || !isAnthropicResponse(cred, realModelID, "") {
		return false
	}
	deadline := startStreamReadDeadline(resp.Body, timeout)
	var seen []byte
	var readErr error
	buf := make([]byte, 4096)
	for decided := false; !decided && readErr == nil && len(seen) <= streamInitialCommitBufferLimit; {
		var n int
		n, readErr = resp.Body.Read(buf)
		seen = append(seen, buf[:n]...)
		events := seen
		if cred.EffectiveProviderType() == config.ProviderTypeBedrock {
			var decoded bytes.Buffer
			// An incomplete last frame ends the decode without an error.
			_ = converter.DecodeEventStreamToSSE(bytes.NewReader(seen), &decoded)
			events = decoded.Bytes()
		}
		logCtx.refusedBeforeOutput, decided = streamRefusedBeforeOutput(events)
	}
	readErr = deadline.stop(readErr)
	if logCtx.refusedBeforeOutput && readErr == nil {
		// The refusal's event has the usage: do not wait for the upstream to close.
		readErr = io.EOF
	}
	resp.Body = &replayReadCloser{prefix: seen, err: readErr, rest: resp.Body}
	return deadline.fired.Load()
}

// anthropicRefusalFields are the fields of a Message or a stream event that
// tell a refusal before any output.
type anthropicRefusalFields struct {
	Type       string `json:"type"`
	StopReason string `json:"stop_reason"`
	Delta      struct {
		StopReason string `json:"stop_reason"`
	} `json:"delta"`
	Usage struct {
		OutputTokens int `json:"output_tokens"`
	} `json:"usage"`
}

// streamRefusedBeforeOutput reads the complete lines of an Anthropic SSE
// prefix; decided is false while only message_start and ping have arrived.
func streamRefusedBeforeOutput(events []byte) (refused, decided bool) {
	for {
		line, rest, complete := bytes.Cut(events, []byte("\n"))
		if !complete {
			return false, false
		}
		events = rest
		payload, isData := bytes.CutPrefix(line, []byte("data:"))
		if !isData {
			continue
		}
		var event anthropicRefusalFields
		if json.Unmarshal(payload, &event) != nil {
			return false, true
		}
		switch event.Type {
		case "message_start", "ping":
		case "message_delta":
			return event.Delta.StopReason == "refusal" && event.Usage.OutputTokens == 0, true
		default:
			return false, true
		}
	}
}

func messageRefusedBeforeOutput(body []byte) bool {
	var message anthropicRefusalFields
	return json.Unmarshal(body, &message) == nil &&
		message.StopReason == "refusal" && message.Usage.OutputTokens == 0
}

func isAnthropicResponse(cred *config.CredentialConfig, model, endpoint string) bool {
	if endpoint == "/v1/messages" {
		return true
	}
	switch cred.EffectiveProviderType() {
	case config.ProviderTypeAnthropic, config.ProviderTypeCometAPI, config.ProviderTypeProMan:
		return true
	case config.ProviderTypeBedrock:
		return strings.HasPrefix(model, "anthropic.") || strings.Contains(model, ".anthropic.")
	default:
		return false
	}
}

// Invalid native JSON must fail closed, just like an invalid native SSE event.
// This is a malformed provider response, not a model refusal: valid refusals
// keep their status, usage and retry behavior.
func sanitizeRefusalResponse(status int, body []byte, logCtx *RequestLogContext) (int, []byte, bool) {
	if status < 200 || status >= 300 {
		return status, body, false
	}
	clean, changed, err := publicrefusal.SanitizeJSON(body)
	if err == nil {
		return status, clean, changed
	}
	if logCtx != nil {
		logCtx.Status = "failure"
		logCtx.HTTPStatus = http.StatusBadGateway
		logCtx.ErrorMsg = "Invalid provider response"
	}
	return http.StatusBadGateway, maskedUpstreamErrorBody(http.StatusBadGateway, logContextRequestID(logCtx)), true
}

// The fallback validates before accounting; the writer also accepts responses
// directly. Keep that shared boundary idempotent without decoding the body twice.
func sanitizeProxyRefusalResponse(resp *ProxyResponse, logCtx *RequestLogContext) {
	if resp.refusalSanitized {
		return
	}
	var changed bool
	resp.StatusCode, resp.Body, changed = sanitizeRefusalResponse(resp.StatusCode, resp.Body, logCtx)
	resp.refusalSanitized = true
	if changed {
		dropRepresentationIntegrityHeaders(resp.Headers)
	}
}

type messagesSanitizingReadCloser struct {
	*io.PipeReader
	source io.Closer
}

func (r *messagesSanitizingReadCloser) Close() error {
	return errors.Join(r.PipeReader.Close(), r.source.Close())
}

func newMessagesSanitizingReadCloser(source io.ReadCloser, model string) io.ReadCloser {
	reader, writer := io.Pipe()
	go func() {
		_ = writer.CloseWithError(anthropicconv.PassthroughMessagesStream(source, writer, model))
	}()
	return &messagesSanitizingReadCloser{PipeReader: reader, source: source}
}
