package bedrockresponses

import (
	"io"

	converter "github.com/mixaill76/auto_ai_router/internal/converter"
	anthropicresponses "github.com/mixaill76/auto_ai_router/internal/converter/anthropic/responses"
	"github.com/mixaill76/auto_ai_router/internal/converter/responses"
	"github.com/mixaill76/auto_ai_router/internal/stopinfo"
)

// TransformBedrockStreamToResponses converts a Bedrock EventStream binary response to
// Responses API SSE events. The pipeline is:
//
//	Bedrock EventStream (binary) → Anthropic SSE events → Responses API SSE events
//
// This avoids the Chat Completions intermediate layer used by the converted path.
func TransformBedrockStreamToResponses(
	reader io.Reader,
	writer io.Writer,
	model string,
	meta *responses.ResponsesMetadata,
	onComplete func(*responses.Response),
	stops *stopinfo.Sink,
) error {
	pr, pw := io.Pipe()

	go func() {
		err := converter.DecodeEventStreamToSSE(reader, pw)
		if err != nil {
			_ = pw.CloseWithError(err)
		} else {
			_ = pw.Close()
		}
	}()

	// The decoded Anthropic SSE carries amazon-bedrock-guardrailAction; observe it
	// before the converter, which passes the field through to nobody.
	var decoded io.Reader = pr
	if stops != nil {
		decoded = stopinfo.NewObserver(stops).Tee(decoded)
	}
	return anthropicresponses.TransformAnthropicStreamToResponses(decoded, writer, model, "", meta, onComplete)
}
