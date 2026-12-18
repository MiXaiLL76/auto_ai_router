package anthropicresponses

import (
	"io"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter/responses"
	"github.com/mixaill76/auto_ai_router/internal/stopinfo"
)

// TestNativeResponsesStops_RefusalBuffered pins that the native Responses
// converter records the provider's own stop_reason and stop_details.category
// from the raw Anthropic body -- the converted Response only carries status
// "incomplete" and incomplete reason "content_filter".
func TestNativeResponsesStops_RefusalBuffered(t *testing.T) {
	body := []byte(`{"id":"msg_1","type":"message","role":"assistant","content":[],` +
		`"stop_reason":"refusal","stop_details":{"type":"refusal","category":"cyber"},` +
		`"usage":{"input_tokens":5,"output_tokens":0}}`)

	sink := stopinfo.New()
	conv := responses.NewProviderResponses(config.ProviderTypeAnthropic, responses.ResponsesRequestMode{
		ModelID: "claude-sonnet-5", DisplayModelID: "claude-sonnet-5", Stops: sink,
	})
	require.NotNil(t, conv)

	resp, err := conv.ResponseTo(body, "claude-sonnet-5")
	require.NoError(t, err)
	require.NotNil(t, resp)

	info := sink.Snapshot()
	assert.Equal(t, "refusal", info.ProviderStopReason)
	assert.Equal(t, "cyber", info.StopCategory)
	assert.Equal(t, "content_filter", info.FinishReason, "what the Responses client gets")
	assert.Equal(t, stopinfo.OutcomeRefusal, info.Outcome(false))
}

// TestNativeResponsesStops_RefusalStreamed pins the streamed native Responses
// refusal: the provider's own stop_reason and category reach the sink from the
// message_delta event, before the conversion to Responses events.
func TestNativeResponsesStops_RefusalStreamed(t *testing.T) {
	stream := "event: message_start\n" +
		`data: {"type":"message_start","message":{"id":"msg_1","usage":{"input_tokens":12}}}` + "\n\n" +
		"event: message_delta\n" +
		`data: {"type":"message_delta","delta":{"stop_reason":"refusal","stop_details":{"type":"refusal","category":"cyber"}},"usage":{"output_tokens":0}}` + "\n\n" +
		"event: message_stop\n" +
		`data: {"type":"message_stop"}` + "\n\n"

	sink := stopinfo.New()
	conv := responses.NewProviderResponses(config.ProviderTypeAnthropic, responses.ResponsesRequestMode{
		ModelID: "claude-sonnet-5", DisplayModelID: "claude-sonnet-5", IsStreaming: true, Stops: sink,
	})
	require.NotNil(t, conv)

	// As in production: the router tees the provider's raw SSE stream into the
	// sink before handing it to the converter.
	var out strings.Builder
	reader := stopinfo.NewObserver(sink).Tee(io.NopCloser(strings.NewReader(stream)))
	require.NoError(t, conv.StreamTo(reader, &out, "claude-sonnet-5", nil, nil))

	info := sink.Snapshot()
	assert.Equal(t, "refusal", info.ProviderStopReason)
	assert.Equal(t, "cyber", info.StopCategory)
	assert.Equal(t, stopinfo.OutcomeRefusal, info.Outcome(false))
}
