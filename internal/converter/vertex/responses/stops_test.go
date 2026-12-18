package vertexresponses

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

// TestNativeResponsesStops_VertexSafety pins the native Responses route on
// Vertex: the provider's own finishReason (IMAGE_SAFETY) is recorded, not the
// converted Responses status/incomplete reason.
func TestNativeResponsesStops_VertexSafety(t *testing.T) {
	body := []byte(`{"candidates":[{"content":{"role":"model","parts":[{"text":""}]},"finishReason":"IMAGE_SAFETY"}],` +
		`"usageMetadata":{"promptTokenCount":7,"candidatesTokenCount":0,"totalTokenCount":7}}`)

	sink := stopinfo.New()
	conv := responses.NewProviderResponses(config.ProviderTypeVertexAI, responses.ResponsesRequestMode{
		ModelID: "gemini-3-pro", DisplayModelID: "gemini-3-pro", Stops: sink,
	})
	require.NotNil(t, conv)

	resp, err := conv.ResponseTo(body, "gemini-3-pro")
	require.NoError(t, err)
	require.NotNil(t, resp)

	info := sink.Snapshot()
	assert.Equal(t, "IMAGE_SAFETY", info.ProviderStopReason)
	assert.Equal(t, "IMAGE_SAFETY", info.StopCategory)
	assert.Equal(t, stopinfo.OutcomeContentFilter, info.Outcome(false))
}

// TestNativeResponsesStops_VertexSafetyStreamed pins the streamed Vertex
// native Responses route.
func TestNativeResponsesStops_VertexSafetyStreamed(t *testing.T) {
	stream := `data: {"candidates":[{"content":{"role":"model","parts":[{"text":""}]},"finishReason":"IMAGE_SAFETY"}],"usageMetadata":{"promptTokenCount":7,"candidatesTokenCount":0,"totalTokenCount":7}}` + "\n\n" +
		"data: [DONE]\n\n"

	sink := stopinfo.New()
	conv := responses.NewProviderResponses(config.ProviderTypeVertexAI, responses.ResponsesRequestMode{
		ModelID: "gemini-3-pro", DisplayModelID: "gemini-3-pro", IsStreaming: true, Stops: sink,
	})
	require.NotNil(t, conv)

	// As in production: the router tees the provider's raw SSE stream into the
	// sink before handing it to the converter.
	var out strings.Builder
	reader := stopinfo.NewObserver(sink).Tee(io.NopCloser(strings.NewReader(stream)))
	require.NoError(t, conv.StreamTo(reader, &out, "gemini-3-pro", nil, nil))

	info := sink.Snapshot()
	assert.Equal(t, "IMAGE_SAFETY", info.ProviderStopReason)
	assert.Equal(t, "IMAGE_SAFETY", info.StopCategory)
}
