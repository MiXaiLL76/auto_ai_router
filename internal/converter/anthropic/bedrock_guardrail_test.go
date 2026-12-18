package anthropic_test

import (
	"bytes"
	"encoding/base64"
	"encoding/binary"
	"io"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter"
	"github.com/mixaill76/auto_ai_router/internal/stopinfo"
)

// bedrockFrame encodes one AWS EventStream frame carrying payload.
func bedrockFrame(payload []byte) []byte {
	headers := []byte{}
	total := 4 + 4 + 4 + len(headers) + len(payload) + 4
	frame := make([]byte, 0, total)
	var prelude [12]byte
	binary.BigEndian.PutUint32(prelude[0:4], uint32(total))
	binary.BigEndian.PutUint32(prelude[4:8], uint32(len(headers)))
	frame = append(frame, prelude[:]...)
	frame = append(frame, headers...)
	frame = append(frame, payload...)
	frame = append(frame, 0, 0, 0, 0)
	return frame
}

func bedrockEvent(event string) []byte {
	envelope := `{"bytes":"` + base64.StdEncoding.EncodeToString([]byte(event)) + `"}`
	return bedrockFrame([]byte(envelope))
}

// TestBedrockStreamGuardrailActionReachesSink pins the streamed guardrail
// block: Bedrock's amazon-bedrock-guardrailAction rides beside the last chunk
// in the decoded Anthropic SSE, and it is the only trace of a block (Bedrock
// answers with an ordinary end_turn).
func TestBedrockStreamGuardrailActionReachesSink(t *testing.T) {
	stream := bytes.Join([][]byte{
		bedrockEvent(`{"type":"message_start","message":{"id":"msg_1","usage":{"input_tokens":5}}}`),
		bedrockEvent(`{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":0}}`),
		bedrockEvent(`{"type":"message_stop","amazon-bedrock-guardrailAction":"INTERVENED"}`),
	}, nil)

	sink := stopinfo.New()
	conv := converter.New(config.ProviderTypeBedrock, converter.RequestMode{
		ModelID:        "us.anthropic.claude-sonnet-4-20250514-v1:0",
		DisplayModelID: "claude-sonnet-4",
		IsStreaming:    true,
		Stops:          sink,
	})
	var out strings.Builder
	require.NoError(t, conv.StreamTo(io.NopCloser(bytes.NewReader(stream)), &out))

	info := sink.Snapshot()
	assert.Equal(t, "INTERVENED", info.GuardrailAction)
	assert.Equal(t, stopinfo.OutcomeGuardrail, info.Outcome(false))
}
