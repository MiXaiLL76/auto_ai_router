package vertex

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// toolTurnResponses converts a conversation and returns the function responses of
// its last turn, each as "name:output" (with the ID in front when one is sent).
func toolTurnResponses(t *testing.T, model string, messages ...string) []string {
	t.Helper()
	body := `{"model": "g", "messages": [{"role": "user", "content": "Weather?"}, ` + strings.Join(messages, ", ") + `]}`
	out, err := OpenAIToVertex([]byte(body), false, false, model, "application/json")
	require.NoError(t, err)
	var req VertexRequest
	require.NoError(t, json.Unmarshal(out, &req))
	var got []string
	for _, part := range req.Contents[len(req.Contents)-1].Parts {
		require.NotNil(t, part.FunctionResponse)
		response := part.FunctionResponse.Name + ":" + part.FunctionResponse.Response["output"].(string)
		if part.FunctionResponse.ID != "" {
			response = part.FunctionResponse.ID + "=" + response
		}
		got = append(got, response)
	}
	return got
}

func toolCallsMessage(idsAndNames ...string) string {
	var calls []string
	for i := 0; i < len(idsAndNames); i += 2 {
		calls = append(calls, `{"id": "`+idsAndNames[i]+`", "type": "function", "function": {"name": "`+idsAndNames[i+1]+`", "arguments": "{}"}}`)
	}
	return `{"role": "assistant", "tool_calls": [` + strings.Join(calls, ", ") + `]}`
}

func toolResultMessage(id, output string) string {
	return `{"role": "tool", "tool_call_id": "` + id + `", "content": "` + output + `"}`
}

// Without call IDs Gemini tells the results of parallel calls of one function apart by
// position, so they go in the order of the calls on every model, sent the IDs or not.
func TestToolResultsFollowCallOrder(t *testing.T) {
	calls := toolCallsMessage("a", "get_weather", "b", "get_weather", "c", "get_weather")
	for model, want := range map[string][]string{
		"gemini-2.5-flash":       {"get_weather:A", "get_weather:B", "get_weather:C"},
		"gemini-3.1-pro-preview": {"get_weather:A", "get_weather:B", "get_weather:C"},
		"gemini-3.8-flash":       {"get_weather:A", "get_weather:B", "get_weather:C"},
		"gemini-4-argon":         {"a=get_weather:A", "b=get_weather:B", "c=get_weather:C"},
		"gemini-4-neon":          {"a=get_weather:A", "b=get_weather:B", "c=get_weather:C"},
	} {
		t.Run(model, func(t *testing.T) {
			assert.Equal(t, want, toolTurnResponses(t, model, calls,
				toolResultMessage("a", "A"), toolResultMessage("b", "B"), toolResultMessage("c", "C")))
			assert.Equal(t, want, toolTurnResponses(t, model, calls,
				toolResultMessage("c", "C"), toolResultMessage("a", "A"), toolResultMessage("b", "B")))
		})
	}
}

// The ID a Gemini 3 client sends back carries the thought signature, on the call, on
// the result or on both.
func TestToolResultsFollowCallOrder_SignatureInID(t *testing.T) {
	const signed = "a__thought__c2ln"
	want := []string{"get_weather:A", "get_weather:B"}
	for _, ids := range [][2]string{{signed, signed}, {signed, "a"}, {"a", signed}} {
		assert.Equal(t, want, toolTurnResponses(t, "gemini-3.8-flash",
			toolCallsMessage(ids[0], "get_weather", "b", "get_weather"),
			toolResultMessage("b", "B"), toolResultMessage(ids[1], "A")), ids)
	}
}

// Clients may number the calls of every turn anew: a result paired with a call of its
// turn has the name of that call, not of an earlier one with the same ID or the one
// the client gave it.
func TestToolResultsTakeNameOfTheirCall(t *testing.T) {
	assert.Equal(t, []string{"get_weather:sunny", "get_city:Rome"}, toolTurnResponses(t, "gemini-3.8-flash",
		toolCallsMessage("call_0", "get_city", "call_1", "get_weather"),
		toolResultMessage("call_0", "Paris"), toolResultMessage("call_1", "rain"),
		toolCallsMessage("call_0", "get_weather", "call_1", "get_city"),
		toolResultMessage("call_1", "Rome"), `{"role": "tool", "tool_call_id": "call_0", "name": "get_city", "content": "sunny"}`))
}

// Without a full pairing of calls and results by ID nothing is guessed: the results
// are matched by function name, as they come.
func TestToolResultsWithoutFullIDPairingAreOrderedByName(t *testing.T) {
	for name, tt := range map[string]struct {
		messages []string
		want     []string
	}{
		"a result is missing": {
			messages: []string{
				toolCallsMessage("a", "get_weather", "b", "get_time", "c", "get_weather"),
				toolResultMessage("b", "1"), toolResultMessage("c", "2"),
			},
			want: []string{"get_weather:2", "get_time:1"},
		},
		"a result came twice": {
			messages: []string{
				toolCallsMessage("a", "get_weather", "b", "get_weather", "c", "get_weather"),
				toolResultMessage("c", "1"), toolResultMessage("a", "2"), toolResultMessage("a", "3"),
			},
			want: []string{"get_weather:1", "get_weather:2", "get_weather:3"},
		},
		"calls have no ID": {
			messages: []string{
				toolCallsMessage("", "get_weather", "", "get_time"),
				`{"role": "tool", "name": "get_time", "content": "1"}`, `{"role": "tool", "name": "get_weather", "content": "2"}`,
			},
			want: []string{"get_weather:2", "get_time:1"},
		},
	} {
		t.Run(name, func(t *testing.T) {
			assert.Equal(t, tt.want, toolTurnResponses(t, "gemini-3.8-flash", tt.messages...))
		})
	}
}
