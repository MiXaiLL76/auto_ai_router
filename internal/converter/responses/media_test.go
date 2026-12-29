package responses

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
	"github.com/mixaill76/auto_ai_router/internal/reqbody/bodytest"
)

func TestRequestToChat_InputAudioURL(t *testing.T) {
	cases := []struct {
		mime   string
		format string
	}{
		{"audio/wav", "wav"},
		{"audio/mpeg", "mp3"},
		{"audio/mp4", "m4a"},
		{"audio/webm", "webm"},
		{"audio/ogg", "ogg"},
	}
	for _, tc := range cases {
		t.Run(tc.format, func(t *testing.T) {
			body := `{"model":"gpt-4o","input":[{"role":"user","content":[
				{"type":"text","text":"transcribe"},
				{"type":"input_audio","audio_url":"data:` + tc.mime + `;base64,QkFTRTY0"}
			]}]}`
			result, err := RequestToChat([]byte(body))
			require.NoError(t, err)

			var parsed map[string]interface{}
			require.NoError(t, json.Unmarshal(result, &parsed))
			content := parsed["messages"].([]interface{})[0].(map[string]interface{})["content"].([]interface{})
			require.Len(t, content, 2)
			part := content[1].(map[string]interface{})
			assert.Equal(t, "input_audio", part["type"])
			audio := part["input_audio"].(map[string]interface{})
			assert.Equal(t, "QkFTRTY0", audio["data"])
			assert.Equal(t, tc.format, audio["format"])
			assert.NotContains(t, part, "audio_url")
		})
	}
}

func TestRequestToChat_InputAudioURLMIMEAliases(t *testing.T) {
	cases := []struct {
		mime   string
		format string
	}{
		{"audio/x-wav", "wav"},
		{"audio/wave", "wav"},
		{"audio/vnd.wave", "wav"},
		{"audio/mp3", "mp3"},
		{"audio/x-mp3", "mp3"},
		{"audio/x-m4a", "m4a"},
		{"audio/m4a", "m4a"},
		{"AUDIO/X-WAV;codecs=1", "wav"},
	}
	for _, tc := range cases {
		t.Run(tc.mime, func(t *testing.T) {
			body := `{"model":"gpt-4o","input":[{"role":"user","content":[
				{"type":"input_audio","audio_url":"data:` + tc.mime + `;base64,QkFTRTY0"}
			]}]}`
			result, err := RequestToChat([]byte(body))
			require.NoError(t, err)

			var parsed map[string]interface{}
			require.NoError(t, json.Unmarshal(result, &parsed))
			content := parsed["messages"].([]interface{})[0].(map[string]interface{})["content"].([]interface{})
			require.Len(t, content, 1)
			part := content[0].(map[string]interface{})
			audio := part["input_audio"].(map[string]interface{})
			assert.Equal(t, "QkFTRTY0", audio["data"])
			assert.Equal(t, tc.format, audio["format"])
		})
	}
}

func TestRequestToChat_InputAudioURLInvalid(t *testing.T) {
	for _, audioURL := range []string{
		"https://example.com/a.wav",
		"data:audio/flac;base64,QkFTRTY0",
		"data:audio/wav,QkFTRTY0",
	} {
		body := `{"model":"gpt-4o","input":[{"role":"user","content":[
			{"type":"input_audio","audio_url":"` + audioURL + `"}
		]}]}`
		_, err := RequestToChat([]byte(body))
		var validationErr *converterutil.RequestValidationError
		require.ErrorAs(t, err, &validationErr, audioURL)
	}
}

func TestRequestToChat_VideoPartsRejected(t *testing.T) {
	parts := []string{
		`{"type":"input_video_reference","video_url":"https://example.com/a.mp4","execution":"client"}`,
		`{"type":"video_url","video_url":{"url":"https://example.com/a.mp4"}}`,
		`{"type":"input_video","video_url":"https://example.com/a.mp4"}`,
		`{"type":"video","source":{"type":"url","url":"https://example.com/a.mp4"}}`,
	}
	for _, part := range parts {
		body := `{"model":"gpt-4o","input":[{"role":"user","content":[` + part + `]}]}`
		_, err := RequestToChat([]byte(body))
		var validationErr *converterutil.RequestValidationError
		require.ErrorAs(t, err, &validationErr, part)
	}
}

func TestRequestToChat_VideoItemsAndToolRejected(t *testing.T) {
	inputs := []string{
		`[{"type":"input_video_reference","video_id":"vid_1","execution":"client"}]`,
		`[{"type":"video_metadata_call","call_id":"c1","execution":"client","video_id":"vid_1"}]`,
		`[{"type":"video_metadata_call_output","call_id":"c1","execution":"client","output":{"duration_seconds":6}}]`,
		`[{"type":"video_read_call","call_id":"c2","execution":"client","video_id":"vid_1","start_seconds":0,"end_seconds":6}]`,
		`[{"type":"video_read_call_output","call_id":"c2","execution":"client","output":[{"type":"input_text","text":"frame"}]}]`,
	}
	for _, input := range inputs {
		body := `{"model":"gpt-4o","input":` + input + `}`
		_, err := RequestToChat([]byte(body))
		var validationErr *converterutil.RequestValidationError
		require.ErrorAs(t, err, &validationErr, input)
	}

	body := `{"model":"gpt-4o","input":[{"role":"user","content":"read the video"}],
		"tools":[{"type":"video_read","execution":"client"}]}`
	_, err := RequestToChat([]byte(body))
	var validationErr *converterutil.RequestValidationError
	require.ErrorAs(t, err, &validationErr)
	assert.Contains(t, err.Error(), "video_read")
}

func TestPrepareCodexPassthrough_InputAudioLegacyForm(t *testing.T) {
	body := []byte(`{"model":"gpt-5","input":[{"type":"message","role":"user","content":[
		{"type":"input_text","text":"listen"},
		{"type":"input_audio","data":"QkFTRTY0","format":"mp3"}
	]}]}`)
	assertCodexPassthroughMatchesDecode(t, body)

	var parsed map[string]interface{}
	require.NoError(t, json.Unmarshal(PrepareCodexPassthrough(reqbody.Parse(body), false).Bytes(), &parsed))
	parts := parsed["input"].([]interface{})[0].(map[string]interface{})["content"].([]interface{})
	require.Len(t, parts, 2)
	audio := parts[1].(map[string]interface{})
	assert.Equal(t, "input_audio", audio["type"])
	assert.Equal(t, "data:audio/mpeg;base64,QkFTRTY0", audio["audio_url"])
	assert.NotContains(t, audio, "data")
	assert.NotContains(t, audio, "format")
	// The text part is untouched.
	assert.Equal(t, map[string]interface{}{"type": "input_text", "text": "listen"}, parts[0])
}

func TestPrepareCodexPassthrough_InputAudioAlreadyURL(t *testing.T) {
	body := []byte(`{"model":"gpt-5","input":[{"role":"user","content":[
		{"type":"input_audio","audio_url":"data:audio/wav;base64,QkFTRTY0"}
	]}]}`)
	got := PrepareCodexPassthrough(reqbody.Parse(body), false).Bytes()
	assert.Equal(t, string(body), string(got), "an input_audio part already in the audio_url form must be forwarded untouched")
}

func TestPrepareCodexPassthrough_InputAudioEscapedASCII(t *testing.T) {
	body := []byte(`{"model":"gpt-5","input":[{"role":"user","content":[
		{"type":"input_\u0061udio","data":"QkFTRTY0","format":"wav"}
	]}]}`)
	assertCodexPassthroughMatchesDecode(t, body)

	var parsed map[string]interface{}
	require.NoError(t, json.Unmarshal(PrepareCodexPassthrough(reqbody.Parse(body), false).Bytes(), &parsed))
	parts := parsed["input"].([]interface{})[0].(map[string]interface{})["content"].([]interface{})
	audio := parts[0].(map[string]interface{})
	assert.Equal(t, "data:audio/wav;base64,QkFTRTY0", audio["audio_url"])
}

func TestOutputItem_PreservesVideoFieldsOnRoundTrip(t *testing.T) {
	items := []string{
		`{"type":"video_metadata_call","id":"vm_1","call_id":"call_vm","execution":"client","video_id":"vid_1","start_seconds":0,"end_seconds":6,"modalities":["visual","audio"],"compression":"none","status":"completed"}`,
		`{"type":"video_metadata_call_output","call_id":"call_vm","execution":"client","output":{"duration_seconds":6,"modalities":["visual"]}}`,
		`{"type":"video_read_call","id":"vr_1","call_id":"call_vr","execution":"client","video_id":"vid_1","file_id":"file_1","start_seconds":1.5,"end_seconds":6,"frames":6,"modalities":["visual","audio"],"compression":"jpeg","status":"completed"}`,
		`{"type":"video_read_call_output","call_id":"call_vr","execution":"client","output":[{"type":"input_text","text":"frame-1"}]}`,
	}
	for _, raw := range items {
		var item OutputItem
		require.NoError(t, json.Unmarshal([]byte(raw), &item), raw)
		encoded, err := json.Marshal(item)
		require.NoError(t, err, raw)

		var want, got interface{}
		require.NoError(t, json.Unmarshal([]byte(raw), &want))
		require.NoError(t, json.Unmarshal(encoded, &got))
		assert.Equal(t, want, got, raw)
	}
}

func TestResponse_PreservesVideoOutputItems(t *testing.T) {
	body := `{"id":"resp_1","object":"response","created_at":1,"model":"gpt-6.3-astra","status":"completed",
		"output":[
			{"type":"video_metadata_call","id":"vm_1","call_id":"call_vm","execution":"client","video_id":"vid_1","start_seconds":0,"end_seconds":6,"status":"completed"},
			{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"It is a cat.","annotations":[]}]}
		]}`
	var resp Response
	require.NoError(t, json.Unmarshal([]byte(body), &resp))
	require.Len(t, resp.Output, 2)
	assert.Equal(t, "video_metadata_call", resp.Output[0].Type)
	assert.Equal(t, "call_vm", resp.Output[0].CallID)
	assert.Contains(t, resp.Output[0].Extra, "video_id")
	assert.Contains(t, resp.Output[0].Extra, "start_seconds")
	assert.Contains(t, resp.Output[0].Extra, "end_seconds")

	encoded, err := json.Marshal(&resp)
	require.NoError(t, err)
	var got map[string]interface{}
	require.NoError(t, json.Unmarshal(encoded, &got))
	output := got["output"].([]interface{})
	call := output[0].(map[string]interface{})
	assert.Equal(t, "video_metadata_call", call["type"])
	assert.Equal(t, "call_vm", call["call_id"])
	assert.Equal(t, "client", call["execution"])
	assert.Equal(t, "vid_1", call["video_id"])
	assert.Equal(t, float64(0), call["start_seconds"])
	assert.Equal(t, float64(6), call["end_seconds"])
	assert.Equal(t, "completed", call["status"])
}

func TestPrependHistoryToInput_PreservesVideoOutputItems(t *testing.T) {
	prevResponse := `{
		"id":"resp_1","object":"response","created_at":1,"model":"gpt-6.3-astra","status":"completed",
		"output":[
			{"type":"video_metadata_call","id":"vm_1","call_id":"call_vm","execution":"client","video_id":"vid_1","start_seconds":0,"end_seconds":6,"modalities":["visual"],"compression":"none","status":"completed"},
			{"type":"video_metadata_call_output","call_id":"call_vm","execution":"client","output":{"duration_seconds":6}},
			{"type":"video_read_call","id":"vr_1","call_id":"call_vr","execution":"client","video_id":"vid_1","start_seconds":0,"end_seconds":6,"frames":6,"modalities":["visual","audio"],"compression":"jpeg","status":"completed"},
			{"type":"video_read_call_output","call_id":"call_vr","execution":"client","output":[{"type":"input_text","text":"frame-data"}]},
			{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"A cat jumps.","annotations":[]}]}
		]}`
	var prev Response
	require.NoError(t, json.Unmarshal([]byte(prevResponse), &prev))

	body := []byte(`{"model":"gpt-6.3-astra","input":[{"role":"user","content":"what happens next?"}]}`)
	restored, err := bodytest.Bytes2(PrependHistoryToInput(reqbody.Parse(body), nil, prev.Output))
	require.NoError(t, err)

	var parsed map[string]interface{}
	require.NoError(t, json.Unmarshal(restored, &parsed))
	input := parsed["input"].([]interface{})
	require.Len(t, input, 6)

	var prevParsed map[string]interface{}
	require.NoError(t, json.Unmarshal([]byte(prevResponse), &prevParsed))
	prevOutput := prevParsed["output"].([]interface{})
	for i := 0; i < 4; i++ {
		assert.Equal(t, prevOutput[i], input[i], "history item %d must be replayed unchanged", i)
	}
	msg := input[4].(map[string]interface{})
	assert.Equal(t, "assistant", msg["role"])
	user := input[5].(map[string]interface{})
	assert.Equal(t, "user", user["role"])
}

func TestPrependHistoryToInput_PreservesVideoInputItems(t *testing.T) {
	history := json.RawMessage(`[
		{"type":"video_metadata_call_output","call_id":"call_vm","execution":"client","output":{"duration_seconds":6}},
		{"type":"video_read_call_output","call_id":"call_vr","execution":"client","output":[{"type":"input_text","text":"frame-data"}]},
		{"role":"user","content":"next question"}
	]`)
	body := []byte(`{"model":"gpt-6.3-astra","input":[{"role":"user","content":"follow up"}]}`)
	restored, err := bodytest.Bytes2(PrependHistoryToInput(reqbody.Parse(body), history, nil))
	require.NoError(t, err)

	var parsed map[string]interface{}
	require.NoError(t, json.Unmarshal(restored, &parsed))
	input := parsed["input"].([]interface{})
	require.Len(t, input, 4)

	var want []interface{}
	require.NoError(t, json.Unmarshal(history, &want))
	assert.Equal(t, want[0], input[0])
	assert.Equal(t, want[1], input[1])
	assert.Equal(t, want[2], input[2])
}

func TestExtractInputArray_PreservesVideoItemsRaw(t *testing.T) {
	body := []byte(`{"model":"gpt-6.3-astra","input":[
		{"type":"video_read_call_output","call_id":"call_vr","execution":"client","output":[{"type":"input_text","text":"frame-data"}]},
		{"role":"user","content":"next"}
	]}`)
	extracted := ExtractInputArray(reqbody.Parse(body))
	require.NotEmpty(t, extracted)

	var got []interface{}
	require.NoError(t, json.Unmarshal(extracted, &got))
	var want map[string]interface{}
	require.NoError(t, json.Unmarshal(body, &want))
	assert.Equal(t, want["input"], got)
}

func TestRequestToChat_InputAudioNestedLegacyShape(t *testing.T) {
	body := `{"model":"gpt-4o","input":[{"role":"user","content":[
		{"type":"input_audio","input_audio":{"data":"QkFTRTY0","format":"wav"}}
	]}]}`
	result, err := RequestToChat([]byte(body))
	require.NoError(t, err)

	var parsed map[string]interface{}
	require.NoError(t, json.Unmarshal(result, &parsed))
	messages := parsed["messages"].([]interface{})
	part := messages[0].(map[string]interface{})["content"].([]interface{})[0].(map[string]interface{})
	audio := part["input_audio"].(map[string]interface{})
	assert.Equal(t, "QkFTRTY0", audio["data"])
	assert.Equal(t, "wav", audio["format"])
}

func TestRequestToChat_InputAudioTopLevelLegacyItem(t *testing.T) {
	body := `{"model":"gpt-4o","input":[
		{"type":"input_audio","input_audio":{"data":"QkFTRTY0","format":"mp3"}}
	]}`
	result, err := RequestToChat([]byte(body))
	require.NoError(t, err)

	var parsed map[string]interface{}
	require.NoError(t, json.Unmarshal(result, &parsed))
	messages := parsed["messages"].([]interface{})
	require.Len(t, messages, 1)
	msg := messages[0].(map[string]interface{})
	assert.Equal(t, "user", msg["role"])
	part := msg["content"].([]interface{})[0].(map[string]interface{})
	audio := part["input_audio"].(map[string]interface{})
	assert.Equal(t, "QkFTRTY0", audio["data"])
	assert.Equal(t, "mp3", audio["format"])
}

func TestPrepareCodexPassthrough_InputAudioNestedLegacyForm(t *testing.T) {
	body := []byte(`{"model":"gpt-5","input":[{"type":"message","role":"user","content":[
		{"type":"input_text","text":"listen"},
		{"type":"input_audio","input_audio":{"data":"QkFTRTY0","format":"wav"}}
	]}]}`)
	assertCodexPassthroughMatchesDecode(t, body)

	var parsed map[string]interface{}
	require.NoError(t, json.Unmarshal(PrepareCodexPassthrough(reqbody.Parse(body), false).Bytes(), &parsed))
	parts := parsed["input"].([]interface{})[0].(map[string]interface{})["content"].([]interface{})
	audio := parts[1].(map[string]interface{})
	assert.Equal(t, "data:audio/wav;base64,QkFTRTY0", audio["audio_url"])
	assert.NotContains(t, audio, "input_audio")
	assert.NotContains(t, audio, "data")
	assert.NotContains(t, audio, "format")
}

func TestPrepareCodexPassthrough_TopLevelInputAudio(t *testing.T) {
	const audio = `{"type":"input_audio","audio_url":"data:audio/mpeg;base64,QkFTRTY0"}`
	const file = `{"type":"input_audio","file_id":"file_1"}`
	const before = `{"role":"user","content":"listen"}`
	const after = `{"role":"user","content":"transcribe"}`
	for _, tc := range []struct{ name, input, part string }{
		{"nested", `{"type":"input_audio","input_audio":{"data":"QkFTRTY0","format":"mp3"}}`, audio},
		{"flat", `{"type":"input_audio","data":"QkFTRTY0","format":"mp3"}`, audio},
		{"data URL", audio, audio},
		{"file", file, file},
	} {
		t.Run(tc.name, func(t *testing.T) {
			message := `{"role":"user","content":[` + tc.part + `]}`
			for _, test := range []struct{ input, want string }{
				{tc.input, `[` + message + `]`},
				{`[` + before + `,` + tc.input + `,` + after + `]`, `[` + before + `,` + message + `,` + after + `]`},
			} {
				body := []byte(`{"model":"gpt-5","input":` + test.input + `}`)
				assertCodexPassthroughMatchesDecode(t, body)
				got := PrepareCodexPassthrough(reqbody.Parse(body), false).Bytes()
				require.JSONEq(t, `{"model":"gpt-5","input":`+test.want+`}`, string(got))
				assert.Equal(t, got, PrepareCodexPassthrough(reqbody.Parse(got), false).Bytes())
			}
		})
	}
}

func TestToolMediaIsNotSerializedAsText(t *testing.T) {
	for _, kind := range []string{"input_audio", "video_url", "input_video", "input_video_reference", "video"} {
		part := `[{"type":"` + kind + `"}]`
		_, err := RequestToChat([]byte(`{"input":[{"type":"function_call_output","call_id":"c","output":` + part + `}]}`))
		var validationErr *converterutil.RequestValidationError
		require.ErrorAs(t, err, &validationErr, kind)
		_, err = ChatRequestToResponses([]byte(`{"messages":[{"role":"tool","tool_call_id":"c","content":` + part + `}]}`))
		require.ErrorAs(t, err, &validationErr, kind)
	}
}
