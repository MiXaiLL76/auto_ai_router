package thoughtsig

import (
	"encoding/base64"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestLatestFromChatToolCallID(t *testing.T) {
	sig := []byte("vertex-signature-1")
	id := converterutil.EncodeToolCallIDWithSignature("call_1", sig)
	body := []byte(`{"model":"gemini-3.6-flash","messages":[` +
		`{"role":"user","content":"hi"},` +
		`{"role":"assistant","content":null,"tool_calls":[{"id":"` + id + `","type":"function","function":{"name":"f","arguments":"{}"}}]},` +
		`{"role":"tool","tool_call_id":"` + id + `","content":"ok"}]}`)
	latest := Latest(body)
	require.NotNil(t, latest)
	assert.Equal(t, sig, latest.Value)
}

func TestLatestFromProviderSpecificFields(t *testing.T) {
	sig := []byte("gemini-api-signature")
	encoded := base64.StdEncoding.EncodeToString(sig)
	body := []byte(`{"model":"gemini-3.6-flash","messages":[{"role":"assistant","tool_calls":[{"id":"call_1","type":"function",` +
		`"provider_specific_fields":{"thought_signature":"` + encoded + `"},"function":{"name":"f","arguments":"{}"}}]}]}`)
	latest := Latest(body)
	require.NotNil(t, latest)
	assert.Equal(t, sig, latest.Value)
}

func TestLatestFromThoughtSignaturesArray(t *testing.T) {
	first := base64.StdEncoding.EncodeToString([]byte("first"))
	second := base64.StdEncoding.EncodeToString([]byte("second"))
	body := []byte(`{"messages":[{"role":"assistant","content":"answer","provider_specific_fields":{"thought_signatures":[` +
		`{"start":0,"end":6,"signature":"` + first + `"},` +
		`{"start":6,"end":12,"signature":"` + second + `"}]}}]}`)
	latest := Latest(body)
	require.NotNil(t, latest)
	assert.Equal(t, []byte("second"), latest.Value, "the last signature in the array is the latest")
}

func TestLatestFromResponsesOutputText(t *testing.T) {
	sig := base64.StdEncoding.EncodeToString([]byte("responses-sig"))
	body := []byte(`{"model":"gemini-4-argon","input":[{"role":"assistant","content":[` +
		`{"type":"output_text","text":"x","thought_signature":"` + sig + `"}]}]}`)
	latest := Latest(body)
	require.NotNil(t, latest)
	assert.Equal(t, []byte("responses-sig"), latest.Value)
}

func TestLatestFromResponsesCallID(t *testing.T) {
	sig := []byte("call-sig")
	callID := converterutil.EncodeToolCallIDWithSignature("call_2", sig)
	body := []byte(`{"model":"gemini-3.6-flash","input":[` +
		`{"type":"function_call","call_id":"` + callID + `","name":"f","arguments":"{}"},` +
		`{"type":"function_call_output","call_id":"` + callID + `","output":"ok"}]}`)
	latest := Latest(body)
	require.NotNil(t, latest)
	assert.Equal(t, sig, latest.Value)
}

func TestLatestPicksTheLastSignatureInDocumentOrder(t *testing.T) {
	older := []byte("older")
	newer := []byte("newer")
	olderID := converterutil.EncodeToolCallIDWithSignature("call_1", older)
	newerID := converterutil.EncodeToolCallIDWithSignature("call_2", newer)
	body := []byte(`{"messages":[` +
		`{"role":"assistant","tool_calls":[{"id":"` + olderID + `","type":"function","function":{"name":"a","arguments":"{}"}}]},` +
		`{"role":"tool","tool_call_id":"` + olderID + `","content":"r"},` +
		`{"role":"assistant","tool_calls":[{"id":"` + newerID + `","type":"function","function":{"name":"b","arguments":"{}"}}]}]}`)
	latest := Latest(body)
	require.NotNil(t, latest)
	assert.Equal(t, newer, latest.Value)
}

func TestLatestIgnoresDummyValidatorAndPlainIDs(t *testing.T) {
	for _, body := range []string{
		`{"messages":[{"role":"assistant","tool_calls":[{"id":"call_1","type":"function","provider_specific_fields":{"skip_thought_signature_validator":true},"function":{"name":"f","arguments":"{}"}}]}]}`,
		`{"messages":[{"role":"assistant","tool_calls":[{"id":"call_1","type":"function","provider_specific_fields":{"thought_signature":"skip_thought_signature_validator"},"function":{"name":"f","arguments":"{}"}}]}]}`,
		`{"messages":[{"role":"user","content":"hello"}]}`,
	} {
		assert.Nil(t, Latest([]byte(body)), body)
	}
}

func TestIDSignature(t *testing.T) {
	id := converterutil.EncodeToolCallIDWithSignature("call_1", []byte("sig"))
	assert.Equal(t, []byte("sig"), IDSignature(id))
	assert.Nil(t, IDSignature("call_1"))
	assert.Nil(t, IDSignature("call_1"+converterutil.ThoughtSignatureSeparator+"!!!"))
}

func TestKeyIsStable(t *testing.T) {
	assert.Equal(t, Key([]byte("abc")), Key([]byte("abc")))
	assert.NotEqual(t, Key([]byte("abc")), Key([]byte("abd")))
	assert.Len(t, Key([]byte("abc")), 64)
}

// A later duplicate member replaces the earlier one during JSON decoding: a
// signature inside the discarded earlier value must not pin the request.
func TestLatestIgnoresSignatureInDiscardedDuplicateMember(t *testing.T) {
	body := []byte(`{"messages":[{"provider_specific_fields":{"thought_signature":"c2lnLWE="},"provider_specific_fields":{}}]}`)
	assert.Nil(t, Latest(body), "the later empty member replaces the earlier signature-bearing one")
}

// A signature spelled with JSON escapes is still recognized: the raw-byte
// pre-check must not skip a body that decodes to a signature field.
func TestLatestRecognizesEscapedSignatureFieldName(t *testing.T) {
	sig := []byte("sig-a")
	encoded := base64.StdEncoding.EncodeToString(sig)
	// "thought\u005fsignature" decodes to "thought_signature".
	body := []byte(`{"messages":[{"provider_specific_fields":{"thought\u005fsignature":"` + encoded + `"}}]}`)
	latest := Latest(body)
	require.NotNil(t, latest)
	assert.Equal(t, sig, latest.Value)
}

func TestLatestRecognizesEscapedIDSeparator(t *testing.T) {
	sig := []byte("sig-a")
	// "__thought__" with an escaped underscore in the id.
	id := "call_1\\u005f_thought__" + base64.RawURLEncoding.EncodeToString(sig)
	body := []byte(`{"messages":[{"tool_calls":[{"id":"` + id + `","type":"function"}]}]}`)
	latest := Latest(body)
	require.NotNil(t, latest)
	assert.Equal(t, sig, latest.Value)
}
