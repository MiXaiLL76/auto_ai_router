package queries

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The review's own scenario: a JSON number where the doc also allows it ("budgets, 15s or seconds") must
// not fail the whole row's decode the way a plain *string field used to.
func TestDurationFieldAcceptsAQuotedStringOrABareNumber(t *testing.T) {
	var quoted GenericLiteLLMParams
	require.NoError(t, json.Unmarshal([]byte(`{"air_response_header_timeout":"15s"}`), &quoted))
	require.NotNil(t, quoted.AirResponseHeaderTimeout)
	assert.Equal(t, DurationField("15s"), *quoted.AirResponseHeaderTimeout)

	var number GenericLiteLLMParams
	require.NoError(t, json.Unmarshal([]byte(`{"air_response_header_timeout":15}`), &number))
	require.NotNil(t, number.AirResponseHeaderTimeout)
	assert.Equal(t, DurationField("15"), *number.AirResponseHeaderTimeout,
		"a bare number must decode, not fail json.Unmarshal for the whole row")

	var fraction GenericLiteLLMParams
	require.NoError(t, json.Unmarshal([]byte(`{"air_commit_deadline":2.5}`), &fraction))
	require.NotNil(t, fraction.AirCommitDeadline)
	assert.Equal(t, DurationField("2.5"), *fraction.AirCommitDeadline)
}

// A shape that is neither a string nor a number (here, the row's own mistake - an object) must leave the
// field unset and the row's OTHER fields intact, not fail json.Unmarshal for the whole row the way the
// plain *string type did (and which, through pgx, used to cost a whole sync its DB models - see
// DurationField's own doc).
func TestDurationFieldLeavesAnUnknownShapeUnsetWithoutFailingTheRow(t *testing.T) {
	var p GenericLiteLLMParams
	require.NoError(t, json.Unmarshal([]byte(`{"air_response_header_timeout":{"unexpected":true},"air_weight":7}`), &p))
	// encoding/json allocates the pointer target before calling UnmarshalJSON on a non-null value, so the
	// field is a pointer to the empty string rather than nil - applyAirModelParams's own `*d.src == ""`
	// check already treats that exactly like "absent" (see model_table.go), so this is still unset in the
	// sense that matters: no bad duration from an unrecognized shape ever reaches ParseDurationOrSeconds.
	if assert.NotNil(t, p.AirResponseHeaderTimeout) {
		assert.Equal(t, DurationField(""), *p.AirResponseHeaderTimeout)
	}
	require.NotNil(t, p.AirWeight)
	assert.Equal(t, 7, *p.AirWeight)
}

func TestDurationFieldAbsentOrNullStaysNil(t *testing.T) {
	var absent GenericLiteLLMParams
	require.NoError(t, json.Unmarshal([]byte(`{}`), &absent))
	assert.Nil(t, absent.AirDrainTimeout)

	var null GenericLiteLLMParams
	require.NoError(t, json.Unmarshal([]byte(`{"air_drain_timeout":null}`), &null))
	assert.Nil(t, null.AirDrainTimeout)
}

// The same type on the credential side (CredentialLiteLLMInfo), the other half of the contract.
func TestDurationFieldOnCredentialInfoAcceptsABareNumber(t *testing.T) {
	var info CredentialLiteLLMInfo
	require.NoError(t, json.Unmarshal([]byte(`{"air_attempt_timeout_ban":30}`), &info))
	require.NotNil(t, info.AirAttemptTimeoutBan)
	assert.Equal(t, DurationField("30"), *info.AirAttemptTimeoutBan)
}
