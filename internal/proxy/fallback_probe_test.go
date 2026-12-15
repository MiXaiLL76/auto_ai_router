package proxy

import (
	"errors"
	"io"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

// stepReader returns its chunks one per Read and then the error it was given.
// A test uses it to control exactly what one Read of the probe returns.
type stepReader struct {
	chunks [][]byte
	err    error
}

func (r *stepReader) Read(p []byte) (int, error) {
	if len(r.chunks) == 0 {
		if r.err != nil {
			return 0, r.err
		}
		return 0, io.EOF
	}
	chunk := r.chunks[0]
	r.chunks = r.chunks[1:]
	n := copy(p, chunk)
	if n < len(chunk) {
		r.chunks = append([][]byte{chunk[n:]}, r.chunks...)
	}
	return n, nil
}

func (r *stepReader) Close() error { return nil }

// wrappedEOF stands in for a body wrapped by a decompressor or another reader:
// it reports the end of the stream as an error that wraps io.EOF rather than
// io.EOF itself.
type wrappedEOF struct{}

func (wrappedEOF) Error() string { return "read tcp: " + io.EOF.Error() }
func (wrappedEOF) Unwrap() error { return io.EOF }

func TestProbeFallbackJSONBodyReadsAShortRefusalEndingInAWrappedEOF(t *testing.T) {
	// errors.Is, not ==: a decompressing or otherwise wrapped body ends with an
	// error that wraps io.EOF. A strict compare would read the whole refusal
	// and still answer "not a JSON body", so it would never be cached.
	body := `{"error":{"code":"content_filter","message":"Blocked by content policy"}}`
	source := &stepReader{chunks: [][]byte{[]byte(body)}, err: wrappedEOF{}}

	got, stream := probeFallbackJSONBody(t.Context(), source, maxRetryBodyScan)

	require.Equal(t, body, string(got))
	require.NotNil(t, stream, "the stream must still be usable after the probe")
}

func TestProbeFallbackJSONBodyReadsAShortRefusalEndingInEOF(t *testing.T) {
	body := `{"error":{"code":"content_filter","message":"Blocked"}}`
	got, stream := probeFallbackJSONBody(t.Context(), &stepReader{chunks: [][]byte{[]byte(body)}, err: io.EOF}, maxRetryBodyScan)

	require.Equal(t, body, string(got))
	require.NotNil(t, stream)
}

func TestProbeFallbackJSONBodyLeavesAnSSEStreamAlone(t *testing.T) {
	// A stream whose first non-space byte is not JSON is not a refusal under a
	// wrong content type: the probe returns at once and leaves every byte to
	// the stream reader.
	source := &stepReader{chunks: [][]byte{[]byte("data: {\"id\":\"gen-1\"}\n\n")}}
	got, stream := probeFallbackJSONBody(t.Context(), source, maxRetryBodyScan)

	require.Nil(t, got)
	replayed, err := io.ReadAll(stream)
	require.NoError(t, err)
	require.Equal(t, "data: {\"id\":\"gen-1\"}\n\n", string(replayed))
}

func TestProbeFallbackJSONBodyRefusesAnOversizedBody(t *testing.T) {
	// The body is longer than the scan bound, so it is not a refusal the router
	// can classify; the probe reports nothing and loses none of the bytes.
	body := `{"error":{"message":"` + strings.Repeat("a", maxRetryBodyScan) + `"}}`
	got, stream := probeFallbackJSONBody(t.Context(), &stepReader{chunks: [][]byte{[]byte(body)}}, maxRetryBodyScan)

	require.Nil(t, got)
	replayed, err := io.ReadAll(stream)
	require.NoError(t, err)
	require.Equal(t, body, string(replayed), "the probe must not drop bytes of an oversized body")
}

func TestProbeFallbackJSONBodyReplaysAPrefixThatArrivedSlowly(t *testing.T) {
	// The refusal arrives in two reads and the second one lands after the
	// probe's own deadline: the first bytes are replayed to the stream and the
	// read still in flight is joined by fallbackProbeStream.Read.
	body := `{"error":{"code":"content_filter","message":"Blocked by content policy"}}`
	source := &slowChunkReader{first: []byte(body[:10]), rest: []byte(body[10:]), delay: 3 * fallbackRefusalProbeTimeout}

	got, stream := probeFallbackJSONBody(t.Context(), source, maxRetryBodyScan)

	require.Nil(t, got, "the deadline passed before the body was complete")
	replayed, err := io.ReadAll(stream)
	require.NoError(t, err)
	require.Equal(t, body, string(replayed), "the prefix and the rest must both reach the client")
}

// slowChunkReader serves first, waits, then serves rest.
type slowChunkReader struct {
	first, rest []byte
	delay       time.Duration
	readFirst   bool
	waited      bool
}

func (r *slowChunkReader) Read(p []byte) (int, error) {
	if !r.readFirst {
		r.readFirst = true
		n := copy(p, r.first)
		r.first = r.first[n:]
		return n, nil
	}
	if !r.waited {
		r.waited = true
		time.Sleep(r.delay)
	}
	if len(r.rest) == 0 {
		return 0, io.EOF
	}
	n := copy(p, r.rest)
	r.rest = r.rest[n:]
	return n, nil
}

func (r *slowChunkReader) Close() error { return nil }

func TestProbeFallbackJSONBodyReportsAReadErrorWithoutPretending(t *testing.T) {
	// A real transport failure is not an end of body: nothing is returned for
	// classification, and the error stays for the stream reader.
	readErr := errors.New("connection reset")
	got, stream := probeFallbackJSONBody(t.Context(), &stepReader{
		chunks: [][]byte{[]byte(`{"error":`)}, err: readErr,
	}, maxRetryBodyScan)

	require.Nil(t, got)
	_, err := io.ReadAll(stream)
	require.ErrorIs(t, err, readErr)
}

func TestProbeFallbackJSONBodyKeepsBytesWhenTheSourceErrorsMidBody(t *testing.T) {
	readErr := errors.New("boom")
	body := `{"error":{"code":"content_filter"`
	source := &stepReader{chunks: [][]byte{[]byte(body)}, err: readErr}

	got, stream := probeFallbackJSONBody(t.Context(), source, maxRetryBodyScan)
	require.Nil(t, got)
	replayed, err := io.ReadAll(stream)
	require.ErrorIs(t, err, readErr)
	require.Equal(t, body, string(replayed))
}
