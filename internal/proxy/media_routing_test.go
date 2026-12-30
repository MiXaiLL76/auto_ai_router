package proxy

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter/responses"
	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	"github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
	"github.com/mixaill76/auto_ai_router/internal/responsestore"
)

func boolPtr(b bool) *bool { return &b }

// mediaTestProvider is an upstream that counts calls and records the request
// bodies it receives (one entry per request).
type mediaTestProvider struct {
	server *httptest.Server
	calls  atomic.Int32
	bodies chan []byte
}

func newMediaTestProvider(t *testing.T) *mediaTestProvider {
	t.Helper()
	p := &mediaTestProvider{bodies: make(chan []byte, 16)}
	p.server = newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		p.calls.Add(1)
		var buf []byte
		if r.Body != nil {
			buf = make([]byte, 0, 1024)
			tmp := make([]byte, 4096)
			for {
				n, err := r.Body.Read(tmp)
				buf = append(buf, tmp[:n]...)
				if err != nil {
					break
				}
			}
		}
		select {
		case p.bodies <- buf:
		default:
		}
		w.Header().Set("Content-Type", "application/json")
		if strings.HasSuffix(r.URL.Path, "/responses") {
			_, _ = w.Write([]byte(`{"id":"resp_1","object":"response","created_at":1,"model":"gpt-6.3-astra","status":"completed","output":[{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"ok","annotations":[]}]}],"usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}`))
			return
		}
		_, _ = w.Write([]byte(chatCompletionOKBody("id-ok", "ok")))
	}))
	t.Cleanup(p.server.Close)
	return p
}

// mediaCapabilities builds a proxy whose model "gpt-6.3-astra" is served by
// the given (credential, capability flags) pairs, either from static
// config (models[] with credential) or through UpdateDBModels.
type mediaCapabilities struct {
	credential  string
	provider    *mediaTestProvider
	audioInput  *bool
	videoClient *bool
	videoServer *bool
}

func newMediaCapabilityProxy(t *testing.T, caps []mediaCapabilities, sticky bool) *Proxy {
	t.Helper()
	builder := NewTestProxyBuilder().
		WithMasterKey("master-key").
		WithMaxProviderRetries(1)
	if sticky {
		builder = builder.WithSessionSticky(5 * time.Minute)
	}
	creds := make([]config.CredentialConfig, 0, len(caps))
	for _, c := range caps {
		creds = append(creds, directDenylistCredential(c.credential, c.provider.server.URL))
	}
	builder = builder.WithCredentials(creds...)
	rows := make([]config.ModelRPMConfig, 0, len(caps))
	for _, c := range caps {
		rows = append(rows, config.ModelRPMConfig{
			Name:                "gpt-6.3-astra",
			Credential:          c.credential,
			RPM:                 100,
			TPM:                 -1,
			SupportsAudioInput:  c.audioInput,
			SupportsVideoClient: c.videoClient,
			SupportsVideoServer: c.videoServer,
		})
	}
	mm := models.New(builder.config.Logger, 100, nil)
	mm.UpdateDBModels(rows, builder.config.Credentials, builder.config.Credentials)
	prx := builder.WithModelManager(mm).Build()
	return prx
}

func mediaPost(prx *Proxy, path, body string) *httptest.ResponseRecorder {
	req := httptest.NewRequest(http.MethodPost, path, strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	prx.ProxyRequest(rec, req)
	return rec
}

func TestDetectMediaNeeds(t *testing.T) {
	cases := []struct {
		name string
		body string
		want mediaNeeds
	}{
		{
			name: "plain chat",
			body: `{"model":"m","messages":[{"role":"user","content":"hi"}]}`,
		},
		{
			name: "chat input_audio",
			body: `{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"listen"},{"type":"input_audio","input_audio":{"data":"QkFTRTY0","format":"wav"}}]}]}`,
			want: mediaNeeds{audio: true},
		},
		{
			name: "responses input_audio part in content",
			body: `{"model":"m","input":[{"role":"user","content":[{"type":"input_audio","audio_url":"data:audio/wav;base64,QkFTRTY0"}]}]}`,
			want: mediaNeeds{audio: true},
		},
		{
			name: "responses input_audio top-level item",
			body: `{"model":"m","input":[{"type":"input_audio","audio_url":"data:audio/wav;base64,QkFTRTY0"}]}`,
			want: mediaNeeds{audio: true},
		},
		{
			name: "responses video_url content part",
			body: `{"model":"m","input":[{"role":"user","content":[{"type":"video_url","video_url":{"url":"https://example.com/a.mp4"}}]}]}`,
			want: mediaNeeds{videoInputClient: true},
		},
		{
			name: "chat video_url content part",
			body: `{"model":"m","messages":[{"role":"user","content":[{"type":"video_url","video_url":{"url":"https://example.com/a.mp4"}}]}]}`,
			want: mediaNeeds{videoInputClient: true},
		},
		{
			name: "responses input_video content part",
			body: `{"model":"m","input":[{"role":"user","content":[{"type":"input_video","video_url":"https://example.com/a.mp4"}]}]}`,
			want: mediaNeeds{videoInputClient: true},
		},
		{
			name: "video_read tool without execution is client",
			body: `{"model":"m","input":"what is in the clip?","tools":[{"type":"video_read"}]}`,
			want: mediaNeeds{videoReadClient: true},
		},
		{
			name: "video_read tool execution client",
			body: `{"model":"m","input":"what is in the clip?","tools":[{"type":"video_read","execution":"client"}]}`,
			want: mediaNeeds{videoReadClient: true},
		},
		{
			name: "video_read tool execution server",
			body: `{"model":"m","input":"what is in the clip?","tools":[{"type":"video_read","execution":"server"}]}`,
			want: mediaNeeds{videoServer: true},
		},
		{
			name: "input_video_reference without execution is client",
			body: `{"model":"m","input":[{"type":"input_video_reference","video_id":"vid_1"}]}`,
			want: mediaNeeds{videoReadClient: true},
		},
		{
			name: "input_video_reference execution server",
			body: `{"model":"m","input":[{"type":"input_video_reference","video_id":"vid_1","execution":"server"}]}`,
			want: mediaNeeds{videoServer: true},
		},
		{
			name: "video_metadata_call in history",
			body: `{"model":"m","input":[{"type":"video_metadata_call","call_id":"c1","execution":"client","video_id":"vid_1","start_seconds":0,"end_seconds":6}]}`,
			want: mediaNeeds{videoReadClient: true},
		},
		{
			name: "video_metadata_call_output in history",
			body: `{"model":"m","input":[{"type":"video_metadata_call_output","call_id":"c1","execution":"client","output":{"duration_seconds":6}}]}`,
			want: mediaNeeds{videoReadClient: true},
		},
		{
			name: "video_read_call in history",
			body: `{"model":"m","input":[{"type":"video_read_call","call_id":"c2","execution":"client","video_id":"vid_1","start_seconds":1,"end_seconds":6,"frames":6,"modalities":["visual"],"compression":"jpeg","status":"completed"}]}`,
			want: mediaNeeds{videoReadClient: true},
		},
		{
			name: "video_read_call_output in history",
			body: `{"model":"m","input":[{"type":"video_read_call_output","call_id":"c2","execution":"client","output":[{"type":"input_text","text":"frame"}]}]}`,
			want: mediaNeeds{videoReadClient: true},
		},
		{
			name: "video_read_call_output execution server",
			body: `{"model":"m","input":[{"type":"video_read_call_output","call_id":"c2","execution":"server","output":[{"type":"input_text","text":"frame"}]}]}`,
			want: mediaNeeds{videoServer: true},
		},
		{
			name: "audio and video_read client together",
			body: `{"model":"m","input":[{"role":"user","content":[{"type":"input_audio","audio_url":"data:audio/wav;base64,QkFTRTY0"}]}],"tools":[{"type":"video_read","execution":"client"}]}`,
			want: mediaNeeds{audio: true, videoReadClient: true},
		},
		{
			name: "escaped ASCII audio type",
			body: `{"model":"m","input":[{"role":"user","content":[{"type":"input_\u0061udio","audio_url":"data:audio/wav;base64,QkFTRTY0"}]}]}`,
			want: mediaNeeds{audio: true},
		},
		{
			name: "escaped ASCII video tool type",
			body: `{"model":"m","input":"clip?","tools":[{"type":"video_\u0072ead","execution":"client"}]}`,
			want: mediaNeeds{videoReadClient: true},
		},
		{
			name: "nested tool_result content audio",
			body: `{"model":"m","messages":[{"role":"user","content":[{"type":"tool_result","content":[{"type":"input_audio","input_audio":{"data":"QkFTRTY0","format":"wav"}}]}]}]}`,
			want: mediaNeeds{audio: true},
		},
		{
			name: "function_call_output array output with audio",
			body: `{"model":"m","input":[{"type":"function_call_output","call_id":"c","output":[{"type":"input_audio","audio_url":"data:audio/wav;base64,QkFTRTY0"}]}]}`,
			want: mediaNeeds{audio: true, toolOutputAudio: true},
		},
		{
			name: "chat tool role content array audio",
			body: `{"model":"m","messages":[{"role":"tool","tool_call_id":"c","content":[{"type":"input_audio","input_audio":{"data":"QkFTRTY0","format":"wav"}}]}]}`,
			want: mediaNeeds{audio: true},
		},
		{
			name: "messages video content block",
			body: `{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"describe"},{"type":"video","source":{"type":"url","url":"https://example.com/a.mp4"}}]}]}`,
			want: mediaNeeds{videoInputClient: true},
		},
		{
			name: "video_read function tool (not a video_read tool) is ignored",
			body: `{"model":"m","input":"clip?","tools":[{"type":"function","name":"video_read","parameters":{"type":"object"}}]}`,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, detectMediaNeeds(reqbody.Parse([]byte(tc.body))))
		})
	}
}

// The router excludes the credential that declared supports_audio_input: false
// before selection and routes the audio request to the one that accepts it.
func TestMediaRouting_ExcludesCredentialWithoutAudioBeforeSelection(t *testing.T) {
	openai := newMediaTestProvider(t)
	azure := newMediaTestProvider(t)
	prx := newMediaCapabilityProxy(t, []mediaCapabilities{
		{credential: "openai", provider: openai, audioInput: boolPtr(true), videoClient: boolPtr(true), videoServer: boolPtr(true)},
		{credential: "azure", provider: azure, audioInput: boolPtr(false), videoClient: boolPtr(false), videoServer: boolPtr(false)},
	}, false)

	body := `{"model":"gpt-6.3-astra","messages":[{"role":"user","content":[{"type":"text","text":"listen"},{"type":"input_audio","input_audio":{"data":"QkFTRTY0","format":"wav"}}]}]}`
	// Make azure the preferred one for this call by spacing the candidates: both
	// are at the same priority, so the round-robin could pick either; run a few
	// times and require azure never receives the request.
	for i := 0; i < 4; i++ {
		rec := mediaPost(prx, "/v1/chat/completions", body)
		require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	}
	assert.Zero(t, azure.calls.Load(), "a credential with supports_audio_input: false must never receive an audio request")
	assert.Equal(t, int32(4), openai.calls.Load())
}

// The same for client-mode video: supports_video_client: false excludes the
// credential before selection.
func TestMediaRouting_ExcludesCredentialWithoutVideoClient(t *testing.T) {
	openai := newMediaTestProvider(t)
	azure := newMediaTestProvider(t)
	prx := newMediaCapabilityProxy(t, []mediaCapabilities{
		{credential: "openai", provider: openai, audioInput: boolPtr(true), videoClient: boolPtr(true), videoServer: boolPtr(true)},
		{credential: "azure", provider: azure, audioInput: boolPtr(false), videoClient: boolPtr(false), videoServer: boolPtr(false)},
	}, false)

	body := `{"model":"gpt-6.3-astra","input":[{"role":"user","content":[{"type":"input_text","text":"what is in this clip?"},{"type":"video_url","video_url":{"url":"https://example.com/a.mp4"}}]}],"tools":[{"type":"video_read","execution":"client"}]}`
	for i := 0; i < 4; i++ {
		rec := mediaPost(prx, "/v1/responses", body)
		require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	}
	assert.Zero(t, azure.calls.Load(), "a credential with supports_video_client: false must never receive a client-mode video request")
	assert.Equal(t, int32(4), openai.calls.Load())
}

// A credential whose supports_video_client is unset (nil) is not excluded: the
// flag is only a restriction when explicitly false.
func TestMediaRouting_UnsetFlagDoesNotExclude(t *testing.T) {
	unset := newMediaTestProvider(t)
	prx := newMediaCapabilityProxy(t, []mediaCapabilities{
		{credential: "unset", provider: unset},
	}, false)

	body := `{"model":"gpt-6.3-astra","messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"QkFTRTY0","format":"wav"}}]}]}`
	rec := mediaPost(prx, "/v1/chat/completions", body)
	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	assert.Equal(t, int32(1), unset.calls.Load())
}

// Requests without audio/video go to the credential declaring false exactly as
// before: the flags restrict only the media kinds they name.
func TestMediaRouting_PlainRequestIgnoresMediaFlags(t *testing.T) {
	azure := newMediaTestProvider(t)
	prx := newMediaCapabilityProxy(t, []mediaCapabilities{
		{credential: "azure", provider: azure, audioInput: boolPtr(false), videoClient: boolPtr(false), videoServer: boolPtr(false)},
	}, false)

	rec := mediaPost(prx, "/v1/chat/completions", `{"model":"gpt-6.3-astra","messages":[{"role":"user","content":"hi"}]}`)
	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	assert.Equal(t, int32(1), azure.calls.Load())
}

// No permitted credential accepts audio input: the router refuses with 400 and a
// clear message naming the model and the capability, before calling any provider.
func TestMediaRouting_NoCredentialAcceptsAudio(t *testing.T) {
	azure := newMediaTestProvider(t)
	prx := newMediaCapabilityProxy(t, []mediaCapabilities{
		{credential: "azure", provider: azure, audioInput: boolPtr(false), videoClient: boolPtr(false), videoServer: boolPtr(false)},
	}, false)

	body := `{"model":"gpt-6.3-astra","messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"QkFTRTY0","format":"wav"}}]}]}`
	rec := mediaPost(prx, "/v1/chat/completions", body)

	require.Equal(t, http.StatusBadRequest, rec.Code, rec.Body.String())
	assert.Contains(t, rec.Body.String(), "Model gpt-6.3-astra: no credential accepts audio input")
	assert.Zero(t, azure.calls.Load(), "a refused media request must not reach any provider")
}

// No permitted credential accepts client-mode video: 400 naming video_read.
func TestMediaRouting_NoCredentialAcceptsVideoClient(t *testing.T) {
	azure := newMediaTestProvider(t)
	prx := newMediaCapabilityProxy(t, []mediaCapabilities{
		{credential: "azure", provider: azure, audioInput: boolPtr(false), videoClient: boolPtr(false), videoServer: boolPtr(false)},
	}, false)

	body := `{"model":"gpt-6.3-astra","input":[{"role":"user","content":"what happens?"}],"tools":[{"type":"video_read","execution":"client"}]}`
	rec := mediaPost(prx, "/v1/responses", body)

	require.Equal(t, http.StatusBadRequest, rec.Code, rec.Body.String())
	assert.Contains(t, rec.Body.String(), "Model gpt-6.3-astra: no credential accepts video_read with execution: client")
	assert.Zero(t, azure.calls.Load())
}

// Server-mode video is refused with 400 always (the router has no /v1/files).
// When every credential declares supports_video_server: false the message says
// no credential accepts it.
func TestMediaRouting_VideoServerAllFalse(t *testing.T) {
	azure := newMediaTestProvider(t)
	prx := newMediaCapabilityProxy(t, []mediaCapabilities{
		{credential: "azure", provider: azure, audioInput: boolPtr(true), videoClient: boolPtr(true), videoServer: boolPtr(false)},
	}, false)

	body := `{"model":"gpt-6.3-astra","input":[{"role":"user","content":"what happens?"}],"tools":[{"type":"video_read","execution":"server"}]}`
	rec := mediaPost(prx, "/v1/responses", body)

	require.Equal(t, http.StatusBadRequest, rec.Code, rec.Body.String())
	assert.Contains(t, rec.Body.String(), "Model gpt-6.3-astra: no credential accepts video_read with execution: server")
	assert.Zero(t, azure.calls.Load())
}

// Server-mode video when some credential declares supports_video_server: true
// is still refused: the router does not provide the Files API (/v1/files).
func TestMediaRouting_VideoServerAcceptedFlagStillRefused(t *testing.T) {
	openai := newMediaTestProvider(t)
	prx := newMediaCapabilityProxy(t, []mediaCapabilities{
		{credential: "openai", provider: openai, audioInput: boolPtr(true), videoClient: boolPtr(true), videoServer: boolPtr(true)},
	}, false)

	body := `{"model":"gpt-6.3-astra","input":[{"type":"input_video_reference","video_id":"vid_1","execution":"server"}]}`
	rec := mediaPost(prx, "/v1/responses", body)

	require.Equal(t, http.StatusBadRequest, rec.Code, rec.Body.String())
	assert.Contains(t, rec.Body.String(), "Model gpt-6.3-astra: video_read with execution: server requires the Files API (/v1/files), which this router does not provide")
	assert.Zero(t, openai.calls.Load())
}

// The exclusion holds on retries: when the first accepting credential fails
// with a retryable error, the retry must not fall back to the credential that
// declared the capability false, and the request ends in failure without the
// excluded credential ever being called.
func TestMediaRouting_ExcludedCredentialNotUsedOnRetry(t *testing.T) {
	var okCalls, badCalls atomic.Int32
	okSrv := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		okCalls.Add(1)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = w.Write([]byte(`{"error":{"message":"boom"}}`))
	}))
	defer okSrv.Close()
	badSrv := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		badCalls.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(chatCompletionOKBody("id-bad", "bad")))
	}))
	defer badSrv.Close()

	builder := NewTestProxyBuilder().
		WithCredentials(
			directDenylistCredential("openai", okSrv.URL),
			directDenylistCredential("azure", badSrv.URL),
		).
		WithMasterKey("master-key").
		WithMaxProviderRetries(3)
	mm := models.New(builder.config.Logger, 100, nil)
	mm.UpdateDBModels([]config.ModelRPMConfig{
		{Name: "gpt-6.3-astra", Credential: "openai", RPM: 100, TPM: -1, SupportsAudioInput: boolPtr(true)},
		{Name: "gpt-6.3-astra", Credential: "azure", RPM: 100, TPM: -1, SupportsAudioInput: boolPtr(false)},
	}, builder.config.Credentials, builder.config.Credentials)
	prx := builder.WithModelManager(mm).Build()

	body := `{"model":"gpt-6.3-astra","messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"QkFTRTY0","format":"wav"}}]}]}`
	rec := mediaPost(prx, "/v1/chat/completions", body)

	require.NotEqual(t, http.StatusOK, rec.Code, rec.Body.String())
	assert.Zero(t, badCalls.Load(), "the audio-incapable credential must not be tried even after the accepting one fails")
	assert.GreaterOrEqual(t, okCalls.Load(), int32(1))
}

// An unknown model is a 404 regardless of the media it carries: the media
// check runs only for a configured model.
func TestMediaRouting_UnknownModelIs404(t *testing.T) {
	provider := newMediaTestProvider(t)
	prx := newMediaCapabilityProxy(t, []mediaCapabilities{
		{credential: "openai", provider: provider, audioInput: boolPtr(true)},
	}, false)

	rec := mediaPost(prx, "/v1/chat/completions", `{"model":"gpt-6.3-astra-other","messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"QkFTRTY0","format":"wav"}}]}]}`)
	assert.Equal(t, http.StatusNotFound, rec.Code, rec.Body.String())
	assert.Zero(t, provider.calls.Load())
}

// Audio and video requirements are independent: a model can have a credential
// for audio and a different one for client video, and neither is sent to the
// credential that lacks the respective capability.
func TestMediaRouting_AudioAndVideoUseTheirOwnCredential(t *testing.T) {
	audio := newMediaTestProvider(t)
	video := newMediaTestProvider(t)
	prx := newMediaCapabilityProxy(t, []mediaCapabilities{
		{credential: "audio-only", provider: audio, audioInput: boolPtr(true), videoClient: boolPtr(false)},
		{credential: "video-only", provider: video, audioInput: boolPtr(false), videoClient: boolPtr(true)},
	}, false)

	audioBody := `{"model":"gpt-6.3-astra","messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"QkFTRTY0","format":"wav"}}]}]}`
	videoBody := `{"model":"gpt-6.3-astra","input":[{"role":"user","content":[{"type":"input_text","text":"describe"}]}],"tools":[{"type":"video_read","execution":"client"}]}`
	rec := mediaPost(prx, "/v1/chat/completions", audioBody)
	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	rec = mediaPost(prx, "/v1/responses", videoBody)
	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())

	assert.Equal(t, int32(1), audio.calls.Load())
	assert.Equal(t, int32(1), video.calls.Load())
}

// A session bound to a credential that cannot take this turn's media is held:
// the turn is served by an accepting credential, and the next plain turn comes
// back to the bound one.
func TestMediaRouting_StickyBindingHeldWhenBoundCredentialExcluded(t *testing.T) {
	bound := newMediaTestProvider(t)
	other := newMediaTestProvider(t)
	builder := NewTestProxyBuilder().
		WithCredentials(
			directDenylistCredential("bound-provider", bound.server.URL),
			directDenylistCredential("other-provider", other.server.URL),
		).
		WithMasterKey("master-key").
		WithMaxProviderRetries(1).
		WithSessionSticky(5 * time.Minute)
	mm := models.New(builder.config.Logger, 100, nil)
	creds := builder.config.Credentials
	mm.UpdateDBModels([]config.ModelRPMConfig{
		{Name: "route-a", Credential: "bound-provider", RPM: 100, TPM: -1, SupportsAudioInput: boolPtr(false)},
		{Name: "route-a", Credential: "other-provider", RPM: 100, TPM: -1, SupportsAudioInput: boolPtr(true)},
	}, creds, creds)
	prx := builder.WithModelManager(mm).Build()

	prx.sessionStore.Set("sess-media", "route-a", "bound-provider")

	body := `{"model":"route-a","user":"sess-media","messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"QkFTRTY0","format":"wav"}}]}]}`
	rec := mediaPost(prx, "/v1/chat/completions", body)

	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	assert.Zero(t, bound.calls.Load(), "the bound credential declared supports_audio_input: false")
	assert.Equal(t, int32(1), other.calls.Load())
	assert.Equal(t, "bound-provider", boundTo(t, prx, "sess-media"), "a media-excluded credential holds the session for the next turn")

	// The next plain turn returns to the bound credential.
	rec = mediaPost(prx, "/v1/chat/completions", `{"model":"route-a","user":"sess-media","messages":[{"role":"user","content":"hi"}]}`)
	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	assert.Equal(t, int32(1), bound.calls.Load())
	assert.Equal(t, "bound-provider", boundTo(t, prx, "sess-media"))
}

// Audio replayed from a previous_response_id history counts: the current turn
// is text only, but the stored conversation holds an input_audio part, so the
// audio-incapable credential is excluded.
func TestMediaRouting_DetectsMediaInPreviousResponseHistory(t *testing.T) {
	openai := newMediaTestProvider(t)
	azure := newMediaTestProvider(t)
	prx := newMediaCapabilityProxy(t, []mediaCapabilities{
		{credential: "openai", provider: openai, audioInput: boolPtr(true)},
		{credential: "azure", provider: azure, audioInput: boolPtr(false)},
	}, false)
	prx.responseStore = &fakeResponseStore{entry: &responsestore.StoredEntry{
		ResponseID:     "resp-prev",
		CredentialName: "azure",
		AccumulatedInput: json.RawMessage(`[{"role":"user","content":[
			{"type":"input_audio","audio_url":"data:audio/wav;base64,QkFTRTY0"}
		]}]`),
		ResponseJSON: &responses.Response{ID: "resp-prev", Model: "gpt-6.3-astra"},
	}}

	body := `{"model":"gpt-6.3-astra","input":"продолжи","previous_response_id":"resp-prev"}`
	rec := mediaPost(prx, "/v1/responses", body)

	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	assert.Zero(t, azure.calls.Load(), "the stored history carries audio; the audio-incapable credential must not be selected")
	assert.Equal(t, int32(1), openai.calls.Load())
}

// A video_read_call_output replayed from the stored accumulated input also
// counts, and excludes a client-video-incapable credential.
func TestMediaRouting_DetectsVideoInAccumulatedHistory(t *testing.T) {
	openai := newMediaTestProvider(t)
	azure := newMediaTestProvider(t)
	prx := newMediaCapabilityProxy(t, []mediaCapabilities{
		{credential: "openai", provider: openai, videoClient: boolPtr(true)},
		{credential: "azure", provider: azure, videoClient: boolPtr(false)},
	}, false)
	prx.responseStore = &fakeResponseStore{entry: &responsestore.StoredEntry{
		ResponseID:     "resp-prev",
		CredentialName: "azure",
		AccumulatedInput: json.RawMessage(`[
			{"type":"video_read_call_output","call_id":"call_vr","execution":"client","output":[{"type":"input_text","text":"frame"}]},
			{"role":"user","content":"next"}
		]`),
		ResponseJSON: &responses.Response{ID: "resp-prev", Model: "gpt-6.3-astra"},
	}}

	body := `{"model":"gpt-6.3-astra","input":"продолжи","previous_response_id":"resp-prev"}`
	rec := mediaPost(prx, "/v1/responses", body)

	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	assert.Zero(t, azure.calls.Load())
	assert.Equal(t, int32(1), openai.calls.Load())
}

// When the stored history requires media no credential accepts, the
// continuation is refused with 400 before any provider is called.
func TestMediaRouting_HistoryMediaRefusedWhenNoCredentialAccepts(t *testing.T) {
	azure := newMediaTestProvider(t)
	prx := newMediaCapabilityProxy(t, []mediaCapabilities{
		{credential: "azure", provider: azure, audioInput: boolPtr(false)},
	}, false)
	prx.responseStore = &fakeResponseStore{entry: &responsestore.StoredEntry{
		ResponseID:     "resp-prev",
		CredentialName: "azure",
		AccumulatedInput: json.RawMessage(`[{"role":"user","content":[
			{"type":"input_audio","audio_url":"data:audio/wav;base64,QkFTRTY0"}
		]}]`),
		ResponseJSON: &responses.Response{ID: "resp-prev", Model: "gpt-6.3-astra"},
	}}

	body := `{"model":"gpt-6.3-astra","input":"продолжи","previous_response_id":"resp-prev"}`
	rec := mediaPost(prx, "/v1/responses", body)

	require.Equal(t, http.StatusBadRequest, rec.Code, rec.Body.String())
	assert.Contains(t, rec.Body.String(), "Model gpt-6.3-astra: no credential accepts audio input")
	assert.Zero(t, azure.calls.Load())
}

// Configured through the static config path (models[] in config.yaml) rather
// than UpdateDBModels, the flags work the same.
func TestMediaRouting_StaticConfigFlags(t *testing.T) {
	openai := newMediaTestProvider(t)
	azure := newMediaTestProvider(t)
	builder := NewTestProxyBuilder().
		WithCredentials(
			directDenylistCredential("openai", openai.server.URL),
			directDenylistCredential("azure", azure.server.URL),
		).
		WithMasterKey("master-key")
	mm := models.New(builder.config.Logger, 100, []config.ModelRPMConfig{
		{Name: "gpt-6.3-astra", Credential: "openai", SupportsAudioInput: boolPtr(true)},
		{Name: "gpt-6.3-astra", Credential: "azure", SupportsAudioInput: boolPtr(false)},
	})
	mm.LoadModelsFromConfig(builder.config.Credentials)
	mm.SetCredentials(builder.config.Credentials)
	prx := builder.WithModelManager(mm).Build()

	body := `{"model":"gpt-6.3-astra","messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"QkFTRTY0","format":"wav"}}]}]}`
	for i := 0; i < 4; i++ {
		rec := mediaPost(prx, "/v1/chat/completions", body)
		require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	}
	assert.Zero(t, azure.calls.Load())
	assert.Equal(t, int32(4), openai.calls.Load())
}

// A credential-less model entry applies to every credential of the alias; a
// credential-bound entry overrides it for that pair only.
func TestMediaRouting_CredentialLessFlagAppliesToAllCredentials(t *testing.T) {
	openai := newMediaTestProvider(t)
	azure := newMediaTestProvider(t)
	builder := NewTestProxyBuilder().
		WithCredentials(
			directDenylistCredential("openai", openai.server.URL),
			directDenylistCredential("azure", azure.server.URL),
		).
		WithMasterKey("master-key")
	mm := models.New(builder.config.Logger, 100, []config.ModelRPMConfig{
		{Name: "gpt-6.3-astra", SupportsAudioInput: boolPtr(false)},
		{Name: "gpt-6.3-astra", Credential: "openai", SupportsAudioInput: boolPtr(true)},
	})
	mm.LoadModelsFromConfig(builder.config.Credentials)
	mm.SetCredentials(builder.config.Credentials)
	prx := builder.WithModelManager(mm).Build()

	body := `{"model":"gpt-6.3-astra","messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"QkFTRTY0","format":"wav"}}]}]}`
	for i := 0; i < 4; i++ {
		rec := mediaPost(prx, "/v1/chat/completions", body)
		require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	}
	assert.Zero(t, azure.calls.Load())
	assert.Equal(t, int32(4), openai.calls.Load())
}

// A Messages API video content block is client-mode video: a credential with
// supports_video_client: false is excluded before selection.
func TestMediaRouting_ExcludesCredentialWithoutVideoClientForMessagesVideoBlock(t *testing.T) {
	openai := newMediaTestProvider(t)
	azure := newMediaTestProvider(t)
	prx := newMediaCapabilityProxy(t, []mediaCapabilities{
		{credential: "openai", provider: openai, audioInput: boolPtr(true), videoClient: boolPtr(true), videoServer: boolPtr(true)},
		{credential: "azure", provider: azure, audioInput: boolPtr(false), videoClient: boolPtr(false), videoServer: boolPtr(false)},
	}, false)

	body := `{"model":"gpt-6.3-astra","max_tokens":100,"messages":[{"role":"user","content":[{"type":"text","text":"describe"},{"type":"video","source":{"type":"url","url":"https://example.com/a.mp4"}}]}]}`
	for i := 0; i < 4; i++ {
		rec := mediaPost(prx, "/v1/messages", body)
		require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	}
	assert.Zero(t, azure.calls.Load(), "a Messages video block must not reach a credential with supports_video_client: false")
	assert.Equal(t, int32(4), openai.calls.Load())
}

// On /v1/responses an alias can mix a native Responses credential and a
// Chat-converted one (passthrough_responses: false). Video input cannot be
// converted to Chat, so the Chat-converted credential is excluded when the
// native one accepts the media, even though both flags are unset.
func TestMediaRouting_VideoPrefersNativeResponsesRouteOverChatConverted(t *testing.T) {
	native := newMediaTestProvider(t)
	chat := newMediaTestProvider(t)
	builder := NewTestProxyBuilder().
		WithCredentials(
			directDenylistCredential("native", native.server.URL),
			directDenylistCredential("chat", chat.server.URL),
		).
		WithMasterKey("master-key").
		WithMaxProviderRetries(1)
	mm := models.New(builder.config.Logger, 100, nil)
	creds := builder.config.Credentials
	mm.UpdateDBModels([]config.ModelRPMConfig{
		{Name: "gpt-6.3-astra", Credential: "native", RPM: 100, TPM: -1},
		{Name: "gpt-6.3-astra", Credential: "chat", RPM: 100, TPM: -1, PassthroughResponses: boolPtr(false)},
	}, creds, creds)
	prx := builder.WithModelManager(mm).Build()

	body := `{"model":"gpt-6.3-astra","input":[{"role":"user","content":[{"type":"input_text","text":"describe"},{"type":"video_url","video_url":{"url":"https://example.com/a.mp4"}}]}]}`
	for i := 0; i < 4; i++ {
		rec := mediaPost(prx, "/v1/responses", body)
		require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	}
	assert.Zero(t, chat.calls.Load(), "a Chat-converted credential cannot carry Responses video input")
	assert.Equal(t, int32(4), native.calls.Load())
}

// When every credential of the alias would convert the Responses video request
// to Chat, no route is excluded up front and the converter answers 400.
func TestMediaRouting_VideoAllChatConvertedRoutesStill400(t *testing.T) {
	chat := newMediaTestProvider(t)
	builder := NewTestProxyBuilder().
		WithCredentials(directDenylistCredential("chat", chat.server.URL)).
		WithMasterKey("master-key")
	mm := models.New(builder.config.Logger, 100, nil)
	creds := builder.config.Credentials
	mm.UpdateDBModels([]config.ModelRPMConfig{
		{Name: "gpt-6.3-astra", Credential: "chat", RPM: 100, TPM: -1, PassthroughResponses: boolPtr(false)},
	}, creds, creds)
	prx := builder.WithModelManager(mm).Build()

	body := `{"model":"gpt-6.3-astra","input":[{"role":"user","content":[{"type":"video_url","video_url":{"url":"https://example.com/a.mp4"}}]}]}`
	rec := mediaPost(prx, "/v1/responses", body)
	require.Equal(t, http.StatusBadRequest, rec.Code, rec.Body.String())
	assert.Contains(t, rec.Body.String(), "video input is not supported on the Chat Completions route")
	assert.Zero(t, chat.calls.Load())
}

// Permanent routing exclusions (a credential denylist) are left out of the
// media admission pool: when the only media-capable credential is denied and
// the remaining one declares supports_audio_input: false, the request gets the
// media-specific 400 instead of a generic no-credential error.
func TestMediaRouting_DenylistedCapableCredentialLeadsToMedia400(t *testing.T) {
	var deniedCalls, azureCalls atomic.Int32
	deniedSrv := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		deniedCalls.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(chatCompletionOKBody("id-denied", "ok")))
	}))
	defer deniedSrv.Close()
	azureSrv := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		azureCalls.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(chatCompletionOKBody("id-azure", "ok")))
	}))
	defer azureSrv.Close()

	builder := NewTestProxyBuilder().
		WithCredentials(
			directDenylistCredential("native", deniedSrv.URL),
			directDenylistCredential("azure", azureSrv.URL),
		).
		WithMasterKey("master-key")
	mm := models.New(builder.config.Logger, 100, nil)
	creds := builder.config.Credentials
	mm.UpdateDBModels([]config.ModelRPMConfig{
		{Name: "gpt-6.3-astra", Credential: "native", RPM: 100, TPM: -1, SupportsAudioInput: boolPtr(true)},
		{Name: "gpt-6.3-astra", Credential: "azure", RPM: 100, TPM: -1, SupportsAudioInput: boolPtr(false)},
	}, creds, creds)
	prx := builder.WithModelManager(mm).Build()
	prx.LiteLLMDB = &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{
		"deny-token": {
			Token: "deny-hash", UserID: "deny-user",
			Metadata: map[string]interface{}{
				"credential_denylist": []interface{}{"native"},
			},
		},
	}}
	setTestModelPrice(prx, "gpt-6.3-astra", &models.ModelPrice{
		InputCostPerToken:  0.001,
		OutputCostPerToken: 0.001,
	})

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(
		`{"model":"gpt-6.3-astra","messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"QkFTRTY0","format":"wav"}}]}]}`,
	))
	req.Header.Set("Authorization", "Bearer deny-token")
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	prx.ProxyRequest(rec, req)

	require.Equal(t, http.StatusBadRequest, rec.Code, rec.Body.String())
	assert.Contains(t, rec.Body.String(), "Model gpt-6.3-astra: no credential accepts audio input")
	assert.Zero(t, deniedCalls.Load())
	assert.Zero(t, azureCalls.Load())
}

// A request needing server-mode video must not hide an empty permitted pool:
// when every credential is excluded by policy, the router reports no
// credentials available instead of the Files API message.
func TestMediaRouting_VideoServerWithNoPermittedCredentialsDoesNotClaimFilesAPI(t *testing.T) {
	openai := newMediaTestProvider(t)
	builder := NewTestProxyBuilder().
		WithCredentials(directDenylistCredential("openai", openai.server.URL)).
		WithMasterKey("master-key")
	mm := models.New(builder.config.Logger, 100, nil)
	creds := builder.config.Credentials
	mm.UpdateDBModels([]config.ModelRPMConfig{
		{Name: "gpt-6.3-astra", Credential: "openai", RPM: 100, TPM: -1, SupportsVideoServer: boolPtr(true)},
	}, creds, creds)
	prx := builder.WithModelManager(mm).Build()
	prx.LiteLLMDB = &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{
		"deny-token": {
			Token: "deny-hash", UserID: "deny-user",
			Metadata: map[string]interface{}{"credential_denylist": []interface{}{"openai"}},
		},
	}}
	setTestModelPrice(prx, "gpt-6.3-astra", &models.ModelPrice{InputCostPerToken: 0.001, OutputCostPerToken: 0.001})

	req := httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(
		`{"model":"gpt-6.3-astra","input":[{"type":"input_video_reference","video_id":"vid_1","execution":"server"}],"tools":[{"type":"video_read","execution":"server"}]}`,
	))
	req.Header.Set("Authorization", "Bearer deny-token")
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	prx.ProxyRequest(rec, req)

	assert.NotEqual(t, http.StatusOK, rec.Code)
	assert.NotContains(t, rec.Body.String(), "Files API")
	assert.Contains(t, rec.Body.String(), "No credentials available for model gpt-6.3-astra")
	assert.Zero(t, openai.calls.Load())
}

// A proxy-like credential with passthrough_responses: false converts the
// Responses request to Chat Completions, which cannot carry video input. It
// must not be treated as a native Responses route: the native credential is
// used instead.
func TestMediaRouting_VideoProxyLikeWithPassthroughFalseIsChatConverted(t *testing.T) {
	native := newMediaTestProvider(t)
	proxy := newMediaTestProvider(t)
	proxyCred := directDenylistCredential("proxy", proxy.server.URL)
	proxyCred.Type = config.ProviderTypeProxy
	builder := NewTestProxyBuilder().
		WithCredentials(
			directDenylistCredential("native", native.server.URL),
			proxyCred,
		).
		WithMasterKey("master-key").
		WithMaxProviderRetries(1)
	mm := models.New(builder.config.Logger, 100, nil)
	creds := builder.config.Credentials
	mm.UpdateDBModels([]config.ModelRPMConfig{
		{Name: "gpt-6.3-astra", Credential: "native", RPM: 100, TPM: -1},
		{Name: "gpt-6.3-astra", Credential: "proxy", RPM: 100, TPM: -1, PassthroughResponses: boolPtr(false)},
	}, creds, creds)
	prx := builder.WithModelManager(mm).Build()

	body := `{"model":"gpt-6.3-astra","input":[{"role":"user","content":[{"type":"input_text","text":"describe"},{"type":"video_url","video_url":{"url":"https://example.com/a.mp4"}}]}]}`
	for i := 0; i < 4; i++ {
		rec := mediaPost(prx, "/v1/responses", body)
		require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	}
	assert.Zero(t, proxy.calls.Load(), "a proxy-like credential converting to Chat cannot carry video input")
	assert.Equal(t, int32(4), native.calls.Load())
}

func TestMediaRouting_SkipsIncompatibleResponsesConverters(t *testing.T) {
	for _, tc := range []struct {
		name        string
		provider    config.ProviderType
		passthrough *bool
		body        string
		wantPart    string
	}{
		{"native Gemini video", config.ProviderTypeGemini, nil,
			`{"model":"astra","input":"describe","tools":[{"type":"video_read","execution":"client"}]}`, "video_read"},
		{"Anthropic via Chat audio", config.ProviderTypeAnthropic, boolPtr(false),
			`{"model":"astra","input":[{"role":"user","content":[{"type":"input_audio","audio_url":"data:audio/wav;base64,QkFTRTY0"}]}]}`, "input_audio"},
		{"native Gemini tool audio", config.ProviderTypeGemini, nil,
			`{"model":"astra","input":[{"type":"function_call_output","call_id":"c","output":[{"type":"input_audio","audio_url":"data:audio/wav;base64,QkFTRTY0"}]}]}`, "input_audio"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			first, second := newMediaTestProvider(t), newMediaTestProvider(t)
			converted := directDenylistCredential("converted", first.server.URL)
			converted.Type = tc.provider
			direct := directDenylistCredential("direct", second.server.URL)
			direct.Priority = 5
			builder := NewTestProxyBuilder().WithCredentials(converted, direct).WithMasterKey("master-key").WithMaxProviderRetries(1)
			mm := models.New(builder.config.Logger, 100, nil)
			creds := builder.config.Credentials
			mm.UpdateDBModels([]config.ModelRPMConfig{
				{Name: "astra", Credential: "converted", RPM: 100, TPM: -1, PassthroughResponses: tc.passthrough},
				{Name: "astra", Credential: "direct", RPM: 100, TPM: -1},
			}, creds, creds)
			rec := mediaPost(builder.WithModelManager(mm).Build(), "/v1/responses", tc.body)
			require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
			assert.Zero(t, first.calls.Load())
			require.Equal(t, int32(1), second.calls.Load())
			assert.Contains(t, string(<-second.bodies), `"type":"`+tc.wantPart+`"`)
		})
	}
}

func TestMediaRouting_StructuredInstructionsAndToolOutputs(t *testing.T) {
	provider := newMediaTestProvider(t)
	builder := NewTestProxyBuilder().WithCredentials(directDenylistCredential("chat", provider.server.URL)).WithMasterKey("master-key")
	mm := models.New(builder.config.Logger, 100, nil)
	creds := builder.config.Credentials
	mm.UpdateDBModels([]config.ModelRPMConfig{
		{Name: "astra", Credential: "chat", RPM: 100, TPM: -1, SupportsAudioInput: boolPtr(false), PassthroughResponses: boolPtr(false)},
	}, creds, creds)
	p := builder.WithModelManager(mm).Build()
	for _, tc := range []struct{ body, message string }{
		{`{"model":"astra","input":"describe","instructions":[{"role":"user","content":[{"type":"input_audio","audio_url":"data:audio/wav;base64,QkFTRTY0"}]}]}`, "no credential accepts audio input"},
		{`{"model":"astra","input":"describe","instructions":{"type":"input_video_reference","execution":"server"}}`, "Files API"},
		{`{"model":"astra","input":[{"type":"function_call","name":"video","arguments":"{}","call_id":"c"},{"type":"function_call_output","call_id":"c","output":[{"type":"input_video_reference","video_id":"vid1","execution":"client"}]}]}`, "input_video_reference in tool results"},
	} {
		rec := mediaPost(p, "/v1/responses", tc.body)
		require.Equal(t, http.StatusBadRequest, rec.Code, rec.Body.String())
		assert.Contains(t, rec.Body.String(), tc.message)
	}
	assert.Zero(t, provider.calls.Load())
}

func TestMediaRouting_PassthroughWrapsStandaloneAudio(t *testing.T) {
	provider := newMediaTestProvider(t)
	p := newMediaCapabilityProxy(t, []mediaCapabilities{
		{credential: "openai", provider: provider, audioInput: boolPtr(true)},
	}, false)
	rec := mediaPost(p, "/v1/responses", `{"model":"gpt-6.3-astra","input":[
		{"type":"input_audio","input_audio":{"data":"QkFTRTY0","format":"mp3"}}
	]}`)
	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	require.Equal(t, int32(1), provider.calls.Load())
	var req struct {
		Input json.RawMessage `json:"input"`
	}
	require.NoError(t, json.Unmarshal(<-provider.bodies, &req))
	assert.JSONEq(t, `[{"role":"user","content":[
		{"type":"input_audio","audio_url":"data:audio/mpeg;base64,QkFTRTY0"}
	]}]`, string(req.Input))
}
