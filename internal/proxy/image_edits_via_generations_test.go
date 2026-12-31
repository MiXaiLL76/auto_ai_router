package proxy

import (
	"bytes"
	"encoding/json"
	"io"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/models"
)

const editTestPNG = "\x89PNG\r\n\x1a\n"

type editUpstreamCall struct {
	path, contentType, digest string
	body                      []byte
}

// editUpstream is a provider that records what it is sent.
type editUpstream struct {
	server *httptest.Server
	mu     sync.Mutex
	calls  []editUpstreamCall
}

func newEditUpstream(t *testing.T, status int) *editUpstream {
	t.Helper()
	u := &editUpstream{}
	u.server = newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		u.mu.Lock()
		u.calls = append(u.calls, editUpstreamCall{r.URL.Path, r.Header.Get("Content-Type"), r.Header.Get("Content-Digest"), body})
		u.mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		if status != http.StatusOK {
			_, _ = io.WriteString(w, `{"error":{"message":"boom"}}`)
			return
		}
		_, _ = io.WriteString(w, `{"created":1,"data":[{"url":"https://img.example/1.png"}]}`)
	}))
	t.Cleanup(u.server.Close)
	return u
}

func (u *editUpstream) received() []editUpstreamCall {
	u.mu.Lock()
	defer u.mu.Unlock()
	return append([]editUpstreamCall(nil), u.calls...)
}

func (u *editUpstream) credential(name string, viaGenerations bool) config.CredentialConfig {
	cred := directDenylistCredential(name, u.server.URL+"/v1")
	cred.ImageEditsViaGenerations = viaGenerations
	return cred
}

// newImageEditProxy serves "draw" from every credential, under the provider's name "draw-1".
func newImageEditProxy(t *testing.T, creds ...config.CredentialConfig) (*Proxy, *stubLiteLLMManager) {
	t.Helper()
	return newImageEditProxyFrom(t, NewTestProxyBuilder(), creds...)
}

func newImageEditProxyFrom(t *testing.T, builder *TestProxyBuilder, creds ...config.CredentialConfig) (*Proxy, *stubLiteLLMManager) {
	t.Helper()
	builder = builder.WithMasterKey("master-key").WithMaxProviderRetries(2).WithCredentials(creds...)
	var rows []config.ModelRPMConfig
	for _, cred := range creds {
		rows = append(rows, config.ModelRPMConfig{Name: "draw", Model: "draw-1", Credential: cred.Name, RPM: 100, TPM: -1})
	}
	mm := models.New(builder.config.Logger, 100, nil)
	mm.UpdateDBModels(rows, builder.config.Credentials, builder.config.Credentials)
	prx := builder.WithModelManager(mm).Build()
	db := &stubLiteLLMManager{}
	prx.LiteLLMDB = db
	registry := models.NewModelPriceRegistry()
	var prices map[string]*models.ModelPrice
	require.NoError(t, json.Unmarshal([]byte(`{"draw":{"output_cost_per_image":0.5,"input_cost_per_image":0.01,
		"output_cost_per_image_tiers":[{"operation":"edit","output_cost_per_image":0.2}]}}`), &prices))
	registry.Update(prices)
	prx.priceRegistry = registry
	return prx, db
}

type formField struct{ name, filename, value string }

func sendEditForm(t *testing.T, prx *Proxy, fields ...formField) *httptest.ResponseRecorder {
	t.Helper()
	var buf bytes.Buffer
	form := multipart.NewWriter(&buf)
	for _, f := range append([]formField{{"model", "", "draw"}, {"prompt", "", "make it blue"}}, fields...) {
		if f.filename == "" {
			require.NoError(t, form.WriteField(f.name, f.value))
			continue
		}
		part, err := form.CreateFormFile(f.name, f.filename)
		require.NoError(t, err)
		_, err = part.Write([]byte(f.value))
		require.NoError(t, err)
	}
	require.NoError(t, form.Close())
	req := httptest.NewRequest(http.MethodPost, "/v1/images/edits", &buf)
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", form.FormDataContentType())
	req.Header.Set("Content-Digest", "sha-256=:Zm9ybQ==:")
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, req)
	return w
}

var (
	sourceFile = formField{"image", "a.png", editTestPNG}
	maskFile   = formField{"mask", "m.png", editTestPNG}
)

const sourceDataURL = "data:image/png;base64,iVBORw0KGgo="

func TestImageEditsViaGenerations_Request(t *testing.T) {
	for _, base := range []string{"", "/v1", "/api/v3"} {
		t.Run("base "+base, func(t *testing.T) {
			provider := newEditUpstream(t, http.StatusOK)
			cred := provider.credential("generations", true)
			cred.BaseURL = provider.server.URL + base
			prx, _ := newImageEditProxy(t, cred)

			w := sendEditForm(t, prx, sourceFile, formField{"n", "", "1"})
			require.Equal(t, http.StatusOK, w.Code, w.Body.String())
			w = sendImageRequest(t, prx, "/v1/images/edits", `{"model":"draw","prompt":"make it blue","images":[{"image_url":"`+sourceDataURL+`"}],"n":1}`)
			require.Equal(t, http.StatusOK, w.Code, w.Body.String())

			calls := provider.received()
			require.Len(t, calls, 2)
			wantPath := base + "/images/generations"
			if base == "" {
				wantPath = "/v1/images/generations"
			}
			for _, call := range calls {
				assert.Equal(t, wantPath, call.path)
				assert.Equal(t, "application/json", call.contentType)
				assert.Empty(t, call.digest, "the client's digest is of the form")
				assert.JSONEq(t, `{"model":"draw-1","prompt":"make it blue","image":"`+sourceDataURL+`","n":1}`, string(call.body))
			}
		})
	}
}

func TestImageEditsViaGenerations_GenerationUnchanged(t *testing.T) {
	var bodies [2]string
	for i, enabled := range []bool{false, true} {
		provider := newEditUpstream(t, http.StatusOK)
		prx, _ := newImageEditProxy(t, provider.credential("c", enabled))
		w := sendImageRequest(t, prx, "/v1/images/generations", `{"model":"draw","prompt":"a cat","n":1}`)
		require.Equal(t, http.StatusOK, w.Code)
		calls := provider.received()
		require.Len(t, calls, 1)
		assert.Equal(t, "/v1/images/generations", calls[0].path)
		bodies[i] = string(calls[0].body)
	}
	assert.Equal(t, bodies[0], bodies[1])
}

func TestImageEditsViaGenerations_OffForwardsTheForm(t *testing.T) {
	provider := newEditUpstream(t, http.StatusOK)
	prx, _ := newImageEditProxy(t, provider.credential("native", false))
	w := sendEditForm(t, prx, sourceFile, maskFile)
	require.Equal(t, http.StatusOK, w.Code)
	calls := provider.received()
	require.Len(t, calls, 1)
	assert.Equal(t, "/v1/images/edits", calls[0].path)
	assert.True(t, strings.HasPrefix(calls[0].contentType, "multipart/form-data"))
}

// What /images/generations cannot express goes to a credential that has a real
// /images/edits, and is refused before any call when there is none.
func TestImageEditsViaGenerations_NativeOnlyRequests(t *testing.T) {
	extras := map[string]formField{
		"mask":                    maskFile,
		"stream":                  {"stream", "", "true"},
		"options[max_images]":     {"options[max_images]", "", "3"},
		"image[1]":                {"image[1]", "b.png", editTestPNG},
		"an image link in a form": {"image", "", "https://img.example/b.png"},
	}
	others := map[string]func(*config.CredentialConfig){
		"openai":   func(*config.CredentialConfig) {},
		"fallback": func(c *config.CredentialConfig) { c.IsFallback = true },
		"proxy":    func(c *config.CredentialConfig) { c.Type = config.ProviderTypeProxy },
		"air":      func(c *config.CredentialConfig) { c.Type = config.ProviderTypeAIR },
	}
	for what, extra := range extras {
		for kind, configure := range others {
			t.Run(what+" to "+kind, func(t *testing.T) {
				generations, native := newEditUpstream(t, http.StatusOK), newEditUpstream(t, http.StatusOK)
				other := native.credential("native", false)
				other.BaseURL = native.server.URL
				configure(&other)
				limited := generations.credential("generations", true)
				limited.RPM = 1
				prx, _ := newImageEditProxy(t, limited, other)
				for range 4 {
					w := sendEditForm(t, prx, sourceFile, extra)
					require.Equal(t, http.StatusOK, w.Code, w.Body.String())
				}
				assert.Empty(t, generations.received())
				calls := native.received()
				require.Len(t, calls, 4)
				assert.Equal(t, "/v1/images/edits", calls[0].path)

				// The requests above did not use the skipped credential's only slot.
				assert.Zero(t, prx.rateLimiter.GetCurrentRPM("generations"))
			})
		}
		t.Run(what+" to nobody", func(t *testing.T) {
			provider := newEditUpstream(t, http.StatusOK)
			prx, _ := newImageEditProxy(t, provider.credential("generations", true))
			w := sendEditForm(t, prx, sourceFile, extra)
			assert.Equal(t, http.StatusBadRequest, w.Code)
			assert.Contains(t, w.Body.String(), "no credential accepts an image edit with "+what)
			assert.Empty(t, provider.received())
		})
	}

	// Without a model list every credential serves every model.
	for _, withNative := range []bool{true, false} {
		t.Run("no model list", func(t *testing.T) {
			generations, native := newEditUpstream(t, http.StatusOK), newEditUpstream(t, http.StatusOK)
			creds := []config.CredentialConfig{generations.credential("generations", true)}
			if withNative {
				creds = append(creds, native.credential("native", false))
				creds[1].IsFallback = true
			}
			prx := NewTestProxyBuilder().WithMasterKey("master-key").WithCredentials(creds...).Build()
			w := sendEditForm(t, prx, sourceFile, maskFile)
			if withNative {
				assert.Equal(t, http.StatusOK, w.Code, w.Body.String())
				assert.Len(t, native.received(), 1)
			} else {
				assert.Equal(t, http.StatusBadRequest, w.Code)
			}
			assert.Empty(t, generations.received())
			assert.Zero(t, prx.rateLimiter.GetCurrentRPM("generations"))
		})
	}
}

// A masked edit goes elsewhere for one turn; the session keeps its credential.
func TestImageEditsViaGenerations_SessionKeepsItsCredential(t *testing.T) {
	generations, native := newEditUpstream(t, http.StatusOK), newEditUpstream(t, http.StatusOK)
	prx, _ := newImageEditProxyFrom(t, NewTestProxyBuilder().WithSessionSticky(5*time.Minute),
		generations.credential("generations", true), native.credential("native", false))
	prx.sessionStore.Set("sess-edit", "draw", "generations")

	user := formField{"user", "", "sess-edit"}
	for _, fields := range [][]formField{{sourceFile, user}, {sourceFile, maskFile, user}, {sourceFile, user}} {
		w := sendEditForm(t, prx, fields...)
		require.Equal(t, http.StatusOK, w.Code, w.Body.String())
		bound, _ := prx.sessionStore.Get("sess-edit", "draw")
		assert.Equal(t, "generations", bound)
	}
	assert.Len(t, generations.received(), 2)
	assert.Len(t, native.received(), 1)
}

// Without a source image the provider would draw and charge for a new picture.
func TestImageEditsViaGenerations_NoSourceImage(t *testing.T) {
	for problem, fields := range map[string][]formField{
		"no source image": nil,
		"an empty image":  {{"image", "a.png", ""}},
	} {
		t.Run(problem, func(t *testing.T) {
			provider := newEditUpstream(t, http.StatusOK)
			prx, db := newImageEditProxy(t, provider.credential("generations", true))
			w := sendEditForm(t, prx, fields...)
			assert.Equal(t, http.StatusBadRequest, w.Code)
			assert.Contains(t, w.Body.String(), "no credential accepts an image edit with "+problem)
			assert.Empty(t, provider.received())
			assert.Zero(t, prx.rateLimiter.GetCurrentRPM("generations"))
			for _, entry := range db.loggedEntries {
				assert.Zero(t, entry.Spend)
			}
		})
	}
}

// Each attempt gets the format of its own credential.
func TestImageEditsViaGenerations_Retry(t *testing.T) {
	for _, brokenViaGenerations := range []bool{true, false} {
		broken, working := newEditUpstream(t, http.StatusInternalServerError), newEditUpstream(t, http.StatusOK)
		first, second := broken.credential("first", brokenViaGenerations), working.credential("second", !brokenViaGenerations)
		first.Priority, second.Priority = 1, 2
		prx, _ := newImageEditProxy(t, first, second)
		w := sendEditForm(t, prx, sourceFile)
		require.Equal(t, http.StatusOK, w.Code, w.Body.String())

		for upstream, viaGenerations := range map[*editUpstream]bool{broken: brokenViaGenerations, working: !brokenViaGenerations} {
			calls := upstream.received()
			require.NotEmpty(t, calls)
			if viaGenerations {
				assert.Equal(t, "/v1/images/generations", calls[0].path)
				assert.Contains(t, string(calls[0].body), sourceDataURL)
			} else {
				assert.Equal(t, "/v1/images/edits", calls[0].path)
				assert.Contains(t, string(calls[0].body), editTestPNG)
			}
		}
	}
}

// The edit is priced as an edit with its source images, whichever credential serves it.
func TestImageEditsViaGenerations_Billing(t *testing.T) {
	provider := newEditUpstream(t, http.StatusOK)
	prx, db := newImageEditProxy(t, provider.credential("generations", true))
	w := sendEditForm(t, prx, formField{"image[]", "a.png", editTestPNG}, formField{"image[]", "b.png", editTestPNG})
	require.Equal(t, http.StatusOK, w.Code)
	require.Len(t, db.loggedEntries, 1)
	assert.InDelta(t, 0.2+2*0.01, db.loggedEntries[0].Spend, 1e-9)
	assert.Equal(t, "aimage_edit", db.loggedEntries[0].CallType)
}

// A router in front passes the form on; the one that owns the credential converts it.
func TestImageEditsViaGenerations_ThroughAnotherRouter(t *testing.T) {
	for _, hop := range []config.ProviderType{config.ProviderTypeAIR, config.ProviderTypeProxy} {
		t.Run(string(hop), func(t *testing.T) {
			provider := newEditUpstream(t, http.StatusOK)
			inner, innerDB := newImageEditProxy(t, provider.credential("generations", true))
			innerServer := newIPv4Server(t, http.HandlerFunc(inner.ProxyRequest))
			defer innerServer.Close()
			outer, outerDB := newImageEditProxy(t, config.CredentialConfig{
				Name: "inner", Type: hop, BaseURL: innerServer.URL, APIKey: "master-key", RPM: -1, TPM: -1,
			})

			w := sendEditForm(t, outer, sourceFile)
			require.Equal(t, http.StatusOK, w.Code, w.Body.String())
			calls := provider.received()
			require.Len(t, calls, 1)
			assert.Equal(t, "/v1/images/generations", calls[0].path)
			for _, db := range []*stubLiteLLMManager{outerDB, innerDB} {
				require.Len(t, db.loggedEntries, 1)
				assert.InDelta(t, 0.2+0.01, db.loggedEntries[0].Spend, 1e-9)
			}
		})
	}
}
