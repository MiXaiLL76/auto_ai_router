package proxy

import (
	"bytes"
	"encoding/json"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/config"
	pricing "github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// tieredImagePrices mirrors how a price map publishes per-image tiers
// (provider list price × 1.3).
const tieredImagePrices = `{
	"pixel-model": {
		"output_cost_per_image": 0.117,
		"input_cost_per_image": 0.0039,
		"input_images_free_per_request": 1,
		"output_cost_per_image_tiers": [
			{"when": {"layer_decomposition": true}, "max_pixels": 2610000, "output_cost_per_image": 0.02925},
			{"when": {"layer_decomposition": true}, "output_cost_per_image": 0.0585},
			{"max_pixels": 2610000, "output_cost_per_image": 0.0585}
		]
	},
	"quality-model": {
		"output_cost_per_image": 0.104,
		"input_cost_per_image": 0.013,
		"image_request_defaults": {"resolution": "1k", "quality": "auto"},
		"output_cost_per_image_tiers": [
			{"operation": "edit", "when": {"resolution": "1k", "quality": "auto"}, "output_cost_per_image": 0.078},
			{"operation": "edit", "when": {"resolution": "2k", "quality": "auto"}, "output_cost_per_image": 0.104},
			{"when": {"resolution": "1k", "quality": "auto"}, "output_cost_per_image": 0.052},
			{"when": {"resolution": "2k", "quality": "auto"}, "output_cost_per_image": 0.078},
			{"when": {"resolution": "1k", "quality": "low"}, "output_cost_per_image": 0.052},
			{"when": {"resolution": "2k", "quality": "low"}, "output_cost_per_image": 0.078},
			{"when": {"resolution": "1k", "quality": "medium"}, "output_cost_per_image": 0.078},
			{"when": {"resolution": "2k", "quality": "medium"}, "output_cost_per_image": 0.104}
		]
	}
}`

func newTieredImageProxy(t *testing.T, contentType, upstreamBody string) (*Proxy, *stubLiteLLMManager) {
	t.Helper()
	prx, dbStub := newImageBillingProxy(t, http.StatusOK, contentType, upstreamBody)
	prx.priceRegistry = tieredImagePriceRegistry(t)
	return prx, dbStub
}

func tieredImagePriceRegistry(t *testing.T) *pricing.ModelPriceRegistry {
	t.Helper()
	var prices map[string]*pricing.ModelPrice
	require.NoError(t, json.Unmarshal([]byte(tieredImagePrices), &prices))
	registry := pricing.NewModelPriceRegistry()
	registry.Update(prices)
	return registry
}

func TestProxyRequest_ImageTieredBilling(t *testing.T) {
	tests := []struct {
		name         string
		path         string
		requestBody  string
		upstreamType string
		upstreamBody string
		want         float64
	}{
		{
			name:         "pixel tiers: default size above threshold",
			path:         "/v1/images/generations",
			requestBody:  `{"model":"pixel-model","prompt":"a cat"}`,
			upstreamBody: `{"data":[{"url":"https://img.example/1.jpeg","size":"2496x1664"}],"usage":{"generated_images":1,"input_images":0,"output_tokens":16224,"total_tokens":16224}}`,
			want:         0.117,
		},
		{
			name:         "pixel tiers: small output and two reference images",
			path:         "/v1/images/generations",
			requestBody:  `{"model":"pixel-model","prompt":"merge","size":"1K","image":["https://img.example/a.png","https://img.example/b.png"]}`,
			upstreamBody: `{"data":[{"url":"https://img.example/1.jpeg","size":"1424x800"}],"usage":{"generated_images":1,"input_images":2,"output_tokens":4450,"total_tokens":4450}}`,
			want:         0.0585 + 0.0039,
		},
		{
			name:         "pixel tiers: layer decomposition",
			path:         "/v1/images/generations",
			requestBody:  `{"model":"pixel-model","image":"https://img.example/a.png","size":"2K","layer_decomposition":true}`,
			upstreamBody: `{"data":[{"url":"https://img.example/0.jpeg","size":"2048x2048","z_index":0},{"url":"https://img.example/1.png","size":"1273x265","z_index":1},{"url":"https://img.example/2.png","size":"492x98","z_index":2}],"usage":{"generated_images":3,"input_images":1,"output_tokens":23107,"total_tokens":23107}}`,
			want:         0.0585 + 2*0.02925,
		},
		{
			name:         "pixel tiers: stream has no sizes, so the fallback price applies",
			path:         "/v1/images/generations",
			requestBody:  `{"model":"pixel-model","prompt":"a cat","stream":true}`,
			upstreamType: "text/event-stream",
			upstreamBody: "event: image_generation.completed\ndata: {\"type\":\"image_generation.completed\",\"usage\":{\"generated_images\":2,\"input_images\":3}}\n\ndata: [DONE]\n\n",
			want:         2*0.117 + 2*0.0039,
		},
		{
			name:         "quality tiers: explicit 2K medium, parameters are case-insensitive",
			path:         "/v1/images/generations",
			requestBody:  `{"model":"quality-model","prompt":"a cat","resolution":"2K","quality":"Medium"}`,
			upstreamBody: `{"data":[{"url":"https://img.example/1.jpeg","mime_type":"image/jpeg"}],"usage":{"cost_in_usd_ticks":800000000}}`,
			want:         0.104,
		},
		{
			name:         "quality tiers: generation ignores an image field for input billing",
			path:         "/v1/images/generations",
			requestBody:  `{"model":"quality-model","prompt":"a cat","image":{"url":"https://img.example/a.png","type":"image_url"}}`,
			upstreamBody: `{"data":[{"url":"https://img.example/1.jpeg"}]}`,
			want:         0.052,
		},
		{
			name:         "quality tiers: edit with one image uses the edit default quality",
			path:         "/v1/images/edits",
			requestBody:  `{"model":"quality-model","prompt":"add a scarf","image":{"url":"https://img.example/a.png","type":"image_url"}}`,
			upstreamBody: `{"data":[{"url":"https://img.example/1.jpeg"}],"usage":{"cost_in_usd_ticks":700000000}}`,
			want:         0.078 + 0.013,
		},
		{
			name:         "quality tiers: edit with several images",
			path:         "/v1/images/edits",
			requestBody:  `{"model":"quality-model","prompt":"merge","images":[{"url":"https://img.example/a.png","type":"image_url"},{"url":"https://img.example/b.png","type":"image_url"},{"url":"https://img.example/c.png","type":"image_url"}]}`,
			upstreamBody: `{"data":[{"url":"https://img.example/1.jpeg"}]}`,
			want:         0.078 + 3*0.013,
		},
		{
			name:         "quality tiers: nothing delivered bills neither output nor input",
			path:         "/v1/images/edits",
			requestBody:  `{"model":"quality-model","prompt":"merge","images":[{"url":"https://img.example/a.png"},{"url":"https://img.example/b.png"}]}`,
			upstreamBody: `{"created":1,"data":[]}`,
			want:         0,
		},
		{
			name:         "quality tiers: unreadable response bills the request",
			path:         "/v1/images/edits",
			requestBody:  `{"model":"quality-model","prompt":"merge","images":[{"url":"https://img.example/a.png"},{"url":"https://img.example/b.png"}]}`,
			upstreamType: "text/html",
			upstreamBody: `<html>not an image response</html>`,
			want:         0.078 + 2*0.013,
		},
		{
			name:         "pixel tiers: recognized sizes survive an unrecognized entry",
			path:         "/v1/images/generations",
			requestBody:  `{"model":"pixel-model","prompt":"a cat","n":3}`,
			upstreamBody: `{"data":[{"url":"https://img.example/1.jpeg","size":"1424x800"},{"image":"https://img.example/2.jpeg"},{"url":"https://img.example/3.jpeg","size":"2496x1664"}]}`,
			want:         0.0585 + 0.117 + 0.117,
		},
		{
			name:         "pixel tiers: usage-reported size under the threshold prices every image",
			path:         "/v1/images/generations",
			requestBody:  `{"model":"pixel-model","prompt":"a cat","size":"1536x1024","n":2}`,
			upstreamBody: `{"data":[{"b64_json":"aGVsbG8="},{"b64_json":"aGVsbG8="}],"usage":{"output_height":1024,"output_width":1536,"input_image_count":0,"input_image_type":"qima_input_1k","output_image_count":2,"output_image_type":"qima_output_1k"}}`,
			want:         2 * 0.0585,
		},
		{
			name:         "pixel tiers: usage-reported size above the threshold",
			path:         "/v1/images/generations",
			requestBody:  `{"model":"pixel-model","prompt":"a cat"}`,
			upstreamBody: `{"data":[{"url":"https://img.example/1.png"}],"usage":{"output_height":1696,"output_width":2528,"input_image_count":0,"output_image_count":1}}`,
			want:         0.117,
		},
		{
			name:         "pixel tiers: usage-reported source images beyond the free one",
			path:         "/v1/images/generations",
			requestBody:  `{"model":"pixel-model","prompt":"merge","image":["https://img.example/a.png","https://img.example/b.png"]}`,
			upstreamBody: `{"data":[{"url":"https://img.example/1.png"}],"usage":{"output_height":1024,"output_width":1024,"input_image_count":2,"output_image_count":1}}`,
			want:         0.0585 + 0.0039,
		},
		{
			name:         "pixel tiers: an entry's own size wins over usage",
			path:         "/v1/images/generations",
			requestBody:  `{"model":"pixel-model","prompt":"a cat"}`,
			upstreamBody: `{"data":[{"url":"https://img.example/1.png","size":"2496x1664"}],"usage":{"output_height":1024,"output_width":1024}}`,
			want:         0.117,
		},
		{
			name:         "pixel tiers: a malformed usage size keeps the counters",
			path:         "/v1/images/generations",
			requestBody:  `{"model":"pixel-model","prompt":"a cat","n":3}`,
			upstreamBody: `{"created":1,"usage":{"output_image_count":2,"input_image_count":2,"output_height":"1024","output_width":[1024]}}`,
			want:         2*0.117 + 0.0039,
		},
		{
			name:         "pixel tiers: a failed image without an error key is not billed",
			path:         "/v1/images/generations",
			requestBody:  `{"model":"pixel-model","prompt":"a cat","n":2}`,
			upstreamBody: `{"data":[{"url":"https://img.example/1.png"},{"code":"DataInspectionFailed","message":"x"}],"usage":{"output_height":1024,"output_width":1024,"input_image_count":0,"output_image_count":1}}`,
			want:         0.0585,
		},
		{
			name:         "pixel tiers: an invalid standard counter gives way to the alias",
			path:         "/v1/images/generations",
			requestBody:  `{"model":"pixel-model","prompt":"a cat"}`,
			upstreamBody: `{"data":[{"url":"https://img.example/1.png"}],"usage":{"input_images":-1,"input_image_count":2,"output_height":1024,"output_width":1024}}`,
			want:         0.0585 + 0.0039,
		},
		{
			name:         "pixel tiers: the batch size covers a billed entry of unknown shape",
			path:         "/v1/images/generations",
			requestBody:  `{"model":"pixel-model","prompt":"a cat","n":2}`,
			upstreamBody: `{"data":[{"url":"https://img.example/1.png"},{"image_url":"https://img.example/2.png"}],"usage":{"output_height":1024,"output_width":1024,"output_image_count":2}}`,
			want:         2 * 0.0585,
		},
		{
			name:         "pixel tiers: without data the reported count is billed",
			path:         "/v1/images/generations",
			requestBody:  `{"model":"pixel-model","prompt":"a cat","n":3}`,
			upstreamBody: `{"created":1,"usage":{"output_height":1024,"output_width":1024,"output_image_count":2}}`,
			want:         2 * 0.0585,
		},
		{
			name:         "pixel tiers: without data a reported zero is free",
			path:         "/v1/images/generations",
			requestBody:  `{"model":"pixel-model","prompt":"a cat","n":2}`,
			upstreamBody: `{"created":1,"usage":{"output_height":1024,"output_width":1024,"output_image_count":0}}`,
			want:         0,
		},
		{
			name:         "pixel tiers: without data the reported count never exceeds the requested one",
			path:         "/v1/images/generations",
			requestBody:  `{"model":"pixel-model","prompt":"a cat","n":2}`,
			upstreamBody: `{"created":1,"usage":{"output_height":1024,"output_width":1024,"output_image_count":7}}`,
			want:         2 * 0.0585,
		},
		{
			name:         "pixel tiers: usage-reported size exactly at the threshold",
			path:         "/v1/images/generations",
			requestBody:  `{"model":"pixel-model","prompt":"a cat"}`,
			upstreamBody: `{"data":[{"url":"https://img.example/1.png"}],"usage":{"output_height":1000,"output_width":2610}}`,
			want:         0.0585,
		},
		{
			name:         "pixel tiers: usage-reported size fills in only for the entry without its own",
			path:         "/v1/images/generations",
			requestBody:  `{"model":"pixel-model","prompt":"a cat","n":2}`,
			upstreamBody: `{"data":[{"url":"https://img.example/1.png","size":"2496x1664"},{"url":"https://img.example/2.png"}],"usage":{"output_height":1024,"output_width":1024}}`,
			want:         0.117 + 0.0585,
		},
		{
			name:         "pixel tiers: valid standard counters win, zero included",
			path:         "/v1/images/generations",
			requestBody:  `{"model":"pixel-model","prompt":"a cat","n":2}`,
			upstreamBody: `{"created":1,"usage":{"generated_images":1,"output_image_count":2,"input_images":0,"input_image_count":3,"output_height":1024,"output_width":1024}}`,
			want:         0.0585,
		},
		{
			name:         "pixel tiers: an unreadable standard counter keeps the other fields",
			path:         "/v1/images/generations",
			requestBody:  `{"model":"pixel-model","prompt":"a cat"}`,
			upstreamBody: `{"data":[{"url":"https://img.example/1.png"}],"usage":{"generated_images":"1","input_image_count":2,"output_height":1024,"output_width":1024}}`,
			want:         0.0585 + 0.0039,
		},
		{
			name:         "pixel tiers: invalid generated count preserves a valid zero input count",
			path:         "/v1/images/generations",
			requestBody:  `{"model":"pixel-model","prompt":"a cat","n":2}`,
			upstreamBody: `{"created":1,"usage":{"generated_images":"1","output_image_count":1,"input_images":0,"input_image_count":2,"output_height":1024,"output_width":1024}}`,
			want:         0.0585,
		},
		{
			name:         "pixel tiers: invalid input count preserves a valid generated count",
			path:         "/v1/images/generations",
			requestBody:  `{"model":"pixel-model","prompt":"a cat","n":2}`,
			upstreamBody: `{"created":1,"usage":{"generated_images":1,"output_image_count":2,"input_images":"2","input_image_count":2,"output_height":1024,"output_width":1024}}`,
			want:         0.0585 + 0.0039,
		},
		{
			name:         "pixel tiers: a stream is still priced by generated_images and input_images only",
			path:         "/v1/images/generations",
			requestBody:  `{"model":"pixel-model","prompt":"a cat","n":3,"stream":true}`,
			upstreamType: "text/event-stream",
			upstreamBody: "data: {\"usage\":{\"generated_images\":2,\"output_height\":1024,\"output_width\":1024}}\n\ndata: {\"usage\":{\"generated_images\":null,\"output_image_count\":1,\"input_image_count\":2}}\n\ndata: [DONE]\n\n",
			want:         2 * 0.117,
		},
		{
			name:         "pixel tiers: a stream request answered with plain JSON",
			path:         "/v1/images/generations",
			requestBody:  `{"model":"pixel-model","prompt":"a cat","stream":true}`,
			upstreamBody: `{"data":[{"url":"https://img.example/1.png"}],"usage":{"output_height":1024,"output_width":1024,"output_image_count":1}}`,
			want:         0.0585,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			upstreamType := tt.upstreamType
			if upstreamType == "" {
				upstreamType = "application/json"
			}
			prx, dbStub := newTieredImageProxy(t, upstreamType, tt.upstreamBody)

			w := sendImageRequest(t, prx, tt.path, tt.requestBody)

			require.Equal(t, http.StatusOK, w.Code)
			require.Len(t, dbStub.loggedEntries, 1)
			assert.InDelta(t, tt.want, dbStub.loggedEntries[0].Spend, 1e-9)
		})
	}
}

// The size and the source images a provider states in usage price the image the
// same on a direct credential and through another router, in the spend log and
// in the client's usage.cost.
func TestProxyRequest_ImageUsageSizeThroughEveryHop(t *testing.T) {
	const upstreamBody = `{"data":[{"url":"https://img.example/1.png"}],"usage":{"output_height":1024,"output_width":1024,"input_image_count":2,"output_image_count":1}}`
	const want = 0.0585 + 0.0039

	for _, credentialType := range []config.ProviderType{config.ProviderTypeOpenAI, config.ProviderTypeProxy, config.ProviderTypeAIR} {
		t.Run(string(credentialType), func(t *testing.T) {
			prx, dbStub := newImageBillingProxyForCredential(t, credentialType, http.StatusOK, "application/json", upstreamBody)
			prx.priceRegistry = tieredImagePriceRegistry(t)
			prx.responseCostInBody = true

			w := sendImageRequest(t, prx, "/v1/images/generations", `{"model":"pixel-model","prompt":"merge","image":["https://img.example/a.png","https://img.example/b.png"]}`)

			require.Equal(t, http.StatusOK, w.Code)
			require.Len(t, dbStub.loggedEntries, 1)
			assert.InDelta(t, want, dbStub.loggedEntries[0].Spend, 1e-9)
			var response struct {
				Usage struct {
					Cost float64 `json:"cost"`
				} `json:"usage"`
			}
			require.NoError(t, json.Unmarshal(w.Body.Bytes(), &response))
			assert.InDelta(t, want, response.Usage.Cost, 1e-9)
		})
	}
}

func TestProxyRequest_ImageTieredBillingMultipartEdit(t *testing.T) {
	prx, dbStub := newTieredImageProxy(t, "application/json", `{"data":[{"b64_json":"aGVsbG8="}]}`)

	var buf bytes.Buffer
	form := multipart.NewWriter(&buf)
	require.NoError(t, form.WriteField("model", "quality-model"))
	require.NoError(t, form.WriteField("prompt", "merge these"))
	require.NoError(t, form.WriteField("quality", "low"))
	require.NoError(t, form.WriteField("resolution", "2k"))
	for _, name := range []string{"a.png", "b.png"} {
		part, err := form.CreateFormFile("image[]", name)
		require.NoError(t, err)
		_, err = part.Write([]byte("\x89PNG\r\n\x1a\n"))
		require.NoError(t, err)
	}
	mask, err := form.CreateFormFile("mask", "mask.png")
	require.NoError(t, err)
	_, err = mask.Write([]byte("\x89PNG\r\n\x1a\n"))
	require.NoError(t, err)
	require.NoError(t, form.Close())

	req := httptest.NewRequest(http.MethodPost, "/v1/images/edits", &buf)
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", form.FormDataContentType())
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, req)

	require.Equal(t, http.StatusOK, w.Code)
	require.Len(t, dbStub.loggedEntries, 1)
	// 2k low output plus two source images; the mask is not a source image.
	assert.InDelta(t, 0.078+2*0.013, dbStub.loggedEntries[0].Spend, 1e-9)
}
