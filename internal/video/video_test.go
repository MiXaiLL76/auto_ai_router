package video

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

type testResolver map[string]Principal

func (r testResolver) ResolvePrincipal(w http.ResponseWriter, req *http.Request, model string) (Principal, error) {
	p, ok := r[strings.TrimPrefix(req.Header.Get("Authorization"), "Bearer ")]
	if !ok {
		http.Error(w, "authentication required", http.StatusUnauthorized)
		return Principal{}, ErrAuthentication
	}
	if model != "" && model != "runway/gen4.5" && model != "runway/gen4_turbo" {
		return Principal{}, ErrAuthentication
	}
	return p, nil
}

type testBilling struct {
	mu                 sync.Mutex
	reserved, settled  int
	reserveErr         error
	charged            string
	settlementFailures int
	failures           []string
}

func (b *testBilling) Reserve(_ context.Context, j *Job, _ string) (Reservation, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.reserved++
	if b.reserveErr != nil {
		return Reservation{}, b.reserveErr
	}
	return Reservation{ID: "res_" + j.ID, Handle: "opaque", Amount: j.QuotedAmount, Currency: "USD"}, nil
}
func (b *testBilling) Settle(_ context.Context, _ *Job, _ string) error {
	b.mu.Lock()
	b.settled++
	b.mu.Unlock()
	return nil
}
func (b *testBilling) Release(_ context.Context, j *Job, _ string) error {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.settlementFailures > 0 {
		b.settlementFailures--
		return errors.New("billing temporarily unavailable")
	}
	reason := first(j.ProviderCostReason, j.ErrorCode)
	if j.ProviderCost != "" {
		b.charged = j.ProviderCost + " " + reason
	}
	b.failures = append(b.failures, reason)
	return nil
}

func TestVideoEndToEnd(t *testing.T) {
	video := []byte("deterministic-video")
	polls := 0
	providerHTTP := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer runway-secret" || r.Header.Get("X-Runway-Version") != "2024-11-06" {
			t.Errorf("missing provider headers")
		}
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/v1/text_to_video":
			if r.Header.Get("Idempotency-Key") == "" {
				t.Errorf("missing provider idempotency key")
			}
			_, _ = io.WriteString(w, `{"id":"task-1"}`)
		case r.Method == http.MethodGet && r.URL.Path == "/v1/tasks/task-1":
			polls++
			if polls == 1 {
				_, _ = io.WriteString(w, `{"id":"task-1","status":"RUNNING"}`)
			} else {
				_, _ = io.WriteString(w, `{"id":"task-1","status":"SUCCEEDED","output":["data:video/mp4;base64,`+base64.StdEncoding.EncodeToString(video)+`"]}`)
			}
		default:
			http.NotFound(w, r)
		}
	}))
	defer providerHTTP.Close()
	provider, err := NewRunwayClient(RunwayConfig{BaseURL: providerHTTP.URL, APIKey: "runway-secret"})
	if err != nil {
		t.Fatal(err)
	}
	repo := NewMemoryStore()
	objects := NewMemoryObjectStore()
	billing := new(testBilling)
	svc, err := NewService(ServiceConfig{Store: repo, Objects: objects, Billing: billing})
	if err != nil {
		t.Fatal(err)
	}
	p := Principal{OrganizationID: "org-a", APIKeyHash: "hash-a", UserID: "user-a", TeamID: "team-a", BillingTeamID: "billing-a", PriceProfileID: "r8", PriceProfileSHA256: "sha256:price", RatePerSecond: "0.07", Currency: "USD"}
	h, err := NewHandler(HandlerConfig{Service: svc, Resolver: testResolver{"key-a": p, "key-b": {OrganizationID: "org-b"}}, UploadSigningKey: bytes.Repeat([]byte("k"), 32)})
	if err != nil {
		t.Fatal(err)
	}
	body := `{"model":"runway/gen4.5","prompt":"a calm sea","duration_seconds":5}`
	request := func(token, idem string) *httptest.ResponseRecorder {
		req := httptest.NewRequest(http.MethodPost, "/v1/videos", strings.NewReader(body))
		req.Header.Set("Authorization", "Bearer "+token)
		req.Header.Set("Idempotency-Key", idem)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		return rec
	}
	body = `{"model":"runway/gen4.5","prompt":"a calm sea","duration_seconds":5,"negative_prompt":"dog"}`
	if rec := request("key-a", "negative"); rec.Code != http.StatusBadRequest {
		t.Fatalf("negative_prompt status %d body %s", rec.Code, rec.Body.String())
	}
	body = `{"model":"runway/gen4.5","prompt":"a calm sea","duration_seconds":5}`
	first := request("key-a", "stable")
	if first.Code != http.StatusOK {
		t.Fatalf("create status %d body %s", first.Code, first.Body.String())
	}
	var created map[string]any
	if err = json.Unmarshal(first.Body.Bytes(), &created); err != nil {
		t.Fatal(err)
	}
	id := created["id"].(string)
	second := request("key-a", "stable")
	var replay map[string]any
	_ = json.Unmarshal(second.Body.Bytes(), &replay)
	if replay["id"] != id {
		t.Fatalf("idempotent replay created %v", replay["id"])
	}
	if billing.reserved != 1 {
		t.Fatalf("reservations %d", billing.reserved)
	}
	foreign := httptest.NewRequest(http.MethodGet, "/v1/videos/"+id, nil)
	foreign.Header.Set("Authorization", "Bearer key-b")
	foreignRec := httptest.NewRecorder()
	h.ServeHTTP(foreignRec, foreign)
	if foreignRec.Code != http.StatusNotFound {
		t.Fatalf("cross-org status %d", foreignRec.Code)
	}
	base := time.Now().UTC().Add(time.Hour)
	tick := 0
	now := func() time.Time { tick++; return base.Add(time.Duration(tick) * time.Second) }
	worker, err := NewWorker(WorkerConfig{Store: repo, Provider: provider, Objects: objects, Billing: billing, ID: "worker", PollInterval: time.Nanosecond, Now: now})
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 6; i++ {
		if err = worker.RunOnce(t.Context()); err != nil {
			t.Fatalf("worker step %d: %v", i, err)
		}
	}
	get := httptest.NewRequest(http.MethodGet, "/v1/videos/"+id, nil)
	get.Header.Set("Authorization", "Bearer key-a")
	getRec := httptest.NewRecorder()
	h.ServeHTTP(getRec, get)
	if getRec.Code != http.StatusOK || !strings.Contains(getRec.Body.String(), `"status":"completed"`) {
		t.Fatalf("get status %d body %s", getRec.Code, getRec.Body.String())
	}
	content := httptest.NewRequest(http.MethodGet, "/v1/videos/"+id+"/content", nil)
	content.Header.Set("Authorization", "Bearer key-a")
	contentRec := httptest.NewRecorder()
	h.ServeHTTP(contentRec, content)
	if contentRec.Code != http.StatusOK || !bytes.Equal(contentRec.Body.Bytes(), video) {
		t.Fatalf("content status %d body %q", contentRec.Code, contentRec.Body.Bytes())
	}
	require.Equal(t, `"`+digest(video)+`"`, contentRec.Header().Get("ETag"))
	rangeRequest := httptest.NewRequest(http.MethodGet, "/v1/videos/"+id+"/content", nil)
	rangeRequest.Header.Set("Authorization", "Bearer key-a")
	rangeRequest.Header.Set("Range", "bytes=0-4")
	rangeResponse := httptest.NewRecorder()
	h.ServeHTTP(rangeResponse, rangeRequest)
	require.Equal(t, http.StatusPartialContent, rangeResponse.Code)
	require.Equal(t, video[:5], rangeResponse.Body.Bytes())
	headRequest := httptest.NewRequest(http.MethodHead, "/v1/videos/"+id+"/content", nil)
	headRequest.Header.Set("Authorization", "Bearer key-a")
	headResponse := httptest.NewRecorder()
	h.ServeHTTP(headResponse, headRequest)
	require.Equal(t, http.StatusOK, headResponse.Code)
	require.Empty(t, headResponse.Body.Bytes())
	if billing.settled != 1 || len(billing.failures) != 0 {
		t.Fatalf("billing settled=%d failures=%v", billing.settled, billing.failures)
	}
}

func TestUploadLifecycleAndLimits(t *testing.T) {
	repo := NewMemoryStore()
	objects := NewMemoryObjectStore()
	svc, _ := NewService(ServiceConfig{Store: repo, Objects: objects, Billing: NoopBilling{}})
	p := Principal{OrganizationID: "org-a"}
	h, _ := NewHandler(HandlerConfig{Service: svc, Resolver: testResolver{"key-a": p}, UploadSigningKey: bytes.Repeat([]byte("s"), 32)})
	png := append([]byte{137, 80, 78, 71, 13, 10, 26, 10}, []byte("payload")...)
	sum := sha256.Sum256(png)
	createBody := `{"purpose":"video_input_image","mime":"image/png","size_bytes":` + strconv.Itoa(len(png)) + `,"sha256":"` + hex.EncodeToString(sum[:]) + `"}`
	req := httptest.NewRequest(http.MethodPost, "/v1/media/uploads", strings.NewReader(createBody))
	req.Header.Set("Authorization", "Bearer key-a")
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusCreated {
		t.Fatalf("create upload %d %s", rec.Code, rec.Body.String())
	}
	var created map[string]any
	_ = json.Unmarshal(rec.Body.Bytes(), &created)
	uploadURL := created["upload_url"].(string)
	id := created["id"].(string)
	put := httptest.NewRequest(http.MethodPut, uploadURL, bytes.NewReader(png))
	put.Header.Set("Authorization", "Bearer key-a")
	put.Header.Set("Content-Type", "image/png")
	putRec := httptest.NewRecorder()
	h.ServeHTTP(putRec, put)
	if putRec.Code != http.StatusOK {
		t.Fatalf("put %d %s", putRec.Code, putRec.Body.String())
	}
	complete := httptest.NewRequest(http.MethodPost, "/v1/media/uploads/"+id+"/complete", nil)
	complete.Header.Set("Authorization", "Bearer key-a")
	completeRec := httptest.NewRecorder()
	h.ServeHTTP(completeRec, complete)
	if completeRec.Code != http.StatusOK {
		t.Fatalf("complete %d %s", completeRec.Code, completeRec.Body.String())
	}
	bad := UploadRequest{Purpose: "video_input_image", MIME: "image/png", SizeBytes: MaxImageBytes + 1, SHA256: strings.Repeat("a", 64)}
	if _, err := svc.CreateUpload(t.Context(), "org-a", bad); err != ErrInvalid {
		t.Fatalf("oversize upload error %v", err)
	}
}

func TestLegacyInputReferenceRemainsInert(t *testing.T) {
	repo := NewMemoryStore()
	objects := NewMemoryObjectStore()
	billing := new(testBilling)
	service, err := NewService(ServiceConfig{Store: repo, Objects: objects, Billing: billing})
	require.NoError(t, err)
	principal := Principal{
		OrganizationID: "org-a", PriceProfileID: "r8", PriceProfileSHA256: "sha",
		RatePerSecond: "0.07", Currency: "USD",
	}
	job, duplicate, err := service.Create(t.Context(), principal, "legacy-input-reference", CreateRequest{
		Model: "runway/gen4.5", Prompt: "test", DurationSeconds: 5,
		InputReference: map[string]any{"file_id": "file_123"},
	})
	require.NoError(t, err)
	require.False(t, duplicate)
	require.Empty(t, job.Request.InputImageID)
	require.Empty(t, job.Request.InputImageURL)
	require.Equal(t, map[string]any{"file_id": "file_123"}, job.Request.InputReference)
	require.Equal(t, 1, billing.reserved)
}

func TestRunwayRatioCompatibility(t *testing.T) {
	require.Equal(t, "720:1280", runwayRatioFromSize("720x1280"))
	require.Equal(t, "1280:720", runwayRatioFromSize("1920x1080"))
	require.Equal(t, "832:1104", runwayRatio("3:4"))
}

func TestRunwayRequestValidationPrecedesBilling(t *testing.T) {
	repo := NewMemoryStore()
	billing := new(testBilling)
	service, err := NewService(ServiceConfig{
		Store: repo, Objects: NewMemoryObjectStore(), Billing: billing,
	})
	require.NoError(t, err)
	principal := Principal{
		OrganizationID: "org-a", PriceProfileID: "r8", PriceProfileSHA256: "sha",
		RatePerSecond: "0.07", Currency: "USD",
	}

	negativeSeed, bigSeed, maxSeed := int64(-1), int64(math.MaxUint32)+1, int64(math.MaxUint32)
	invalid := []CreateRequest{
		{Model: "runway/gen4_turbo", Prompt: "image required", DurationSeconds: 5, AspectRatio: "16:9"},
		{Model: "runway/gen4.5", Prompt: "too short", DurationSeconds: 1, AspectRatio: "16:9"},
		{Model: "runway/gen4.5", Prompt: "too long", DurationSeconds: 11, AspectRatio: "16:9"},
		{Model: "runway/gen4.5", Prompt: "text mode ratio", DurationSeconds: 5, AspectRatio: "1:1"},
		{Model: "runway/gen4_turbo", Prompt: "unknown file", DurationSeconds: 5, AspectRatio: "1:1", InputImageID: "file_123"},
		{Model: "runway/gen4_turbo", Prompt: "legacy reference is not image input", DurationSeconds: 5, AspectRatio: "1:1", InputReference: map[string]any{"file_id": "file_123"}},
		{Model: "runway/unsupported", Prompt: "unsupported", DurationSeconds: 5, AspectRatio: "16:9"},
		{Model: "runway/gen4_turbo", Prompt: "upscaled size", DurationSeconds: 2, Size: "1920x1080", InputImageURL: "https://example.com/frame.png"},
		{Model: "runway/gen4.5", Prompt: "high quality", DurationSeconds: 5, Quality: "high"},
		{Model: "runway/gen4.5", Prompt: "size and ratio", DurationSeconds: 5, Size: "1280x720", AspectRatio: "16:9"},
		{Model: "runway/gen4.5", Prompt: "negative", DurationSeconds: 5, NegativePrompt: "dog"},
		{Model: "runway/gen4.5", Prompt: strings.Repeat("a", 1001), DurationSeconds: 5},
		{Model: "runway/gen4.5", Prompt: strings.Repeat("😀", 501), DurationSeconds: 5},
		{Model: "runway/gen4.5", Prompt: "negative seed", DurationSeconds: 5, Seed: &negativeSeed},
		{Model: "runway/gen4.5", Prompt: "seed over uint32", DurationSeconds: 5, Seed: &bigSeed},
	}
	for index, request := range invalid {
		_, _, createErr := service.Create(t.Context(), principal, "invalid-"+strconv.Itoa(index), request)
		require.Error(t, createErr, "request %d", index)
	}
	require.Zero(t, billing.reserved)

	valid := []CreateRequest{
		{Model: "runway/gen4.5", Prompt: "text landscape", DurationSeconds: 2, AspectRatio: "16:9"},
		{Model: "runway/gen4.5", Prompt: "text portrait", DurationSeconds: 10, AspectRatio: "9:16"},
		{Model: "runway/gen4.5", Prompt: "image square", DurationSeconds: 5, AspectRatio: "1:1", InputImageURL: "https://example.com/frame.png"},
		{Model: "runway/gen4_turbo", Prompt: "image wide", DurationSeconds: 5, AspectRatio: "1584:672", InputImageURL: "https://example.com/frame.png"},
		{Model: "runway/gen4_turbo", Prompt: "image size", DurationSeconds: 5, Size: "720x1280", Quality: "standard", InputImageURL: "https://example.com/frame.png"},
		{Model: "runway/gen4.5", Prompt: strings.Repeat("😀", 500), DurationSeconds: 5, Seed: &maxSeed},
	}
	for index, request := range valid {
		_, _, createErr := service.Create(t.Context(), principal, "valid-"+strconv.Itoa(index), request)
		require.NoError(t, createErr, "request %d", index)
	}
	require.Equal(t, len(valid), billing.reserved)
}

func TestCustomModelNames(t *testing.T) {
	models := map[string]string{"my-video": "gen4.5", "fast": "gen4_turbo"}
	service, err := NewService(ServiceConfig{
		Store: NewMemoryStore(), Objects: NewMemoryObjectStore(), Billing: NoopBilling{}, Models: models,
	})
	require.NoError(t, err)
	principal := Principal{APIKeyHash: "key", RatePerSecond: "0.07", Currency: "USD"}

	job, _, err := service.Create(t.Context(), principal, "custom", CreateRequest{Model: "my-video", Prompt: "test"})
	require.NoError(t, err)
	require.Equal(t, "my-video", job.Request.Model)
	// The image requirement follows the provider model, not the public name.
	_, _, err = service.Create(t.Context(), principal, "no-image", CreateRequest{Model: "fast", Prompt: "test"})
	require.ErrorIs(t, err, ErrInvalid)
	_, _, err = service.Create(t.Context(), principal, "unknown", CreateRequest{Model: "runway/gen4.5", Prompt: "test"})
	require.ErrorIs(t, err, ErrUnsupportedModel)

	var sent map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&sent)
		_, _ = io.WriteString(w, `{"id":"task"}`)
	}))
	defer server.Close()
	client, err := NewRunwayClient(RunwayConfig{BaseURL: server.URL, APIKey: "secret", Models: models})
	require.NoError(t, err)
	_, err = client.Submit(t.Context(), job, "")
	require.NoError(t, err)
	require.Equal(t, "gen4.5", sent["model"])
}

func TestRunwaySupportsExplainsRejection(t *testing.T) {
	err := runwaySupports(CreateRequest{Prompt: "p", Size: "1920x1080"})
	require.ErrorIs(t, err, ErrInvalid)
	require.Contains(t, err.Error(), `size "1920x1080" is not supported by Runway`)
	require.NoError(t, runwaySupports(CreateRequest{Prompt: "p", Size: "720p", Quality: "standard"}))
}

func TestUploadedImageDataURILimit(t *testing.T) {
	for _, mime := range []string{"image/png", "image/jpeg", "image/webp"} {
		prefixLength := len("data:" + mime + ";base64,")
		require.LessOrEqual(t, prefixLength+base64.StdEncoding.EncodedLen(MaxImageBytes), MaxImageDataURIBytes)
		require.Greater(t, prefixLength+base64.StdEncoding.EncodedLen(MaxImageBytes+1), MaxImageDataURIBytes)
	}
}

func TestRunwaySubmitModesAndDeleteCancellation(t *testing.T) {
	var requests int
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests++
		switch requests {
		case 1:
			require.Equal(t, http.MethodPost, r.Method)
			require.Equal(t, "/v1/image_to_video", r.URL.Path)
			var payload map[string]any
			require.NoError(t, json.NewDecoder(r.Body).Decode(&payload))
			require.Equal(t, "gen4_turbo", payload["model"])
			require.Equal(t, "960:960", payload["ratio"])
			require.Equal(t, float64(2), payload["duration"])
			require.Equal(t, "https://example.com/frame.png", payload["promptImage"])
			_, _ = io.WriteString(w, `{"id":"turbo-task"}`)
		case 2:
			require.Equal(t, http.MethodPost, r.Method)
			require.Equal(t, "/v1/text_to_video", r.URL.Path)
			var payload map[string]any
			require.NoError(t, json.NewDecoder(r.Body).Decode(&payload))
			require.Equal(t, "gen4.5", payload["model"])
			require.Equal(t, "720:1280", payload["ratio"])
			require.Equal(t, float64(10), payload["duration"])
			require.NotContains(t, payload, "promptImage")
			_, _ = io.WriteString(w, `{"id":"gen45-task"}`)
		case 3:
			require.Equal(t, http.MethodDelete, r.Method)
			require.Equal(t, "/v1/tasks/turbo-task", r.URL.Path)
			w.WriteHeader(http.StatusNoContent)
		case 4:
			require.Equal(t, http.MethodDelete, r.Method)
			require.Equal(t, "/v1/tasks/already-gone", r.URL.Path)
			w.WriteHeader(http.StatusNotFound)
		default:
			t.Fatalf("unexpected provider request %s %s", r.Method, r.URL.Path)
		}
	}))
	defer server.Close()

	client, err := NewRunwayClient(RunwayConfig{BaseURL: server.URL, APIKey: "secret"})
	require.NoError(t, err)
	turboID, err := client.Submit(t.Context(), &Job{ID: "job-turbo", Request: CreateRequest{
		Model: "runway/gen4_turbo", Prompt: "square", DurationSeconds: 2, AspectRatio: "1:1",
	}}, "https://example.com/frame.png")
	require.NoError(t, err)
	require.Equal(t, "turbo-task", turboID)
	gen45ID, err := client.Submit(t.Context(), &Job{ID: "job-gen45", Request: CreateRequest{
		Model: "runway/gen4.5", Prompt: "portrait", DurationSeconds: 10, AspectRatio: "9:16",
	}}, "")
	require.NoError(t, err)
	require.Equal(t, "gen45-task", gen45ID)
	require.NoError(t, client.Cancel(t.Context(), turboID))
	require.NoError(t, client.Cancel(t.Context(), "already-gone"))
	require.Equal(t, 4, requests)
}

func TestCancelBeforeSubmitReleasesWithoutProviderCall(t *testing.T) {
	repo := NewMemoryStore()
	objects := NewMemoryObjectStore()
	billing := new(testBilling)
	service, err := NewService(ServiceConfig{Store: repo, Objects: objects, Billing: billing})
	require.NoError(t, err)
	principal := Principal{
		OrganizationID: "org-a", PriceProfileID: "r8", PriceProfileSHA256: "sha",
		RatePerSecond: "0.07", Currency: "USD",
	}
	job, _, err := service.Create(t.Context(), principal, "cancel", CreateRequest{
		Model: "runway/gen4.5", Prompt: "test", DurationSeconds: 5,
	})
	require.NoError(t, err)
	job, err = service.Cancel(t.Context(), principal.OrganizationID, job.ID)
	require.NoError(t, err)
	require.Equal(t, StateCancelRequested, job.State)
	provider := &neverProvider{}
	worker, err := NewWorker(WorkerConfig{
		Store: repo, Provider: provider, Objects: objects, Billing: billing,
		ID: "cancel-worker", Now: func() time.Time { return time.Now().UTC().Add(time.Hour) },
	})
	require.NoError(t, err)
	require.NoError(t, worker.RunOnce(t.Context()))
	require.NoError(t, worker.RunOnce(t.Context()))
	job, err = service.Get(t.Context(), principal.OrganizationID, job.ID)
	require.NoError(t, err)
	require.Equal(t, StatusCancelled, job.Status)
	require.Equal(t, []string{"cancelled"}, billing.failures)
	require.Equal(t, 0, provider.calls)
}

type neverProvider struct{ calls int }

func (p *neverProvider) Submit(context.Context, *Job, string) (string, error) {
	p.calls++
	return "", errors.New("unexpected submit")
}
func (p *neverProvider) Poll(context.Context, string) (ProviderResult, error) {
	p.calls++
	return ProviderResult{}, errors.New("unexpected poll")
}
func (p *neverProvider) Cancel(context.Context, string) error {
	p.calls++
	return errors.New("unexpected cancel")
}

func TestAmbiguousSubmitIsNotRetried(t *testing.T) {
	repo := NewMemoryStore()
	objects := NewMemoryObjectStore()
	billing := new(testBilling)
	service, err := NewService(ServiceConfig{Store: repo, Objects: objects, Billing: billing})
	require.NoError(t, err)
	principal := Principal{
		OrganizationID: "org-a", PriceProfileID: "r8", PriceProfileSHA256: "sha",
		RatePerSecond: "0.07", Currency: "USD",
	}
	job, _, err := service.Create(t.Context(), principal, "ambiguous", CreateRequest{
		Model: "runway/gen4.5", Prompt: "test", DurationSeconds: 5,
	})
	require.NoError(t, err)
	provider := &neverProvider{}
	worker, err := NewWorker(WorkerConfig{
		Store: repo, Provider: provider, Objects: objects, Billing: billing,
		ID: "ambiguous-worker", Now: func() time.Time { return time.Now().UTC().Add(time.Hour) },
	})
	require.NoError(t, err)
	require.NoError(t, worker.RunOnce(t.Context()))
	require.NoError(t, worker.RunOnce(t.Context()))
	job, err = service.Get(t.Context(), principal.OrganizationID, job.ID)
	require.NoError(t, err)
	require.Equal(t, StateSubmissionUnknown, job.State)
	require.Equal(t, StatusFailed, job.Status)
	require.Equal(t, 1, provider.calls)
	require.ErrorIs(t, worker.RunOnce(t.Context()), ErrNotFound)
	require.Equal(t, 1, provider.calls)
	require.Equal(t, []string{"submission_unknown"}, billing.failures)
}

func TestRecoveredSubmittingJobIsNotSubmittedAgain(t *testing.T) {
	repo := NewMemoryStore()
	objects := NewMemoryObjectStore()
	billing := new(testBilling)
	service, err := NewService(ServiceConfig{Store: repo, Objects: objects, Billing: billing})
	require.NoError(t, err)
	principal := Principal{
		OrganizationID: "org-a", PriceProfileID: "r8", PriceProfileSHA256: "sha",
		RatePerSecond: "0.07", Currency: "USD",
	}
	job, _, err := service.Create(t.Context(), principal, "crash-window", CreateRequest{
		Model: "runway/gen4.5", Prompt: "test", DurationSeconds: 5,
	})
	require.NoError(t, err)
	now := time.Now().UTC().Add(time.Hour)
	claimed, err := repo.ClaimJob(t.Context(), "worker-before-crash", now, 5*time.Minute)
	require.NoError(t, err)
	ready, err := repo.Transition(t.Context(), claimed, StateReadyToSubmit, JobUpdate{})
	require.NoError(t, err)
	claimed, err = repo.ClaimJob(t.Context(), "worker-before-crash", now.Add(time.Second), 5*time.Minute)
	require.NoError(t, err)
	require.Equal(t, ready.ID, claimed.ID)
	submitting, err := repo.Transition(t.Context(), claimed, StateSubmitting, JobUpdate{RetainLease: true})
	require.NoError(t, err)
	require.Equal(t, StateSubmitting, submitting.State)

	provider := &neverProvider{}
	worker, err := NewWorker(WorkerConfig{
		Store: repo, Provider: provider, Objects: objects, Billing: billing,
		ID: "worker-after-crash", Now: func() time.Time { return now.Add(10 * time.Minute) },
	})
	require.NoError(t, err)
	require.NoError(t, worker.RunOnce(t.Context()))
	job, err = service.Get(t.Context(), principal.OrganizationID, job.ID)
	require.NoError(t, err)
	require.Equal(t, StateSubmissionUnknown, job.State)
	require.Zero(t, provider.calls)
}

// Only a quota refusal rejects a new job. Any other reservation failure keeps
// it in reserving for the worker, which rejects it once retries run out.
func TestReserveFailureKeepsJobUnlessQuotaRefused(t *testing.T) {
	repo := NewMemoryStore()
	billing := &testBilling{reserveErr: errors.New("database unavailable")}
	service, err := NewService(ServiceConfig{Store: repo, Objects: NewMemoryObjectStore(), Billing: billing})
	require.NoError(t, err)
	principal := Principal{OrganizationID: "org-a", PriceProfileID: "r8", PriceProfileSHA256: "sha", RatePerSecond: "0.07", Currency: "USD"}
	request := CreateRequest{Model: "runway/gen4.5", Prompt: "test", DurationSeconds: 5, AspectRatio: "16:9"}

	job, _, err := service.Create(t.Context(), principal, "transient", request)
	require.NoError(t, err)
	require.Equal(t, StateReserving, job.State)
	require.Equal(t, StatusQueued, job.Status)

	worker, err := NewWorker(WorkerConfig{
		Store: repo, Provider: &neverProvider{}, Objects: NewMemoryObjectStore(), Billing: billing,
		MaxAttempts: 1, Now: func() time.Time { return time.Now().Add(time.Hour) },
	})
	require.NoError(t, err)
	require.NoError(t, worker.RunOnce(t.Context())) // rejects
	require.NoError(t, worker.RunOnce(t.Context())) // records the failure
	job, err = repo.GetJob(t.Context(), "org-a", job.ID)
	require.NoError(t, err)
	require.Equal(t, StateFailed, job.State)
	require.Equal(t, "internal_error", job.ErrorCode)

	billing.reserveErr = ErrQuota
	_, _, err = service.Create(t.Context(), principal, "quota", request)
	require.ErrorIs(t, err, ErrQuota)
	require.NoError(t, worker.RunOnce(t.Context()))
	require.Equal(t, []string{"internal_error", "insufficient_quota"}, billing.failures)
}

type failingActivateStore struct{ *MemoryStore }

func (failingActivateStore) ActivateJob(context.Context, *Job, Reservation) (*Job, error) {
	return nil, errors.New("connection reset")
}

type cancellingBilling struct {
	testBilling
	store *MemoryStore
}

func (b *cancellingBilling) Reserve(ctx context.Context, j *Job, _ string) (Reservation, error) {
	_, _ = b.store.RequestCancel(ctx, j.OrganizationID, j.ID)
	return Reservation{}, ErrStateChanged
}

// Once the hold may be committed, Create hands the client its job instead of
// an error, so a retry cannot start a second charged job.
func TestCreateReturnsJobWhenActivationOrReservationRaces(t *testing.T) {
	principal := Principal{OrganizationID: "org-a", PriceProfileID: "r8", PriceProfileSHA256: "sha", RatePerSecond: "0.07", Currency: "USD"}
	request := CreateRequest{Model: "runway/gen4.5", Prompt: "test", DurationSeconds: 5, AspectRatio: "16:9"}

	repo := NewMemoryStore()
	service, err := NewService(ServiceConfig{Store: failingActivateStore{repo}, Objects: NewMemoryObjectStore(), Billing: new(testBilling)})
	require.NoError(t, err)
	job, _, err := service.Create(t.Context(), principal, "activate-fails", request)
	require.NoError(t, err)
	require.Equal(t, StateReserving, job.State)

	repo = NewMemoryStore()
	service, err = NewService(ServiceConfig{Store: repo, Objects: NewMemoryObjectStore(), Billing: &cancellingBilling{store: repo}})
	require.NoError(t, err)
	job, _, err = service.Create(t.Context(), principal, "cancelled", request)
	require.NoError(t, err)
	require.Equal(t, StateCancelRequested, job.State)
}

type failingRejectStore struct{ *MemoryStore }

func (failingRejectStore) RejectJob(context.Context, *Job, string, string) (*Job, error) {
	return nil, errors.New("connection reset")
}

// A quota refusal answers 402 only once it is saved. Otherwise the job could
// still run later, so the client gets the job and its ID instead.
func TestCreateAnswers402OnlyAfterSavingTheRefusal(t *testing.T) {
	principal := Principal{OrganizationID: "org-a", PriceProfileID: "r8", PriceProfileSHA256: "sha", RatePerSecond: "0.07", Currency: "USD"}
	request := CreateRequest{Model: "runway/gen4.5", Prompt: "test", DurationSeconds: 5, AspectRatio: "16:9"}
	repo := NewMemoryStore()
	billing := &testBilling{reserveErr: ErrQuota}
	service, err := NewService(ServiceConfig{Store: failingRejectStore{repo}, Objects: NewMemoryObjectStore(), Billing: billing})
	require.NoError(t, err)
	job, _, err := service.Create(t.Context(), principal, "reject-fails", request)
	require.NoError(t, err)
	require.Equal(t, StateReserving, job.State)
	require.Empty(t, billing.failures, "a job that may still run must not be logged as failed")
}

// lostRejectReplyStore saves the refusal but loses the reply.
type lostRejectReplyStore struct{ *MemoryStore }

func (s lostRejectReplyStore) RejectJob(ctx context.Context, j *Job, code, message string) (*Job, error) {
	if _, err := s.MemoryStore.RejectJob(ctx, j, code, message); err != nil {
		return nil, err
	}
	return nil, errors.New("connection reset")
}

// A saved refusal is recorded by any later worker, however Create ended, and
// the client sees the job as failed while the record is retried.
func TestSavedRefusalIsRecordedAfterRestartAndRetry(t *testing.T) {
	principal := Principal{OrganizationID: "org-a", PriceProfileID: "r8", PriceProfileSHA256: "sha", RatePerSecond: "0.07", Currency: "USD"}
	request := CreateRequest{Model: "runway/gen4.5", Prompt: "test", DurationSeconds: 5, AspectRatio: "16:9"}
	repo := NewMemoryStore()
	for name, store := range map[string]Store{"saved": repo, "reply lost": lostRejectReplyStore{repo}} {
		t.Run(name, func(t *testing.T) {
			service, err := NewService(ServiceConfig{Store: store, Objects: NewMemoryObjectStore(), Billing: &testBilling{reserveErr: ErrQuota}})
			require.NoError(t, err)
			_, _, err = service.Create(t.Context(), principal, name, request)
			require.ErrorIs(t, err, ErrQuota)

			// A new worker with its own billing stands for the restarted process.
			billing := &testBilling{settlementFailures: 1}
			clock := time.Now().UTC()
			worker, err := NewWorker(WorkerConfig{
				Store: repo, Provider: &neverProvider{}, Objects: NewMemoryObjectStore(), Billing: billing,
				Now: func() time.Time { clock = clock.Add(time.Hour); return clock },
			})
			require.NoError(t, err)
			for _, want := range []State{StateReleasing, StateFailed} {
				require.NoError(t, worker.RunOnce(t.Context()))
				job, _, err := service.Create(t.Context(), principal, name, request)
				require.NoError(t, err)
				require.Equal(t, want, job.State)
				require.Equal(t, StatusFailed, job.Status)
			}
			require.Equal(t, []string{"insufficient_quota"}, billing.failures)
			require.ErrorIs(t, worker.RunOnce(t.Context()), ErrNotFound)
		})
	}
}

// A key without an organization owns its jobs: another key cannot see them.
func TestKeyWithoutOrganizationOwnsItsJobs(t *testing.T) {
	repo := NewMemoryStore()
	service, err := NewService(ServiceConfig{Store: repo, Objects: NewMemoryObjectStore(), Billing: new(testBilling)})
	require.NoError(t, err)
	owner := Principal{APIKeyHash: "key-a", RatePerSecond: "0.05", Currency: "USD"}
	job, _, err := service.Create(t.Context(), owner, "own", CreateRequest{Model: "runway/gen4.5", Prompt: "test", DurationSeconds: 2, AspectRatio: "16:9"})
	require.NoError(t, err)
	require.Equal(t, "0.10", job.QuotedAmount)

	_, err = service.Get(t.Context(), owner.Scope(), job.ID)
	require.NoError(t, err)
	other := Principal{APIKeyHash: "key-b"}
	_, err = service.Get(t.Context(), other.Scope(), job.ID)
	require.ErrorIs(t, err, ErrNotFound)

	// An organization principal still needs its price profile.
	_, _, err = service.Create(t.Context(), Principal{OrganizationID: "org", RatePerSecond: "0.05", Currency: "USD"}, "org", CreateRequest{Model: "runway/gen4.5", Prompt: "test", DurationSeconds: 2, AspectRatio: "16:9"})
	require.ErrorIs(t, err, ErrAuthentication)
}

// The cost margin multiplies the base amount and adds its fixed amount.
func TestQuoteAppliesCostMargin(t *testing.T) {
	amount, err := quote(Principal{RatePerSecond: "0.05", MarginPercent: "0.2", MarginFixedAmount: "0.01"}, 2)
	require.NoError(t, err)
	require.Equal(t, "0.130", amount)
	amount, err = quote(Principal{RatePerSecond: "0.05"}, 2)
	require.NoError(t, err)
	require.Equal(t, "0.10", amount)
	_, err = quote(Principal{RatePerSecond: "0.05", MarginPercent: "x"}, 2)
	require.ErrorIs(t, err, ErrInvalid)
}

func TestRunwayChargeOfUnfinishedJobIsSettled(t *testing.T) {
	for name, tc := range map[string]struct {
		task                                         string
		cancel                                       bool
		status                                       Status
		charged, logged                              string
		readFailures, settleFailures, reads, deletes int
		chargeUnknown, rejectDelete                  bool
	}{
		"moderation":                {task: `{"status":"FAILED","failure":"Text prompt did not pass moderation","failureCode":"SAFETY.INPUT.PUBLIC_FIGURE","cost":{"credits":24}}`, status: StatusFailed, charged: "0.24 SAFETY.INPUT.PUBLIC_FIGURE", settleFailures: 3, reads: 1, logged: "SAFETY.INPUT.PUBLIC_FIGURE"},
		"internal failure":          {task: `{"status":"FAILED","failure":"An unexpected error occurred","failureCode":"INTERNAL.BAD_OUTPUT.CODE01","cost":{"credits":24}}`, status: StatusFailed, reads: 1, logged: "INTERNAL.BAD_OUTPUT.CODE01"},
		"cancelled while throttled": {task: `{"status":"THROTTLED"}`, cancel: true, status: StatusCancelled, reads: 1, deletes: 1, chargeUnknown: true, logged: "cancelled"},
		"cancelled while queued":    {task: `{"status":"PENDING","estimatedCost":{"credits":60}}`, cancel: true, status: StatusCancelled, reads: 1, deletes: 1, chargeUnknown: true, logged: "cancelled"},
		"cancel rejected":           {task: `{"status":"PENDING","cost":{"credits":60}}`, cancel: true, status: StatusFailed, reads: 2, deletes: 2, rejectDelete: true, logged: "internal_error"},
		"already cancelled":         {task: `{"status":"CANCELLED","estimatedCost":{"credits":60}}`, cancel: true, status: StatusCancelled, reads: 1, logged: "cancelled"},
		"transient read failure":    {task: `{"status":"FAILED","failureCode":"SAFETY.INPUT.PUBLIC_FIGURE","cost":{"credits":24}}`, cancel: true, status: StatusCancelled, charged: "0.24 SAFETY.INPUT.PUBLIC_FIGURE", readFailures: 1, reads: 2, logged: "SAFETY.INPUT.PUBLIC_FIGURE"},
		"persistent read failure":   {cancel: true, status: StatusFailed, readFailures: 2, reads: 2, logged: "internal_error"},
	} {
		t.Run(name, func(t *testing.T) {
			var reads, deletes atomic.Int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.Method {
				case http.MethodPost:
					_, _ = io.WriteString(w, `{"id":"task-1"}`)
				case http.MethodGet:
					if reads.Add(1) <= int32(tc.readFailures) {
						w.WriteHeader(http.StatusServiceUnavailable)
						return
					}
					_, _ = io.WriteString(w, tc.task)
				case http.MethodDelete:
					deletes.Add(1)
					if tc.rejectDelete {
						w.WriteHeader(http.StatusServiceUnavailable)
						return
					}
					w.WriteHeader(http.StatusNoContent)
				}
			}))
			defer server.Close()
			provider, err := NewRunwayClient(RunwayConfig{BaseURL: server.URL, APIKey: "secret"})
			require.NoError(t, err)
			repo := NewMemoryStore()
			billing := &testBilling{settlementFailures: tc.settleFailures}
			service, err := NewService(ServiceConfig{Store: repo, Objects: NewMemoryObjectStore(), Billing: billing})
			require.NoError(t, err)
			principal := Principal{OrganizationID: "org-a", PriceProfileID: "r8", PriceProfileSHA256: "sha", RatePerSecond: "0.12", Currency: "USD"}
			job, _, err := service.Create(t.Context(), principal, "idem", CreateRequest{Model: "runway/gen4.5", Prompt: "test", DurationSeconds: 2})
			require.NoError(t, err)
			clock := time.Now().UTC()
			worker, err := NewWorker(WorkerConfig{
				Store: repo, Provider: provider, Objects: NewMemoryObjectStore(), Billing: billing,
				ID: "worker", MaxAttempts: 2, Now: func() time.Time { clock = clock.Add(time.Hour); return clock },
			})
			require.NoError(t, err)
			for range 15 {
				if tc.cancel && job.State == StateSubmitted {
					_, err = service.Cancel(t.Context(), principal.OrganizationID, job.ID)
					require.NoError(t, err)
				}
				if err = worker.RunOnce(t.Context()); errors.Is(err, ErrNotFound) {
					break
				}
				require.NoError(t, err)
				job, err = service.Get(t.Context(), principal.OrganizationID, job.ID)
				require.NoError(t, err)
			}
			job, err = service.Get(t.Context(), principal.OrganizationID, job.ID)
			require.NoError(t, err)
			require.Equal(t, tc.status, job.Status)
			require.Equal(t, tc.charged, billing.charged)
			require.Equal(t, []string{tc.logged}, billing.failures)
			require.Equal(t, int32(tc.reads), reads.Load())
			require.Equal(t, int32(tc.deletes), deletes.Load())
			require.Equal(t, tc.chargeUnknown, strings.Contains(job.ErrorMessage, "charge could not be confirmed"))
		})
	}
}

// taskProvider answers every poll with the same task.
type taskProvider struct {
	neverProvider
	task    ProviderResult
	err     error
	deletes int
}

func (*taskProvider) Submit(context.Context, *Job, string) (string, error) { return "task-1", nil }
func (p *taskProvider) Poll(context.Context, string) (ProviderResult, error) {
	return p.task, p.err
}
func (p *taskProvider) Cancel(context.Context, string) error {
	p.deletes++
	return nil
}

func cancelFixture(t *testing.T, provider, checked Provider) (*Service, *Worker, *testBilling, *Job) {
	t.Helper()
	repo, objects, billing := NewMemoryStore(), NewMemoryObjectStore(), new(testBilling)
	service, err := NewService(ServiceConfig{Store: repo, Objects: objects, Billing: billing, Provider: checked})
	require.NoError(t, err)
	job, _, err := service.Create(t.Context(), Principal{APIKeyHash: "key", RatePerSecond: "0.12", Currency: "USD"}, "idem", CreateRequest{Model: "runway/gen4.5", Prompt: "test"})
	require.NoError(t, err)
	clock := time.Now().UTC()
	worker, err := NewWorker(WorkerConfig{
		Store: repo, Provider: provider, Objects: objects, Billing: billing,
		Now: func() time.Time { clock = clock.Add(time.Hour); return clock },
	})
	require.NoError(t, err)
	for job.State != StateSubmitted {
		require.NoError(t, worker.RunOnce(t.Context()))
		job, err = service.Get(t.Context(), job.OrganizationID, job.ID)
		require.NoError(t, err)
	}
	return service, worker, billing, job
}

func TestCancelIsAcceptedOnlyWhileTheProviderQueuesTheTask(t *testing.T) {
	for name, tc := range map[string]struct {
		task     ProviderResult
		err      error
		status   int
		code     string
		accepted bool
	}{
		"queued":      {task: ProviderResult{Status: StatusQueued}, status: http.StatusOK, accepted: true},
		"running":     {task: ProviderResult{Status: StatusInProgress}, status: http.StatusConflict, code: "generation_started"},
		"finished":    {task: ProviderResult{Status: StatusCompleted}, status: http.StatusConflict, code: "generation_started"},
		"gone":        {err: ErrNotFound, status: http.StatusOK, accepted: true},
		"unreachable": {err: errors.New("runway status 500"), status: http.StatusServiceUnavailable, code: "provider_unavailable"},
	} {
		t.Run(name, func(t *testing.T) {
			provider := &taskProvider{task: tc.task, err: tc.err}
			service, _, _, job := cancelFixture(t, provider, provider)
			handler, err := NewHandler(HandlerConfig{Service: service, Resolver: testResolver{"key": {APIKeyHash: "key"}}, UploadSigningKey: bytes.Repeat([]byte("k"), 32)})
			require.NoError(t, err)
			request := httptest.NewRequest(http.MethodDelete, "/v1/videos/"+job.ID, nil)
			request.Header.Set("Authorization", "Bearer key")
			response := httptest.NewRecorder()
			handler.ServeHTTP(response, request)
			require.Equal(t, tc.status, response.Code, response.Body.String())
			require.Contains(t, response.Body.String(), tc.code)
			job, err = service.Get(t.Context(), job.OrganizationID, job.ID)
			require.NoError(t, err)
			if tc.accepted {
				require.Equal(t, StateCancelRequested, job.State)
			} else {
				require.Equal(t, StateSubmitted, job.State)
				require.False(t, job.CancelRequested)
			}
		})
	}
}

func TestCancelOfAnEndedJob(t *testing.T) {
	for state, want := range map[State]int{StateCompleted: http.StatusConflict, StateFailed: http.StatusOK, StateCancelled: http.StatusOK} {
		t.Run(string(state), func(t *testing.T) {
			repo := NewMemoryStore()
			repo.jobs["vid"] = &Job{ID: "vid", OrganizationID: "key:key", State: state, Status: publicStatus(state)}
			service, err := NewService(ServiceConfig{Store: repo, Objects: NewMemoryObjectStore(), Billing: new(testBilling)})
			require.NoError(t, err)
			handler, err := NewHandler(HandlerConfig{Service: service, Resolver: testResolver{"key": {APIKeyHash: "key"}}, UploadSigningKey: bytes.Repeat([]byte("k"), 32)})
			require.NoError(t, err)
			request := httptest.NewRequest(http.MethodDelete, "/v1/videos/vid", nil)
			request.Header.Set("Authorization", "Bearer key")
			response := httptest.NewRecorder()
			handler.ServeHTTP(response, request)
			require.Equal(t, want, response.Code)
			if state == StateCompleted {
				require.Contains(t, response.Body.String(), "already_completed")
			} else {
				require.Contains(t, response.Body.String(), `"status":"`+string(state)+`"`)
			}
		})
	}
}

// The task leaves the provider's queue between the accepted DELETE and the
// worker's own check: the video is delivered and billed, not cancelled.
func TestAcceptedCancelDoesNotStopAStartedGeneration(t *testing.T) {
	for _, started := range []Status{StatusInProgress, StatusCompleted} {
		t.Run(string(started), func(t *testing.T) {
			provider := &taskProvider{task: ProviderResult{Status: started, ResultURL: "data:video/mp4;base64,dmlkZW8="}}
			service, worker, billing, job := cancelFixture(t, provider, nil)
			job, err := service.Cancel(t.Context(), job.OrganizationID, job.ID)
			require.NoError(t, err)
			require.Equal(t, StateCancelRequested, job.State)
			for range 2 {
				require.NoError(t, worker.RunOnce(t.Context()))
			}
			job, err = service.Get(t.Context(), job.OrganizationID, job.ID)
			require.NoError(t, err)
			require.Equal(t, StatusInProgress, job.Status)
			require.Empty(t, job.ErrorCode)
			require.False(t, job.CancelRequested)

			provider.task.Status = StatusCompleted
			for err == nil {
				err = worker.RunOnce(t.Context())
			}
			require.ErrorIs(t, err, ErrNotFound)
			job, err = service.Get(t.Context(), job.OrganizationID, job.ID)
			require.NoError(t, err)
			require.Equal(t, StatusCompleted, job.Status)
			_, err = service.Cancel(t.Context(), job.OrganizationID, job.ID)
			require.ErrorIs(t, err, ErrCompleted)
			require.Equal(t, 1, billing.settled)
			require.Empty(t, billing.failures)
			require.Zero(t, provider.deletes)
		})
	}
}

type finishedProvider struct{ neverProvider }

func (*finishedProvider) Submit(context.Context, *Job, string) (string, error) { return "task-1", nil }
func (*finishedProvider) Poll(context.Context, string) (ProviderResult, error) {
	return ProviderResult{Status: StatusCompleted, ResultURL: "https://example.com/v.mp4", ProviderCost: "0.60"}, nil
}

type failingResultStore struct{ *MemoryObjectStore }

func (failingResultStore) FetchResult(context.Context, *Job, string) (Object, error) {
	return Object{}, errors.New("artifact status 403")
}

// A finished video that cannot be copied is logged as such and is free: the
// client did not get it.
func TestUndeliveredVideoIsLoggedAndNotCharged(t *testing.T) {
	repo, objects, billing := NewMemoryStore(), failingResultStore{NewMemoryObjectStore()}, new(testBilling)
	service, err := NewService(ServiceConfig{Store: repo, Objects: objects, Billing: billing})
	require.NoError(t, err)
	principal := Principal{APIKeyHash: "key", RatePerSecond: "0.12", Currency: "USD"}
	job, _, err := service.Create(t.Context(), principal, "idem", CreateRequest{Model: "runway/gen4.5", Prompt: "test"})
	require.NoError(t, err)
	clock := time.Now().UTC()
	worker, err := NewWorker(WorkerConfig{
		Store: repo, Provider: &finishedProvider{}, Objects: objects, Billing: billing,
		MaxAttempts: 2, Now: func() time.Time { clock = clock.Add(time.Hour); return clock },
	})
	require.NoError(t, err)
	for err == nil {
		err = worker.RunOnce(t.Context())
	}
	require.ErrorIs(t, err, ErrNotFound)
	job, err = service.Get(t.Context(), principal.Scope(), job.ID)
	require.NoError(t, err)
	require.Equal(t, StateFailed, job.State)
	require.Equal(t, CodeResultDownload, job.ErrorCode)
	require.Equal(t, []string{CodeResultDownload}, billing.failures)
	require.Empty(t, billing.charged)
}

// Runway's codes are translated whatever the public model name is; without a
// translation the job's own code stays.
func TestFailureCodeTranslatesProviderCodes(t *testing.T) {
	for reason, want := range map[string]string{
		"SAFETY.INPUT.PUBLIC_FIGURE":      CodeContentPolicy,
		"SAFETY.OUTPUT.VIDEO":             CodeContentPolicy,
		"INPUT_PREPROCESSING.SAFETY.TEXT": CodeContentPolicy,
		"ASSET.INVALID":                   CodeInvalidImage,
		"INPUT_PREPROCESSING.INTERNAL":    "provider_failed",
		"INTERNAL.BAD_OUTPUT.01":          "provider_failed",
		"":                                "provider_failed",
	} {
		job := &Job{Request: CreateRequest{Model: "my-video"}, ErrorCode: "provider_failed", ProviderCostReason: reason}
		require.Equal(t, want, job.FailureCode(), reason)
	}
}
