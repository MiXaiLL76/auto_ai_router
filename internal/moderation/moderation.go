package moderation

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"

	"net/http"
	"os"
	"regexp"

	"strings"
	"sync"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/monitoring"
	"golang.org/x/oauth2"
	"golang.org/x/oauth2/google"
)

const responseLimit = 1 << 20

var questionKey = regexp.MustCompile(`^[A-Za-z0-9_-]{1,64}$`)

type Question struct {
	Type         string          `json:"type"`
	Instructions string          `json:"instructions"`
	Criteria     json.RawMessage `json:"criteria,omitempty"`
}

type Moderator struct {
	config           config.ModerationConfig
	adapter          decisionAdapter
	client           *http.Client
	questions        map[string]Question
	questionsVersion string
	tokenMu          sync.Mutex
	token            *oauth2.Token
	refreshDone      chan struct{}
	refreshErr       error
}

type Result struct {
	Mode             config.ModerationMode
	Model            string
	Outcome          string
	Source           string
	RuleID           string // Retained for the existing observation event until its schema is extended.
	Block            bool
	Safety           string
	Categories       string
	Score            *float64
	Scores           map[string]float64
	Threshold        float64
	QuestionsVersion string
	ErrorKind        string
	ErrorMessage     string
	HTTPStatus       int
	DurationMS       int64
}

func New(_ context.Context, cfg config.ModerationConfig) (*Moderator, error) {
	if !cfg.Enabled {
		return nil, nil
	}
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	data, err := os.ReadFile(cfg.QuestionsFile) // #nosec G304 -- questions path is operator-supplied configuration
	if err != nil {
		return nil, fmt.Errorf("read moderation questions: %w", err)
	}
	var questions map[string]Question
	if err := json.Unmarshal(data, &questions); err != nil {
		return nil, fmt.Errorf("parse moderation questions: %w", err)
	}
	if len(questions) == 0 || len(questions) > 1000 {
		return nil, fmt.Errorf("moderation requires 1 to 1000 questions")
	}
	for key, q := range questions {
		if !questionKey.MatchString(key) || q.Type != "noul" || strings.TrimSpace(q.Instructions) == "" {
			return nil, fmt.Errorf("moderation question %q requires a valid key, noul type and instructions", key)
		}
	}
	adapter, err := newDecisionAdapter(cfg.Model)
	if err != nil {
		return nil, err
	}
	sum := sha256.Sum256(data)
	transport := http.DefaultTransport.(*http.Transport).Clone()
	transport.Proxy = nil
	return &Moderator{config: cfg, adapter: adapter, client: &http.Client{Transport: transport, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}, questions: questions, questionsVersion: hex.EncodeToString(sum[:])}, nil
}

func (m *Moderator) AppliesTo(path string) bool { return m != nil && m.config.AppliesTo(path) }
func (m *Moderator) Observes() bool             { return m != nil && m.config.Mode == config.ModerationObserve }
func (m *Moderator) CapturesResponseText() bool { return m != nil && m.config.CaptureResponseText }

func (m *Moderator) Check(ctx context.Context, path string, body []byte) (result Result) {
	started := time.Now()
	result = Result{Mode: m.config.Mode, Model: m.config.Model, Source: "model", Outcome: "error", Threshold: m.config.ConfidenceThreshold, QuestionsVersion: m.questionsVersion}
	defer func() {
		result.DurationMS = time.Since(started).Milliseconds()
		monitoring.ModerationClassifierCalls.WithLabelValues(result.Outcome).Inc()
		category := result.Categories
		if category == "" {
			category = "none"
		}
		monitoring.ModerationClassifierDecisions.WithLabelValues(m.config.Model, category, result.Outcome).Inc()
	}()
	ctx, cancel := context.WithTimeout(ctx, m.config.Timeout)
	defer cancel()
	fail := func(kind, message string) Result {
		result.ErrorKind, result.ErrorMessage = kind, message
		if ctx.Err() != nil {
			result.ErrorKind = "timeout"
			if ctx.Err() == context.Canceled {
				result.ErrorKind = "canceled"
			}
		}
		return result
	}
	input, err := inputForRequest(ctx, path, body)
	if err != nil {
		return fail("input", "cannot prepare moderation input")
	}
	if len(input) == 0 {
		result.Outcome = "no_input"
		return result
	}
	payload, err := m.adapter.Encode(m.config.Model, input, m.questions)
	if err != nil {
		return fail("input", "cannot encode moderation request")
	}
	token, err := m.accessToken(ctx)
	if err != nil {
		return fail("auth", "cannot obtain Google access token")
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, m.config.Endpoint, bytes.NewReader(payload))
	if err != nil {
		return fail("request", "cannot construct moderation request")
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+token)
	resp, err := m.client.Do(req) //nolint:gosec // G704: endpoint comes from trusted operator configuration
	if err != nil {
		return fail("transport", "moderation API request failed")
	}
	defer func() { _ = resp.Body.Close() }()
	result.HTTPStatus = resp.StatusCode
	if resp.StatusCode != http.StatusOK {
		return fail("http", fmt.Sprintf("moderation API returned HTTP %d", resp.StatusCode))
	}
	data, err := io.ReadAll(io.LimitReader(resp.Body, responseLimit+1))
	if err != nil || len(data) > responseLimit {
		return fail("response", "cannot read moderation response within size limit")
	}
	return m.adapter.Decode(data, result, m.questions, m.config.ConfidenceThreshold, fail)
}

// A still-valid token remains available while one refresh runs in the background.
func (m *Moderator) accessToken(ctx context.Context) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	m.tokenMu.Lock()
	if m.token != nil && m.token.Valid() {
		value := m.token.AccessToken
		if time.Until(m.token.Expiry) <= time.Minute && m.refreshDone == nil {
			m.startTokenRefresh()
		}
		m.tokenMu.Unlock()
		return value, nil
	}
	if m.refreshDone == nil {
		m.startTokenRefresh()
	}
	done := m.refreshDone
	m.tokenMu.Unlock()
	select {
	case <-done:
	case <-ctx.Done():
		return "", ctx.Err()
	}
	m.tokenMu.Lock()
	defer m.tokenMu.Unlock()
	if m.token != nil && m.token.Valid() {
		return m.token.AccessToken, nil
	}
	return "", m.refreshErr
}

// Caller holds tokenMu. Refresh has its own deadline so one canceled request
// cannot cancel the refresh needed by other requests.
func (m *Moderator) startTokenRefresh() {
	done := make(chan struct{})
	m.refreshDone = done
	go func() {
		ctx, cancel := context.WithTimeout(context.Background(), m.config.Timeout)
		defer cancel()
		token, err := m.fetchToken(ctx)
		m.tokenMu.Lock()
		if err == nil {
			monitoring.ModerationOAuthRefresh.WithLabelValues("success").Inc()
			m.token = token
		} else {
			monitoring.ModerationOAuthRefresh.WithLabelValues("error").Inc()
		}
		m.refreshErr = err
		m.refreshDone = nil
		close(done)
		m.tokenMu.Unlock()
	}()
}

func (m *Moderator) fetchToken(ctx context.Context) (*oauth2.Token, error) {
	data, err := os.ReadFile(m.config.CredentialsFile) // #nosec G304 -- service-account path is operator-supplied configuration
	if err != nil {
		return nil, err
	}
	var identity struct {
		Type string `json:"type"`
	}
	if json.Unmarshal(data, &identity) != nil || identity.Type != "service_account" {
		return nil, fmt.Errorf("expected service account credentials")
	}
	cfg, err := google.JWTConfigFromJSON(data, "https://www.googleapis.com/auth/cloud-platform")
	if err != nil {
		return nil, err
	}
	token, err := cfg.TokenSource(context.WithValue(ctx, oauth2.HTTPClient, m.client)).Token()
	if err != nil {
		return nil, err
	}
	return token, nil
}
