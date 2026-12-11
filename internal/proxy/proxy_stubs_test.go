package proxy

// Proxy, LiteLLM database, Kafka, Responses store and Valkey stubs for tests that run whole requests.

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/valkey-io/valkey-go"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter/responses"
	"github.com/mixaill76/auto_ai_router/internal/kafkalog"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb/budget"
	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	routermodels "github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/responsestore"
	"github.com/mixaill76/auto_ai_router/internal/testhelpers"
)

const (
	stubUpstreamBase = "http://upstream.example/p/c"
	stubMasterToken  = "master-key"
	stubBudgetToken  = "test-budget-key"
)

var stubAPIPaths = map[string]string{
	"chat":      "/v1/chat/completions",
	"messages":  "/v1/messages",
	"responses": "/v1/responses",
}

// routeSpec is a client API served by one credential type and called with one key.
type routeSpec struct {
	ID   string
	API  string
	Cred string
	Key  string
}

// keySpec is a virtual key of the LiteLLM database stub.
type keySpec struct {
	BudgetUSD *float64
}

// encodeJSON encodes v without HTML escaping and without the trailing newline.
func encodeJSON(v any) []byte {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		panic(err)
	}
	return bytes.TrimSuffix(buf.Bytes(), []byte("\n"))
}

// sseStream joins event name and data pairs into an SSE stream; an empty name writes the data line only.
func sseStream(pairs ...string) string {
	var b strings.Builder
	for i := 0; i+1 < len(pairs); i += 2 {
		if pairs[i] != "" {
			b.WriteString("event: " + pairs[i] + "\n")
		}
		b.WriteString("data: " + pairs[i+1] + "\n\n")
	}
	return b.String()
}

// stubDB is the LiteLLM database: token lookup and captured spend rows.
type stubDB struct {
	litellmdb.NoopManager
	tokens map[string]*dbmodels.TokenInfo
	mu     sync.Mutex
	logs   []*dbmodels.SpendLogEntry
}

func (d *stubDB) IsEnabled() bool           { return true }
func (d *stubDB) IsHealthy() bool           { return true }
func (d *stubDB) SpendLoggingEnabled() bool { return true }

func (d *stubDB) ValidateToken(_ context.Context, rawToken string) (*dbmodels.TokenInfo, error) {
	info := d.tokens[rawToken]
	if info == nil {
		return nil, litellmdb.ErrTokenNotFound
	}
	return info.Clone(), nil
}

func (d *stubDB) LogSpend(entry *dbmodels.SpendLogEntry) error {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.logs = append(d.logs, entry)
	return nil
}

// stubKafka captures spend events.
type stubKafka struct {
	mu     sync.Mutex
	events []*kafkalog.SpendEvent
}

func (k *stubKafka) LogSpend(event *kafkalog.SpendEvent) error {
	k.mu.Lock()
	defer k.mu.Unlock()
	k.events = append(k.events, event)
	return nil
}
func (k *stubKafka) IsEnabled() bool                { return true }
func (k *stubKafka) IsHealthy() bool                { return true }
func (k *stubKafka) Stats() kafkalog.Stats          { return kafkalog.Stats{} }
func (k *stubKafka) Shutdown(context.Context) error { return nil }

// stubStore is the Responses store: saves are dropped, lookups find nothing.
type stubStore struct{}

func (stubStore) SaveResponse(context.Context, string, *responses.Response, map[string]string, int, json.RawMessage, string) error {
	return nil
}

func (stubStore) GetResponse(context.Context, string, string) (*responses.Response, error) {
	return nil, errors.New("not found")
}

func (stubStore) GetEntry(context.Context, string, string) (*responsestore.StoredEntry, error) {
	return nil, errors.New("not found")
}

func (stubStore) GetResponseByID(context.Context, string) (*responses.Response, error) {
	return nil, errors.New("not found")
}

func (stubStore) CleanupExpired(context.Context) error { return nil }
func (stubStore) Close() error                         { return nil }

// stubValkey is a minimal RESP server that accepts budget reservations.
type stubValkey struct {
	client valkey.Client
}

func newStubValkey(t *testing.T) *stubValkey {
	t.Helper()
	ln, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	go func() {
		for {
			conn, err := ln.Accept()
			if err != nil {
				return
			}
			go serveStubValkey(conn)
		}
	}()
	client, err := valkey.NewClient(valkey.ClientOption{InitAddress: []string{ln.Addr().String()}, ForceSingleClient: true, DisableCache: true})
	if err != nil {
		_ = ln.Close()
		t.Fatal(err)
	}
	t.Cleanup(func() { client.Close(); _ = ln.Close() })
	return &stubValkey{client: client}
}

func serveStubValkey(conn net.Conn) {
	defer func() { _ = conn.Close() }()
	r := bufio.NewReader(conn)
	w := bufio.NewWriter(conn)
	for {
		args, err := readRESPCommand(r)
		if err != nil {
			return
		}
		reply := "+OK\r\n"
		switch strings.ToUpper(args[0]) {
		case "HELLO":
			reply = "%3\r\n$6\r\nserver\r\n$6\r\nvalkey\r\n$7\r\nversion\r\n$5\r\n8.0.0\r\n$5\r\nproto\r\n:3\r\n"
		case "PING":
			reply = "+PONG\r\n"
		case "EVALSHA", "EVAL", "EXPIRE":
			reply = ":1\r\n"
		case "INCRBYFLOAT":
			reply = "$1\r\n0\r\n"
		}
		if _, err := w.WriteString(reply); err != nil {
			return
		}
		if r.Buffered() == 0 {
			if err := w.Flush(); err != nil {
				return
			}
		}
	}
}

func readRESPCommand(r *bufio.Reader) ([]string, error) {
	line, err := r.ReadString('\n')
	if err != nil {
		return nil, err
	}
	line = strings.TrimRight(line, "\r\n")
	if !strings.HasPrefix(line, "*") {
		return strings.Fields(line), nil
	}
	n, err := strconv.Atoi(line[1:])
	if err != nil || n <= 0 {
		return nil, fmt.Errorf("bad array header %q", line)
	}
	args := make([]string, n)
	for i := range args {
		head, err := r.ReadString('\n')
		if err != nil {
			return nil, err
		}
		size, err := strconv.Atoi(strings.TrimRight(head, "\r\n")[1:])
		if err != nil {
			return nil, err
		}
		buf := make([]byte, size+2)
		if _, err := io.ReadFull(r, buf); err != nil {
			return nil, err
		}
		args[i] = string(buf[:size])
	}
	return args, nil
}

// stubEnv builds proxies that share keys, prices and a Valkey stub.
type stubEnv struct {
	keys      map[string]keySpec
	prices    *routermodels.ModelPriceRegistry
	vk        *stubValkey
	maxBodyMB int
	n         int
}

// newProxy returns a proxy with two credentials of route.Cred that serve models through up.
func (e *stubEnv) newProxy(route routeSpec, models []string, up http.RoundTripper, db litellmdb.Manager) *Proxy {
	e.n++
	logger := testhelpers.NewTestLogger()
	creds := make([]config.CredentialConfig, 2)
	var static []config.ModelRPMConfig
	for i := range creds {
		creds[i] = config.CredentialConfig{
			Name: "cred-" + strconv.Itoa(i+1), Type: config.ProviderType(route.Cred),
			BaseURL: stubUpstreamBase + strconv.Itoa(i+1), APIKey: "upstream-key-" + strconv.Itoa(i+1), RPM: -1, TPM: -1,
		}
		for _, model := range models {
			static = append(static, config.ModelRPMConfig{Name: model, Credential: creds[i].Name})
		}
	}
	manager := routermodels.New(logger, 100, static)
	manager.LoadModelsFromConfig(creds)
	manager.SetCredentials(creds)
	prx := NewTestProxyBuilder().
		WithCredentials(creds...).
		WithModelManager(manager).
		WithMaxBodySizeMB(e.maxBodyMB).
		WithSessionSticky(time.Hour).
		WithMaxProviderRetries(4).
		Build()
	prx.LiteLLMDB = db
	prx.kafkaLog = &stubKafka{}
	prx.priceRegistry = e.prices
	prx.responseStore = stubStore{}
	prx.budgetReservationEnabled = true
	prx.budgetReserver = budget.New(e.vk.client, "stub"+strconv.Itoa(e.n)+":", time.Minute)
	prx.client.Transport = up
	return prx
}

func (e *stubEnv) tokens() map[string]*dbmodels.TokenInfo {
	out := map[string]*dbmodels.TokenInfo{}
	if spec, ok := e.keys["budget"]; ok {
		info := &dbmodels.TokenInfo{Token: "budget-key-hash", UserID: "user-1", KeyAlias: "budget"}
		if spec.BudgetUSD != nil {
			v := *spec.BudgetUSD
			info.MaxBudget = &v
		}
		out[stubBudgetToken] = info
	}
	return out
}

func (e *stubEnv) tokenFor(key string) string {
	if key == "budget" {
		return stubBudgetToken
	}
	return stubMasterToken
}
