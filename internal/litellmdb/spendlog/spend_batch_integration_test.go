package spendlog

import (
	"bytes"
	"context"
	"fmt"
	"log/slog"
	"math/rand/v2"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/google/uuid"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgconn"
	"github.com/jackc/pgx/v5/pgxpool"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	"github.com/mixaill76/auto_ai_router/internal/testhelpers"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// accountingTables are the tables the writer's transaction changes, in dump order.
var accountingTables = []string{
	"LiteLLM_SpendLogs", "LiteLLM_VerificationToken", "LiteLLM_UserTable", "LiteLLM_TeamTable",
	"LiteLLM_OrganizationTable", "LiteLLM_TeamMembership", "LiteLLM_OrganizationMembership",
	"LiteLLM_EndUserTable", "LiteLLM_DailyUserSpend", "LiteLLM_DailyTeamSpend",
	"LiteLLM_DailyOrganizationSpend", "LiteLLM_DailyEndUserSpend", "LiteLLM_BudgetWindowSpend",
}

// accountingTestPool connects to AIR_LITELLM_TEST_DATABASE_URL with a schema of its own holding
// every table the writer changes; legacy leaves out last_active and total_spend.
func accountingTestPool(t *testing.T, legacy bool) *pgxpool.Pool {
	t.Helper()
	databaseURL := os.Getenv("AIR_LITELLM_TEST_DATABASE_URL")
	if databaseURL == "" {
		t.Skip("AIR_LITELLM_TEST_DATABASE_URL is not set")
	}
	admin, err := pgxpool.New(t.Context(), databaseURL)
	require.NoError(t, err)
	schema := "accounting_test_" + strings.ReplaceAll(uuid.NewString(), "-", "")
	_, err = admin.Exec(t.Context(), "CREATE SCHEMA "+pgx.Identifier{schema}.Sanitize())
	require.NoError(t, err)
	t.Cleanup(func() {
		_, cleanupErr := admin.Exec(context.Background(), "DROP SCHEMA "+pgx.Identifier{schema}.Sanitize()+" CASCADE")
		require.NoError(t, cleanupErr)
		admin.Close()
	})

	cfg, err := pgxpool.ParseConfig(databaseURL)
	require.NoError(t, err)
	cfg.ConnConfig.RuntimeParams["search_path"] = schema
	pool, err := pgxpool.NewWithConfig(t.Context(), cfg)
	require.NoError(t, err)
	t.Cleanup(pool.Close)

	lastActive, totalSpend := ", last_active TIMESTAMP(3)", ", total_spend DOUBLE PRECISION NOT NULL DEFAULT 0"
	if legacy {
		lastActive, totalSpend = "", ""
	}
	daily := func(table, entity string) string {
		return fmt.Sprintf(`CREATE TABLE %q (
  id TEXT PRIMARY KEY, %s TEXT, date TEXT NOT NULL, api_key TEXT NOT NULL, model TEXT, model_group TEXT,
  custom_llm_provider TEXT, mcp_namespaced_tool_name TEXT, endpoint TEXT,
  prompt_tokens BIGINT NOT NULL DEFAULT 0, completion_tokens BIGINT NOT NULL DEFAULT 0,
  cache_read_input_tokens BIGINT NOT NULL DEFAULT 0, cache_creation_input_tokens BIGINT NOT NULL DEFAULT 0,
  spend DOUBLE PRECISION NOT NULL DEFAULT 0, api_requests BIGINT NOT NULL DEFAULT 0,
  successful_requests BIGINT NOT NULL DEFAULT 0, failed_requests BIGINT NOT NULL DEFAULT 0,
  created_at TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP, updated_at TIMESTAMP(3) NOT NULL,
  UNIQUE (%s, date, api_key, model, custom_llm_provider, mcp_namespaced_tool_name, endpoint)
);`, table, entity, entity)
	}
	entity := func(table, id string) string {
		return fmt.Sprintf(`CREATE TABLE %q (%s TEXT PRIMARY KEY, spend DOUBLE PRECISION NOT NULL DEFAULT 0,
  model_spend JSONB NOT NULL DEFAULT '{}', updated_at TIMESTAMP(3));`, table, id)
	}
	_, err = pool.Exec(t.Context(), `
CREATE TABLE "LiteLLM_SpendLogs" (
  request_id TEXT PRIMARY KEY, call_type TEXT NOT NULL, api_key TEXT NOT NULL DEFAULT '',
  spend DOUBLE PRECISION NOT NULL DEFAULT 0, total_tokens INTEGER NOT NULL DEFAULT 0,
  prompt_tokens INTEGER NOT NULL DEFAULT 0, completion_tokens INTEGER NOT NULL DEFAULT 0,
  "startTime" TIMESTAMP(3) NOT NULL, "endTime" TIMESTAMP(3) NOT NULL, request_duration_ms INTEGER,
  "completionStartTime" TIMESTAMP(3), model TEXT NOT NULL DEFAULT '', model_id TEXT, model_group TEXT,
  custom_llm_provider TEXT, api_base TEXT, "user" TEXT, metadata JSONB DEFAULT '{}', cache_hit TEXT,
  cache_key TEXT, team_id TEXT, organization_id TEXT, end_user TEXT, requester_ip_address TEXT,
  session_id TEXT, status TEXT, messages JSONB, response JSONB, proxy_server_request JSONB
);
CREATE TABLE "LiteLLM_VerificationToken" (
  token TEXT PRIMARY KEY, spend DOUBLE PRECISION NOT NULL DEFAULT 0, model_spend JSONB NOT NULL DEFAULT '{}',
  budget_limits JSONB, updated_at TIMESTAMP(3)`+lastActive+`
);
`+entity("LiteLLM_UserTable", "user_id")+entity("LiteLLM_TeamTable", "team_id")+
		entity("LiteLLM_OrganizationTable", "organization_id")+`
CREATE TABLE "LiteLLM_TeamMembership" (
  user_id TEXT NOT NULL, team_id TEXT NOT NULL, spend DOUBLE PRECISION NOT NULL DEFAULT 0`+totalSpend+`,
  PRIMARY KEY (user_id, team_id)
);
CREATE TABLE "LiteLLM_OrganizationMembership" (
  user_id TEXT NOT NULL, organization_id TEXT NOT NULL, spend DOUBLE PRECISION DEFAULT 0, updated_at TIMESTAMP(3),
  PRIMARY KEY (user_id, organization_id)
);
CREATE TABLE "LiteLLM_EndUserTable" (user_id TEXT PRIMARY KEY, spend DOUBLE PRECISION NOT NULL DEFAULT 0);
`+daily("LiteLLM_DailyUserSpend", "user_id")+daily("LiteLLM_DailyTeamSpend", "team_id")+
		daily("LiteLLM_DailyOrganizationSpend", "organization_id")+daily("LiteLLM_DailyEndUserSpend", "end_user_id")+`
CREATE TABLE "LiteLLM_BudgetWindowSpend" (
  entity_type TEXT NOT NULL, entity_id TEXT NOT NULL, window_duration TEXT NOT NULL,
  window_start TIMESTAMP(3) NOT NULL, spend DOUBLE PRECISION NOT NULL DEFAULT 0,
  created_at TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP, updated_at TIMESTAMP(3) NOT NULL,
  PRIMARY KEY (entity_type, entity_id, window_duration)
);`)
	require.NoError(t, err)

	// The batch's keys, users, teams, organisations and memberships exist; end users are upserted.
	for i := range 4 {
		_, err = pool.Exec(t.Context(), `INSERT INTO "LiteLLM_VerificationToken" (token, budget_limits) VALUES ($1, $2)`,
			fmt.Sprintf("key-%d", i), []byte(`[{"budget_duration":"1d","max_budget":100}]`))
		require.NoError(t, err)
	}
	for u := range 3 {
		user := fmt.Sprintf("user-%d", u)
		_, err = pool.Exec(t.Context(), `INSERT INTO "LiteLLM_UserTable" (user_id) VALUES ($1)`, user)
		require.NoError(t, err)
		for team := range 3 {
			_, err = pool.Exec(t.Context(), `INSERT INTO "LiteLLM_TeamMembership" (user_id, team_id) VALUES ($1, $2)`, user, fmt.Sprintf("team-%d", team))
			require.NoError(t, err)
		}
		for org := range 2 {
			_, err = pool.Exec(t.Context(), `INSERT INTO "LiteLLM_OrganizationMembership" (user_id, organization_id) VALUES ($1, $2)`, user, fmt.Sprintf("org-%d", org))
			require.NoError(t, err)
		}
	}
	for team := range 3 {
		_, err = pool.Exec(t.Context(), `INSERT INTO "LiteLLM_TeamTable" (team_id) VALUES ($1)`, fmt.Sprintf("team-%d", team))
		require.NoError(t, err)
	}
	for org := range 2 {
		_, err = pool.Exec(t.Context(), `INSERT INTO "LiteLLM_OrganizationTable" (organization_id) VALUES ($1)`, fmt.Sprintf("org-%d", org))
		require.NoError(t, err)
	}
	return pool
}

// randomSpendBatches makes batches whose keys, users, teams and models repeat within and across batches.
func randomSpendBatches(seed uint64, batches, size int) [][]*models.SpendLogEntry {
	random := rand.New(rand.NewPCG(seed, 1))
	pick := func(values ...string) string { return values[random.IntN(len(values))] }
	start := time.Date(2026, 11, 21, 23, 58, 0, 0, time.UTC)
	result := make([][]*models.SpendLogEntry, 0, batches)
	for b := range batches {
		batch := make([]*models.SpendLogEntry, 0, size)
		for i := range size {
			at := start.Add(time.Duration(random.IntN(240)) * time.Second)
			entry := &models.SpendLogEntry{
				RequestID:         fmt.Sprintf("req-%d-%d", b, i),
				AirEventID:        fmt.Sprintf("event-%d-%d", b, i),
				StartTime:         at,
				EndTime:           at.Add(time.Second),
				CallType:          pick("acompletion", "aresponses", "anthropic_messages", "aembedding"),
				APIKey:            pick("key-0", "key-0", "key-0", "key-1", "key-2", "key-3"),
				Spend:             float64(random.IntN(10000)) / 1e4,
				PromptTokens:      random.IntN(5000),
				CompletionTokens:  random.IntN(800),
				Model:             pick("gpt-5", "gpt-5-mini", "claude-sonnet"),
				ModelGroup:        pick("group-a", "group-b"),
				CustomLLMProvider: pick("openai", "anthropic"),
				UserID:            pick("user-0", "user-1", "user-2", ""),
				TeamID:            pick("team-0", "team-1", "team-2", ""),
				OrganizationID:    pick("org-0", "org-1", ""),
				EndUser:           pick("end-0", "end-1", ""),
				Status:            pick("success", "success", "failure"),
				Metadata:          `{"usage_object":{"cache_read_input_tokens":7}}`,
			}
			entry.TotalTokens = entry.PromptTokens + entry.CompletionTokens
			entry.BillingTeamID = entry.TeamID
			batch = append(batch, entry)
		}
		result = append(result, batch)
	}
	return result
}

// dumpAccountingTables returns every row of the accounting tables without the columns set by now() or gen_random_uuid().
func dumpAccountingTables(t *testing.T, pool *pgxpool.Pool) map[string][]string {
	t.Helper()
	dump := make(map[string][]string, len(accountingTables))
	for _, table := range accountingTables {
		rows, err := pool.Query(t.Context(), fmt.Sprintf(
			`SELECT (to_jsonb(t) - 'id' - 'created_at' - 'updated_at' - 'last_active')::text AS row FROM %q t ORDER BY 1`, table))
		require.NoError(t, err)
		values, err := pgx.CollectRows(rows, pgx.RowTo[string])
		require.NoError(t, err)
		dump[table] = values
	}
	return dump
}

func writeBatches(t *testing.T, pool *pgxpool.Pool, logger *Logger, batches [][]*models.SpendLogEntry) {
	t.Helper()
	for _, batch := range batches {
		tx, err := pool.BeginTx(t.Context(), pgx.TxOptions{IsoLevel: pgx.ReadCommitted})
		require.NoError(t, err)
		inserted, err := logger.commitBatchTransaction(t.Context(), tx, batch)
		require.NoError(t, err)
		require.Len(t, inserted, len(batch))
	}
}

func accountingTestLogger(singleRoundTrip, windows bool) *Logger {
	logger := newAtomicTestLogger()
	logger.logger = testhelpers.NewTestLogger()
	logger.config.SpendUpdatesSingleRoundTrip = singleRoundTrip
	logger.config.EnforceKeyBudgetWindows = windows
	return logger
}

func TestSpendUpdatesSingleRoundTripWritesTheSameRowsInPostgres(t *testing.T) {
	for _, windows := range []bool{false, true} {
		t.Run(fmt.Sprintf("budget_windows=%v", windows), func(t *testing.T) {
			restoreSchemaFlags(t)
			seed := uint64(time.Now().UnixNano())
			t.Logf("seed %d", seed)

			oneByOne := accountingTestPool(t, false)
			writeBatches(t, oneByOne, accountingTestLogger(false, windows), randomSpendBatches(seed, 4, 60))
			batched := accountingTestPool(t, false)
			writeBatches(t, batched, accountingTestLogger(true, windows), randomSpendBatches(seed, 4, 60))

			want := dumpAccountingTables(t, oneByOne)
			assert.Len(t, want["LiteLLM_SpendLogs"], 240)
			assert.NotEmpty(t, want["LiteLLM_DailyEndUserSpend"])
			assert.Equal(t, windows, len(want["LiteLLM_BudgetWindowSpend"]) > 0)
			assert.Equal(t, want, dumpAccountingTables(t, batched))
		})
	}
}

func TestSpendUpdatesSingleRoundTripRollsBackEveryRowInPostgres(t *testing.T) {
	restoreSchemaFlags(t)
	pool := accountingTestPool(t, false)
	before := dumpAccountingTables(t, pool)
	_, err := pool.Exec(t.Context(), `ALTER TABLE "LiteLLM_DailyEndUserSpend" ADD CONSTRAINT no_spend CHECK (spend < 0)`)
	require.NoError(t, err)
	batch := randomSpendBatches(7, 1, 40)[0]
	batch[0].EndUser, batch[0].Spend = "end-0", 1

	tx, err := pool.BeginTx(t.Context(), pgx.TxOptions{IsoLevel: pgx.ReadCommitted})
	require.NoError(t, err)
	_, err = accountingTestLogger(true, true).commitBatchTransaction(t.Context(), tx, batch)

	var pgErr *pgconn.PgError
	require.ErrorAs(t, err, &pgErr)
	assert.Equal(t, "23514", pgErr.Code)
	assert.Equal(t, before, dumpAccountingTables(t, pool), "the insert, counters, windows and daily rows roll back together")
}

func TestSpendUpdatesSingleRoundTripFallsBackOnAnOlderSchemaInPostgres(t *testing.T) {
	restoreSchemaFlags(t)
	batches := randomSpendBatches(11, 1, 30)
	oneByOne := accountingTestPool(t, true)
	batched := accountingTestPool(t, true)

	for name, run := range map[string]struct {
		pool   *pgxpool.Pool
		single bool
	}{"one_by_one": {oneByOne, false}, "batched": {batched, true}} {
		restoreSchemaFlags(t)
		logger := accountingTestLogger(run.single, false)
		// last_active, then total_spend are found missing; each aborts one attempt, as in flushBatch's retries.
		for attempt := 1; ; attempt++ {
			tx, err := run.pool.BeginTx(t.Context(), pgx.TxOptions{IsoLevel: pgx.ReadCommitted})
			require.NoError(t, err)
			_, err = logger.commitBatchTransaction(t.Context(), tx, batches[0])
			if err == nil {
				assert.Equal(t, 3, attempt, name)
				break
			}
			require.True(t, isColumnNotExist(err), "%s: %v", name, err)
			require.Less(t, attempt, 3, name)
		}
		assert.False(t, schemaTokenHasLastActive.Load(), name)
		assert.False(t, schemaTeamMemberHasTotalSpend.Load(), name)
	}
	assert.Equal(t, dumpAccountingTables(t, oneByOne), dumpAccountingTables(t, batched))
}

// LiteLLM_UserTable follows the payer, here with team spend left out of user
// spend: a key its organization pays for adds to the key, the organization and
// the membership and leaves its owner's row as it was; a team key its owner pays
// for adds to the owner's row all the same; a user an identity header names for
// an ownerless key is never charged under a payer, and is as before with no
// payer (the setting unset), as is a team key. LiteLLM_DailyUserSpend is usage
// and follows the flag alone.
func TestUserSpendFollowsThePayerInPostgres(t *testing.T) {
	restoreSchemaFlags(t)
	pool := accountingTestPool(t, false)
	_, err := pool.Exec(t.Context(), `INSERT INTO "LiteLLM_UserTable" (user_id) VALUES ('user-3'), ('user-4')`)
	require.NoError(t, err)
	at := time.Date(2026, 12, 15, 12, 0, 0, 0, time.UTC)
	entry := func(id, key, user, team, org string, payer models.Payer, spend float64) *models.SpendLogEntry {
		return &models.SpendLogEntry{
			RequestID: id, AirEventID: id, StartTime: at, EndTime: at.Add(time.Second), CallType: "acompletion",
			APIKey: key, UserID: user, TeamID: team, BillingTeamID: team, OrganizationID: org, Payer: payer,
			Model: "gpt-5", Spend: spend, CustomLLMProvider: "openai", Status: "success", Metadata: "{}",
		}
	}
	header := func(entry *models.SpendLogEntry) *models.SpendLogEntry {
		entry.UserIDFromHeader = true
		return entry
	}
	logger := accountingTestLogger(false, false)
	include := false
	logger.config.IncludeTeamSpendInUserSpend = &include
	writeBatches(t, pool, logger, [][]*models.SpendLogEntry{{
		entry("req-org", "key-0", "user-0", "", "org-0", models.PayerOrganization, 2),
		entry("req-owner", "key-1", "user-1", "team-1", "org-1", models.PayerOwner, 3),
		header(entry("req-header", "key-2", "user-2", "team-2", "", models.PayerOwner, 5)),
		header(entry("req-header-unset", "key-3", "user-3", "", "", "", 7)),
		entry("req-unset", "key-3", "user-4", "team-0", "", "", 11),
	}})

	spend := func(sql string, args ...any) float64 {
		var value float64
		require.NoError(t, pool.QueryRow(t.Context(), sql, args...).Scan(&value))
		return value
	}
	user := func(id string) float64 {
		return spend(`SELECT spend FROM "LiteLLM_UserTable" WHERE user_id = $1`, id)
	}
	daily := func(id string) float64 {
		return spend(`SELECT coalesce(sum(spend), 0) FROM "LiteLLM_DailyUserSpend" WHERE user_id = $1`, id)
	}
	assert.Zero(t, user("user-0"))
	assert.Equal(t, 2.0, spend(`SELECT spend FROM "LiteLLM_VerificationToken" WHERE token = 'key-0'`))
	assert.Equal(t, 2.0, spend(`SELECT spend FROM "LiteLLM_OrganizationTable" WHERE organization_id = 'org-0'`))
	assert.Equal(t, 2.0, spend(`SELECT spend FROM "LiteLLM_OrganizationMembership" WHERE user_id = 'user-0' AND organization_id = 'org-0'`))
	assert.Equal(t, 2.0, daily("user-0"))
	assert.Equal(t, 3.0, user("user-1"))
	assert.Zero(t, daily("user-1"), "the daily table is usage and follows the flag")
	assert.Equal(t, 3.0, spend(`SELECT spend FROM "LiteLLM_TeamTable" WHERE team_id = 'team-1'`))
	assert.Zero(t, user("user-2"), "a header names no payer")
	assert.Equal(t, 5.0, spend(`SELECT spend FROM "LiteLLM_TeamTable" WHERE team_id = 'team-2'`))
	assert.Equal(t, 7.0, user("user-3"), "unset: as before")
	assert.Zero(t, user("user-4"))
	assert.Equal(t, 11.0, spend(`SELECT spend FROM "LiteLLM_TeamTable" WHERE team_id = 'team-0'`))
}

// The spend of an organization that pays for its keys but has no row any more
// (deleted while the spend was in flight) debits nobody and is logged, in both
// write modes; nothing is logged for an organization that exists, or for one
// whose keys it does not pay for.
func TestSpendOfAGonePayingOrganizationIsLoggedInPostgres(t *testing.T) {
	for _, singleRoundTrip := range []bool{false, true} {
		t.Run(fmt.Sprintf("single_round_trip=%v", singleRoundTrip), func(t *testing.T) {
			restoreSchemaFlags(t)
			pool := accountingTestPool(t, false)
			at := time.Date(2026, 12, 15, 12, 0, 0, 0, time.UTC)
			entry := func(id, org string, payer models.Payer, spend float64) *models.SpendLogEntry {
				return &models.SpendLogEntry{
					RequestID: id, AirEventID: id, StartTime: at, EndTime: at.Add(time.Second), CallType: "acompletion",
					APIKey: "key-0", UserID: "user-0", OrganizationID: org, Payer: payer,
					Model: "gpt-5", Spend: spend, CustomLLMProvider: "openai", Status: "success", Metadata: "{}",
				}
			}
			var logs bytes.Buffer
			logger := accountingTestLogger(singleRoundTrip, false)
			logger.logger = slog.New(slog.NewTextHandler(&logs, &slog.HandlerOptions{Level: slog.LevelWarn}))
			writeBatches(t, pool, logger, [][]*models.SpendLogEntry{{
				entry("req-gone", "org-gone", models.PayerOrganization, 0.25),
				entry("req-there", "org-0", models.PayerOrganization, 1),
				entry("req-unset", "org-ghost", "", 2),
			}})

			assert.Equal(t, 1, strings.Count(logs.String(), "debited nobody"), logs.String())
			assert.Contains(t, logs.String(), "organization_id=org-gone")
			assert.Contains(t, logs.String(), "amount=0.25")
			var spend float64
			require.NoError(t, pool.QueryRow(t.Context(), `SELECT spend FROM "LiteLLM_OrganizationTable" WHERE organization_id = 'org-0'`).Scan(&spend))
			assert.Equal(t, 1.0, spend)
		})
	}
}
