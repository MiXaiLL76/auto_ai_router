package litellmdb

import (
	"context"
	"net/url"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/google/uuid"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	"github.com/mixaill76/auto_ai_router/internal/testhelpers"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// A personal_organization_id that names no organization stops the manager
// from starting: a typo, or a ${...} the config does not expand, would make
// every organization pay for itself and leave every personal balance unchecked.
func TestNewRefusesAnUnknownPersonalOrganizationInPostgres(t *testing.T) {
	databaseURL := os.Getenv("AIR_LITELLM_TEST_DATABASE_URL")
	if databaseURL == "" {
		t.Skip("AIR_LITELLM_TEST_DATABASE_URL is not set")
	}
	admin, err := pgxpool.New(t.Context(), databaseURL)
	require.NoError(t, err)
	schema := "personal_org_test_" + strings.ReplaceAll(uuid.NewString(), "-", "")
	_, err = admin.Exec(t.Context(), `CREATE SCHEMA `+pgx.Identifier{schema}.Sanitize()+`;
CREATE TABLE `+pgx.Identifier{schema, "LiteLLM_OrganizationTable"}.Sanitize()+` (organization_id TEXT PRIMARY KEY);
INSERT INTO `+pgx.Identifier{schema, "LiteLLM_OrganizationTable"}.Sanitize()+` VALUES ('org-personal')`)
	require.NoError(t, err)
	t.Cleanup(func() {
		_, _ = admin.Exec(context.Background(), "DROP SCHEMA "+pgx.Identifier{schema}.Sanitize()+" CASCADE")
		admin.Close()
	})
	parsed, err := url.Parse(databaseURL)
	require.NoError(t, err)
	query := parsed.Query()
	query.Set("search_path", schema)
	parsed.RawQuery = query.Encode()

	start := func(personal string) (Manager, error) {
		return New(&models.Config{
			DatabaseURL: parsed.String(), MaxConns: 2, MinConns: 0, AuthCacheSize: 10, AuthCacheTTL: time.Second,
			LogQueueSize: 10, LogBatchSize: 1, LogFlushInterval: time.Second, DisableSpendLogging: true,
			PersonalOrganizationID: personal, Logger: testhelpers.NewTestLogger(),
		})
	}
	for _, personal := range []string{"", "org-personal"} {
		manager, err := start(personal)
		require.NoError(t, err, personal)
		require.NoError(t, manager.Shutdown(t.Context()))
	}
	for _, personal := range []string{"org-typo", "${PERSONAL_ORGANIZATION_ID}"} {
		manager, err := start(personal)
		assert.ErrorIs(t, err, ErrUnknownPersonalOrganization, personal)
		assert.Nil(t, manager)
	}
}
