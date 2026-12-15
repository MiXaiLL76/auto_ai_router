package imagepolicycache

import (
	"context"
	"os"
	"testing"
	"time"

	"github.com/google/uuid"
	"github.com/stretchr/testify/require"
	"github.com/valkey-io/valkey-go"
)

func TestNewImageKey(t *testing.T) {
	image := []byte{0, 1, 2}
	key := NewImageKey("key-a-hash", "model-a", image)
	require.Equal(t, key, NewImageKey("key-a-hash", "model-a", []byte{0, 1, 2}))
	require.NotEqual(t, key, NewImageKey("key-b-hash", "model-a", image))
	require.NotEqual(t, key, NewImageKey("key-a-hash", "model-b", image))
	require.NotEqual(t, key, NewImageKey("key-a-hash", "model-a", []byte{0, 1, 3}))
	require.NotEqual(t, key, NewRequestKey("key-a-hash", "image-bytes", "", image))
	require.NotEqual(t, key, NewRequestKey("key-a-hash", "/v1/chat/completions", "application/json", image))

	for _, prefix := range []string{"ru01", "ru02", "rl:"} {
		cache := NewRedis(nil, prefix)
		require.Regexp(t, "^"+prefix+"image-policy-refusal:v1:[0-9a-f]{64}$", cache.redisKey(key))
	}
}

func TestRedisCacheRefusalKeepsInitialTTL(t *testing.T) {
	t.Run("default TTL", func(t *testing.T) {
		testRedisCacheRefusalTTL(t, 0, 5*time.Minute)
	})
	t.Run("configured TTL", func(t *testing.T) {
		testRedisCacheRefusalTTL(t, 150*time.Second, 150*time.Second)
	})
}

func testRedisCacheRefusalTTL(t *testing.T, configuredTTL, expectedTTL time.Duration) {
	t.Helper()
	addr := os.Getenv("VALKEY_ADDR")
	if addr == "" {
		t.Skip("VALKEY_ADDR not set")
	}
	newClient := func() valkey.Client {
		t.Helper()
		client, err := valkey.NewClient(valkey.ClientOption{
			InitAddress:       []string{addr},
			ForceSingleClient: true,
		})
		require.NoError(t, err)
		t.Cleanup(client.Close)
		return client
	}

	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	client := newClient()
	prefix := "test:" + uuid.NewString() + ":"
	firstRouter := NewRedisWithTTL(client, prefix, configuredTTL)
	secondRouter := NewRedisWithTTL(newClient(), prefix, configuredTTL)
	key := NewImageKey("key-a-hash", "model-a", []byte{0, 1, 2})
	redisKey := firstRouter.redisKey(key)

	checkFullTTL := func() {
		t.Helper()
		ttl, err := client.Do(ctx, client.B().Pttl().Key(redisKey).Build()).ToInt64()
		require.NoError(t, err)
		require.Greater(t, ttl, (expectedTTL - 5*time.Second).Milliseconds())
		require.LessOrEqual(t, ttl, expectedTTL.Milliseconds())
	}

	found, err := secondRouter.Contains(ctx, key)
	require.NoError(t, err)
	require.False(t, found)
	require.NoError(t, firstRouter.Remember(ctx, key))
	checkFullTTL()

	const remainingTTL = 30 * time.Second
	require.NoError(t, client.Do(ctx, client.B().Pexpire().Key(redisKey).Milliseconds(remainingTTL.Milliseconds()).Build()).Error())
	found, err = secondRouter.Contains(ctx, key)
	require.NoError(t, err)
	require.True(t, found)
	ttl, err := client.Do(ctx, client.B().Pttl().Key(redisKey).Build()).ToInt64()
	require.NoError(t, err)
	require.Positive(t, ttl)
	require.LessOrEqual(t, ttl, remainingTTL.Milliseconds())

	require.NoError(t, secondRouter.Remember(ctx, key))
	ttlAfterWrite, err := client.Do(ctx, client.B().Pttl().Key(redisKey).Build()).ToInt64()
	require.NoError(t, err)
	require.Positive(t, ttlAfterWrite)
	require.LessOrEqual(t, ttlAfterWrite, ttl)

	require.NoError(t, client.Do(ctx, client.B().Pexpire().Key(redisKey).Milliseconds(20).Build()).Error())
	require.Eventually(t, func() bool {
		found, err := secondRouter.Contains(ctx, key)
		return err == nil && !found
	}, time.Second, 10*time.Millisecond)

	require.NoError(t, secondRouter.Remember(ctx, key))
	checkFullTTL()
}
