// Package imagepolicycache stores temporary content-policy refusals.
package imagepolicycache

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"io"
	"time"

	"github.com/valkey-io/valkey-go"
)

const defaultRefusalTTL = 5 * time.Minute

// RequestKey identifies a refusal within one authenticated API key.
type RequestKey [sha256.Size]byte

// NewRequestKey uses the original body bytes and the router's canonical endpoint.
// The caller passes the authenticated API key's hash.
func NewRequestKey(apiKeyHash, canonicalEndpoint, contentType string, body []byte) RequestKey {
	hash := sha256.New()
	var length [8]byte
	for _, field := range []string{apiKeyHash, canonicalEndpoint, contentType} {
		// Lengths keep field boundaries unambiguous.
		binary.BigEndian.PutUint64(length[:], uint64(len(field)))
		_, _ = hash.Write(length[:])
		_, _ = io.WriteString(hash, field)
	}
	bodyHash := sha256.Sum256(body)
	_, _ = hash.Write(bodyHash[:])
	return RequestKey(hash.Sum(nil))
}

// NewImageKey scopes the hash of the image bytes to the authenticated API key.
func NewImageKey(apiKeyHash string, image []byte) RequestKey {
	return NewRequestKey(apiKeyHash, "image-bytes", "", image)
}

type RedisCache struct {
	client    valkey.Client
	keyPrefix string
	ttl       time.Duration
}

// NewRedis uses an existing Redis/Valkey client owned by the caller.
func NewRedis(client valkey.Client, keyPrefix string) *RedisCache {
	return NewRedisWithTTL(client, keyPrefix, 0)
}

// NewRedisWithTTL принимает срок из конфигурации. Ноль включает стандартные пять минут.
func NewRedisWithTTL(client valkey.Client, keyPrefix string, ttl time.Duration) *RedisCache {
	if ttl == 0 {
		ttl = defaultRefusalTTL
	}
	return &RedisCache{client: client, keyPrefix: keyPrefix + "image-policy-refusal:v1:", ttl: ttl}
}

func (c *RedisCache) redisKey(key RequestKey) string {
	return c.keyPrefix + hex.EncodeToString(key[:])
}

// Remember stores a refusal marker with its initial expiration.
func (c *RedisCache) Remember(ctx context.Context, key RequestKey) error {
	cmd := c.client.B().Set().Key(c.redisKey(key)).Value("1").Px(c.ttl).Build()
	if err := c.client.Do(ctx, cmd).Error(); err != nil {
		return fmt.Errorf("image policy cache: store refusal: %w", err)
	}
	return nil
}

// RefreshIfPresent atomically checks for a refusal and resets its TTL.
func (c *RedisCache) RefreshIfPresent(ctx context.Context, key RequestKey) (bool, error) {
	cmd := c.client.B().Pexpire().Key(c.redisKey(key)).Milliseconds(c.ttl.Milliseconds()).Build()
	refreshed, err := c.client.Do(ctx, cmd).AsBool()
	if err != nil {
		return false, fmt.Errorf("image policy cache: refresh refusal: %w", err)
	}
	return refreshed, nil
}
