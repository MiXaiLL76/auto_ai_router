package config

import (
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gopkg.in/yaml.v3"
)

func TestKafkaConfigLogQueueFullTimeout(t *testing.T) {
	assert.Equal(t, 5*time.Second, defaultKafkaConfig().LogQueueFullTimeout, "no kafka section")

	var cfg KafkaConfig
	require.NoError(t, yaml.Unmarshal([]byte("enabled: false\n"), &cfg))
	assert.Equal(t, 5*time.Second, cfg.LogQueueFullTimeout, "today's wait by default")

	require.NoError(t, yaml.Unmarshal([]byte("log_queue_full_timeout: 0s\n"), &cfg))
	assert.Zero(t, cfg.LogQueueFullTimeout)
	require.NoError(t, yaml.Unmarshal([]byte("log_queue_full_timeout: 0\n"), &cfg))
	assert.Zero(t, cfg.LogQueueFullTimeout)
	require.NoError(t, yaml.Unmarshal([]byte("log_queue_full_timeout: 250ms\n"), &cfg))
	assert.Equal(t, 250*time.Millisecond, cfg.LogQueueFullTimeout)
	assert.Error(t, yaml.Unmarshal([]byte("log_queue_full_timeout: soon\n"), &cfg))
}

func TestKafkaConfigLogQueueFullTimeoutRange(t *testing.T) {
	for _, enabled := range []bool{true, false} {
		c := baseValidConfigForKafkaTests()
		c.Kafka = defaultKafkaConfig()
		c.Kafka.Enabled = enabled
		c.Kafka.Brokers = []string{"kafka:9092"}
		for _, valid := range []time.Duration{0, 250 * time.Millisecond, 5 * time.Second} {
			c.Kafka.LogQueueFullTimeout = valid
			assert.NoError(t, c.Validate(), "%s, kafka.enabled=%t", valid, enabled)
		}
		for _, invalid := range []time.Duration{-time.Second, 6 * time.Second} {
			c.Kafka.LogQueueFullTimeout = invalid
			assert.ErrorContains(t, c.Validate(), "kafka.log_queue_full_timeout must be between 0 and 5s", "%s, kafka.enabled=%t", invalid, enabled)
		}
	}
}
