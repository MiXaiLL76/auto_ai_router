package webui

import (
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
)

func TestFormatCount(t *testing.T) {
	cases := map[int]string{
		-1: "unlimited", 0: "0", 999: "999", 1000: "1k", 1500: "1.5k", 12_000: "12k", 3_400_000: "3.4M",
	}
	for n, want := range cases {
		assert.Equal(t, want, formatCount(n))
	}
}

func TestFormatRate(t *testing.T) {
	assert.Equal(t, "12 / 100", formatRate(12, 100))
	assert.Equal(t, "12 / unlimited", formatRate(12, 0))
	assert.Equal(t, "idle", formatRate(0, -1))
}

func TestFormatRemaining(t *testing.T) {
	cases := map[time.Duration]string{
		0:                             "<1m",
		20 * time.Second:              "1m",
		59 * time.Minute:              "59m",
		time.Hour:                     "1h",
		90 * time.Minute:              "1h 30m",
		48 * time.Hour:                "2d",
		50*time.Hour + 10*time.Minute: "2d 2h",
	}
	for d, want := range cases {
		assert.Equal(t, want, formatRemaining(d), d.String())
	}
}

func TestFormatErrorCounts(t *testing.T) {
	assert.Empty(t, formatErrorCounts(nil))
	assert.Equal(t, "1×429 4×500", formatErrorCounts(map[int]int{500: 4, 429: 1}), "ordered by code")
}

func TestUsage(t *testing.T) {
	idle := newUsage(0, 0)
	assert.True(t, idle.Idle())
	assert.Equal(t, "—", idle.Label())

	unlimited := newUsage(1500, 0)
	assert.False(t, unlimited.Limited())
	assert.Equal(t, "1.5k / ∞", unlimited.Label())
	assert.Zero(t, unlimited.Percent)

	assert.Empty(t, newUsage(59, 100).Level)
	assert.Equal(t, classWarn, newUsage(60, 100).Level)
	assert.Equal(t, classBad, newUsage(80, 100).Level)
	assert.Equal(t, 100, newUsage(500, 100).Percent, "the bar never overflows")
	assert.Equal(t, "500 / 100", newUsage(500, 100).Label())
}

func TestCompactURL(t *testing.T) {
	assert.Empty(t, compactURL("  "))
	assert.Equal(t, "api.openai.com/v1", compactURL("https://api.openai.com/v1/"))
	assert.Equal(t, "core:8080", compactURL("http://core:8080"))
	assert.Equal(t, "host/path", compactURL("host/path"))
	assert.Equal(t, "ger01.example:8443", hostOf("https://ger01.example:8443/v1"))
}

func TestTruncate(t *testing.T) {
	assert.Equal(t, "short", truncate("short", 10))
	assert.Equal(t, "абвг…", truncate("абвгдеж", 5), "counts characters, not bytes")
}

func TestDomID(t *testing.T) {
	a, b := domID("model", "vendor/model a"), domID("model", "vendor/model_a")
	assert.Regexp(t, `^model-vendor_model_a-[0-9a-f]{8}$`, a)
	assert.NotEqual(t, a, b, "names that sanitise alike still get different ids")
	assert.Equal(t, a, domID("model", "vendor/model a"), "the id is stable")
}
