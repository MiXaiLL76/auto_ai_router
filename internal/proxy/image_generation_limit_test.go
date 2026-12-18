package proxy

import (
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestImageGenerationLimitAcquireRelease(t *testing.T) {
	l := &imageGenerationLimit{max: 2}
	assert.True(t, l.acquire())
	assert.True(t, l.acquire())
	assert.False(t, l.acquire(), "the cap is 2, a third slot is refused")
	l.release()
	assert.True(t, l.acquire(), "a released slot is available again")
	assert.Equal(t, int64(2), l.current.Load())
}

func TestImageGenerationLimitZeroIsNoCap(t *testing.T) {
	l := &imageGenerationLimit{max: 0}
	for range 1000 {
		assert.True(t, l.acquire())
	}
	// A disabled limit never bothers to count: nothing to release either.
	assert.Zero(t, l.current.Load())
}

func TestImageGenerationLimitConcurrent(t *testing.T) {
	const max, attempts = 3, 200
	l := &imageGenerationLimit{max: max}
	var wg sync.WaitGroup
	var accepted, refused int64
	var mu sync.Mutex
	for range attempts {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if l.acquire() {
				mu.Lock()
				accepted++
				mu.Unlock()
				defer l.release()
			} else {
				mu.Lock()
				refused++
				mu.Unlock()
			}
		}()
	}
	wg.Wait()
	assert.Equal(t, int64(attempts), accepted+refused)
	assert.Zero(t, l.current.Load(), "every acquired slot was released")
}
