package proxy

import (
	"runtime"
	"strings"
	"testing"
	"time"

	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	routermodels "github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

// Run with -benchtime=100x to profile a full window of live reads or queued rows.
// Heap after GC excludes transient allocations reported separately by -benchmem.
func BenchmarkRequestBodyMemory(b *testing.B) {
	const (
		bodySize = 1_220_000
		window   = 100
	)
	const prefix = `{"model":"gpt-4o-mini","messages":[{"role":"user","content":"`
	const suffix = `"}]}`
	payload := prefix + strings.Repeat("x", bodySize-len(prefix)-len(suffix)) + suffix

	b.Run("InFlightReadBuffers", func(b *testing.B) {
		bodies := make([][]byte, window)
		before := requestBodyBenchmarkHeap()
		b.ResetTimer()
		for i := range b.N {
			bodies[i%window] = benchmarkReadBody(b, payload)
		}
		b.StopTimer()
		after := requestBodyBenchmarkHeap()
		runtime.KeepAlive(bodies)
		b.ReportMetric((float64(after)-float64(before))/float64(min(b.N, window)), "live-B/request")
		b.ReportMetric(float64(cap(bodies[0])), "buffer-B/request")
	})

	b.Run("CompletedWaitingForSpendFlush", func(b *testing.B) {
		prx := NewTestProxyBuilder().Build()
		db := &stubLiteLLMManager{loggedEntries: make([]*dbmodels.SpendLogEntry, 0, window)}
		prx.LiteLLMDB = db
		setTestModelPrice(prx, "gpt-4o-mini", &routermodels.ModelPrice{
			InputCostPerToken: 0.000001, OutputCostPerToken: 0.000002,
		})
		before := requestBodyBenchmarkHeap()
		b.ResetTimer()
		for range b.N {
			if len(db.loggedEntries) == window {
				clear(db.loggedEntries)
				db.loggedEntries = db.loggedEntries[:0]
			}
			logCtx := testLogCtx(b)
			logCtx.StreamOutcome = "completed"
			logCtx.CompletionStartTime = logCtx.StartTime.Add(time.Second)
			reqbody.New(benchmarkReadBody(b, payload)).Top()
			if err := prx.logSpendToLiteLLMDB(logCtx); err != nil {
				b.Fatal(err)
			}
		}
		b.StopTimer()
		if len(db.loggedEntries) == 0 || db.loggedEntries[0].CompletionStartTime == nil {
			b.Fatal("spend log did not queue a streaming row with TTFT")
		}
		after := requestBodyBenchmarkHeap()
		b.ReportMetric((float64(after)-float64(before))/float64(len(db.loggedEntries)), "live-B/request")
		runtime.KeepAlive(db)
	})
}

func benchmarkReadBody(b *testing.B, payload string) []byte {
	b.Helper()
	body, err := readRequestBody(strings.NewReader(payload), int64(len(payload)), 35<<20)
	if err != nil || len(body) != len(payload) {
		b.Fatalf("read %d bytes: %v", len(body), err)
	}
	return body
}

func requestBodyBenchmarkHeap() uint64 {
	runtime.GC()
	var stats runtime.MemStats
	runtime.ReadMemStats(&stats)
	return stats.HeapAlloc
}
