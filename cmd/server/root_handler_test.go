package main

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/monitoring"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel"
	sdkmetric "go.opentelemetry.io/otel/sdk/metric"
	"go.opentelemetry.io/otel/sdk/metric/metricdata"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
)

// Per-key metrics must be recorded whether or not tracing is enabled, and
// must not cost the otelhttp request metrics their route.
func TestNewRootHandler_KeyMetrics(t *testing.T) {
	for name, tracesEnabled := range map[string]bool{"traces off": false, "traces on": true} {
		t.Run(name, func(t *testing.T) {
			recorder := tracetest.NewSpanRecorder()
			previous := otel.GetTracerProvider()
			otel.SetTracerProvider(sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder)))
			t.Cleanup(func() { otel.SetTracerProvider(previous) })
			reader := sdkmetric.NewManualReader()
			previousMeter := otel.GetMeterProvider()
			otel.SetMeterProvider(sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader)))
			t.Cleanup(func() { otel.SetMeterProvider(previousMeter) })

			reg := prometheus.NewRegistry()
			keyMetrics, err := monitoring.NewKeyMetrics(reg, monitoring.KeyMetricsOptions{InfoLabels: []string{}})
			require.NoError(t, err)

			authenticate := func(r *http.Request) {
				monitoring.SetRequestKeyIdentity(r.Context(), monitoring.KeyIdentity{Key: "k"})
			}
			mux := http.NewServeMux()
			mux.HandleFunc("/v1/ok", func(w http.ResponseWriter, r *http.Request) {
				authenticate(r)
				_, _ = io.WriteString(w, "ok")
				w.(http.Flusher).Flush()
			})
			mux.HandleFunc("/v1/limited", func(w http.ResponseWriter, r *http.Request) {
				authenticate(r)
				w.WriteHeader(http.StatusTooManyRequests)
			})
			// A WebSocket upgrade takes the connection over; its turns are
			// counted by the WebSocket handlers, not by the middleware.
			mux.HandleFunc("/v1/hijack", func(w http.ResponseWriter, r *http.Request) {
				authenticate(r)
				conn, _, err := w.(http.Hijacker).Hijack()
				if !assert.NoError(t, err) {
					return
				}
				_, _ = io.WriteString(conn, "HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
				_ = conn.Close()
			})
			mux.HandleFunc("/metrics", func(http.ResponseWriter, *http.Request) {})

			// Close waits for the handlers, so spans and counters are final.
			server := httptest.NewServer(newRootHandler(mux, &config.Config{}, keyMetrics, tracesEnabled))
			defer server.Close()
			for _, path := range []string{"/v1/ok", "/v1/limited", "/v1/hijack", "/metrics"} {
				resp, err := server.Client().Get(server.URL + path)
				require.NoError(t, err)
				_, _ = io.Copy(io.Discard, resp.Body)
				require.NoError(t, resp.Body.Close())
			}
			server.Close()

			require.NoError(t, testutil.GatherAndCompare(reg, strings.NewReader(`
# HELP auto_ai_router_key_requests_total Total client requests per API key (hash prefix) and final HTTP status; join with auto_ai_router_key_info for owner labels
# TYPE auto_ai_router_key_requests_total counter
auto_ai_router_key_requests_total{key="k",status="200"} 1
auto_ai_router_key_requests_total{key="k",status="429"} 1
`), "auto_ai_router_key_requests_total"))

			var spans []string
			for _, span := range recorder.Ended() {
				spans = append(spans, span.Name())
			}
			var collected metricdata.ResourceMetrics
			require.NoError(t, reader.Collect(t.Context(), &collected))
			var routes []string
			for _, scope := range collected.ScopeMetrics {
				for _, metric := range scope.Metrics {
					if metric.Name != "http.server.request.duration" {
						continue
					}
					histogram, ok := metric.Data.(metricdata.Histogram[float64])
					require.True(t, ok)
					for _, point := range histogram.DataPoints {
						route, _ := point.Attributes.Value("http.route")
						routes = append(routes, route.AsString())
					}
				}
			}
			if !tracesEnabled {
				assert.Empty(t, spans)
				assert.Empty(t, routes)
				return
			}
			assert.ElementsMatch(t, []string{"GET /v1/ok", "GET /v1/limited", "GET /v1/hijack"}, spans)
			assert.ElementsMatch(t, []string{"/v1/ok", "/v1/limited", "/v1/hijack"}, routes)
		})
	}
}
