package proxy

// Usage and billing of a realtime session.
//
// The two providers report usage in different shapes, so the router has one
// mapper per protocol:
//
//   - Qwen reports the session's totals on every response.done. The report
//     is cumulative, so the router books the difference to the previous
//     report -- summing the reports would bill the session many times over.
//   - Gemini reports the usage of every turn. The input of a turn is the
//     whole context (the provider bills it that way), so the router sums
//     the turns; the input has to be read from promptTokensDetails, not
//     from promptTokenCount, or the router would bill less than Google
//     charges.
//
// Every booked chunk becomes its own spend row with its own request id, and
// all rows of one session share the session id. That way a crash or a
// redeploy costs the client at most the chunk that was in flight, and the
// budget is up to date while the session runs.

import (
	"context"
	"encoding/json"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/converter"
	"github.com/mixaill76/auto_ai_router/internal/requestid"
)

// realtimeUsageSnapshot is one usage report in the router's own fields.
type realtimeUsageSnapshot struct {
	promptTokens      int
	audioInputTokens  int
	imageTokens       int
	videoInputTokens  int
	completionTokens  int
	audioOutputTokens int
	outputTextTokens  int
	reasoningTokens   int
}

// tokenUsage turns the snapshot into the router's token usage.
func (u realtimeUsageSnapshot) tokenUsage() *converter.TokenUsage {
	return &converter.TokenUsage{
		PromptTokens:      u.promptTokens,
		CompletionTokens:  u.completionTokens,
		AudioInputTokens:  u.audioInputTokens,
		AudioOutputTokens: u.audioOutputTokens,
		OutputTextTokens:  u.outputTextTokens,
		ImageTokens:       u.imageTokens,
		VideoInputTokens:  u.videoInputTokens,
		ReasoningTokens:   u.reasoningTokens,
	}
}

// total is the number of tokens the snapshot accounts for.
func (u realtimeUsageSnapshot) total() int {
	return u.promptTokens + u.completionTokens
}

// subtract returns the difference between two reports. The difference is
// clamped at zero: a provider that reports less than before (a reset
// session) must not produce a negative delta.
func (u realtimeUsageSnapshot) subtract(previous realtimeUsageSnapshot) realtimeUsageSnapshot {
	return realtimeUsageSnapshot{
		promptTokens:      max(u.promptTokens-previous.promptTokens, 0),
		audioInputTokens:  max(u.audioInputTokens-previous.audioInputTokens, 0),
		imageTokens:       max(u.imageTokens-previous.imageTokens, 0),
		videoInputTokens:  max(u.videoInputTokens-previous.videoInputTokens, 0),
		completionTokens:  max(u.completionTokens-previous.completionTokens, 0),
		audioOutputTokens: max(u.audioOutputTokens-previous.audioOutputTokens, 0),
		outputTextTokens:  max(u.outputTextTokens-previous.outputTextTokens, 0),
		reasoningTokens:   max(u.reasoningTokens-previous.reasoningTokens, 0),
	}
}

// realtimeQwenUsage is Qwen's usage report.
type realtimeQwenUsage struct {
	InputTokens        int `json:"input_tokens"`
	OutputTokens       int `json:"output_tokens"`
	TotalTokens        int `json:"total_tokens"`
	InputTokensDetails struct {
		TextTokens  int `json:"text_tokens"`
		AudioTokens int `json:"audio_tokens"`
		// VideoTokens are the video frames the client sent; Alibaba
		// bills them like image input.
		VideoTokens int `json:"video_tokens"`
	} `json:"input_tokens_details"`
	OutputTokensDetails struct {
		TextTokens  int `json:"text_tokens"`
		AudioTokens int `json:"audio_tokens"`
	} `json:"output_tokens_details"`
}

// snapshot maps Qwen's usage onto the router's fields.
func (u realtimeQwenUsage) snapshot() realtimeUsageSnapshot {
	return realtimeUsageSnapshot{
		promptTokens:      u.InputTokens,
		audioInputTokens:  u.InputTokensDetails.AudioTokens,
		imageTokens:       u.InputTokensDetails.VideoTokens,
		completionTokens:  u.OutputTokens,
		audioOutputTokens: u.OutputTokensDetails.AudioTokens,
		outputTextTokens:  u.OutputTokensDetails.TextTokens,
	}
}

// realtimeQwenFrame is the part of a Qwen frame the router reads.
type realtimeQwenFrame struct {
	Type     string `json:"type"`
	Response struct {
		Usage *realtimeQwenUsage `json:"usage"`
	} `json:"response"`
	// Some builds put the usage next to the response instead of inside it.
	Usage *realtimeQwenUsage `json:"usage"`
}

// realtimeGeminiTokenDetails is one modality's share of a Live API usage
// report.
type realtimeGeminiTokenDetails struct {
	Modality   string `json:"modality"`
	TokenCount int    `json:"tokenCount"`
}

// realtimeGeminiUsage is the Live API's usage report.
type realtimeGeminiUsage struct {
	PromptTokenCount      int                          `json:"promptTokenCount"`
	ResponseTokenCount    int                          `json:"responseTokenCount"`
	ThoughtsTokenCount    int                          `json:"thoughtsTokenCount"`
	TotalTokenCount       int                          `json:"totalTokenCount"`
	PromptTokensDetails   []realtimeGeminiTokenDetails `json:"promptTokensDetails"`
	ResponseTokensDetails []realtimeGeminiTokenDetails `json:"responseTokensDetails"`
}

// snapshot maps the Live API's usage onto the router's fields.
//
// The input of a turn is the sum of the modalities the turn carried: the
// Live API bills the whole context of the turn, and promptTokenCount is
// not that number (it does not break the modalities down). Every modality
// the provider reports is counted -- text, audio, image and video -- so a
// turn that carried a picture is not billed as if it carried nothing.
//
// The thinking tokens are part of the completion: the provider counts them
// as generated tokens, and the router's totals (the key's TPM counter and
// the spend rows) have to count them the same way. They stay in the
// reasoning breakdown as well, which is where the price calculator takes
// them from.
func (u realtimeGeminiUsage) snapshot() realtimeUsageSnapshot {
	var textInput, audioInput, imageInput, videoInput int
	for _, detail := range u.PromptTokensDetails {
		switch detail.Modality {
		case "TEXT":
			textInput += detail.TokenCount
		case "AUDIO":
			audioInput += detail.TokenCount
		case "IMAGE":
			imageInput += detail.TokenCount
		case "VIDEO":
			videoInput += detail.TokenCount
		}
	}
	var textOutput, audioOutput int
	for _, detail := range u.ResponseTokensDetails {
		switch detail.Modality {
		case "TEXT":
			textOutput += detail.TokenCount
		case "AUDIO":
			audioOutput += detail.TokenCount
		}
	}
	return realtimeUsageSnapshot{
		promptTokens:      textInput + audioInput + imageInput + videoInput,
		audioInputTokens:  audioInput,
		imageTokens:       imageInput,
		videoInputTokens:  videoInput,
		completionTokens:  u.ResponseTokenCount + u.ThoughtsTokenCount,
		audioOutputTokens: audioOutput,
		outputTextTokens:  textOutput,
		reasoningTokens:   u.ThoughtsTokenCount,
	}
}

// realtimeGeminiFrame is the part of a Live API frame the router reads.
type realtimeGeminiFrame struct {
	UsageMetadata *realtimeGeminiUsage `json:"usageMetadata"`
	GoAway        *struct {
		TimeLeft string `json:"timeLeft"`
	} `json:"goAway"`
	SessionResumptionUpdate *struct {
		NewHandle string `json:"newHandle"`
	} `json:"sessionResumptionUpdate"`
}

// handleQwenFrame books the usage a Qwen frame reports.
//
// Qwen's report is cumulative: it carries the totals of the whole session.
// The router books the difference to the previous report, so the session's
// total is the last report, not the sum of the reports.
func (s *realtimeSession) handleQwenFrame(body []byte) {
	var frame realtimeQwenFrame
	if json.Unmarshal(body, &frame) != nil {
		return
	}
	usage := frame.Response.Usage
	if usage == nil {
		usage = frame.Usage
	}
	if usage == nil {
		return
	}
	current := usage.snapshot()

	s.mu.Lock()
	previous := realtimeUsageSnapshot{}
	if s.lastUsage != nil {
		previous = *s.lastUsage
	}
	s.lastUsage = &current
	s.mu.Unlock()

	delta := current.subtract(previous)
	if delta.total() == 0 {
		return
	}
	s.bookRealtimeUsage(delta.tokenUsage(), time.Now())
}

// handleGeminiFrame books the usage a Live API frame reports and binds the
// resumption handle to the credential that served the session.
func (s *realtimeSession) handleGeminiFrame(body []byte) {
	var frame realtimeGeminiFrame
	if json.Unmarshal(body, &frame) != nil {
		return
	}
	if frame.SessionResumptionUpdate != nil && frame.SessionResumptionUpdate.NewHandle != "" {
		s.bindResumptionHandle(frame.SessionResumptionUpdate.NewHandle)
	}
	if frame.UsageMetadata == nil {
		return
	}
	snapshot := frame.UsageMetadata.snapshot()
	if snapshot.total() == 0 {
		return
	}
	// Every turn is billed on its own: the Live API bills the whole
	// context of a turn, so the turns are summed.
	s.bookRealtimeUsage(snapshot.tokenUsage(), time.Now())
}

// bindResumptionHandle remembers which credential served a resumption
// handle, so a client that comes back with the handle continues on the
// same account (a handle is bound to the account that issued it).
//
// The binding lives as long as the session store's TTL, which is shorter
// than the provider's two hours -- a resumption after that window starts a
// new session on another credential.
func (s *realtimeSession) bindResumptionHandle(handle string) {
	if s.proxy.sessionStore == nil {
		return
	}
	s.proxy.sessionStore.Set(handle, s.log.ModelID, s.credential.Name)
}

// bookRealtimeUsage writes the spend row of one usage report and keeps the
// session's budget accounting in step with it.
func (s *realtimeSession) bookRealtimeUsage(usage *converter.TokenUsage, at time.Time) {
	if usage == nil {
		return
	}
	normalized := usage.Normalize()
	if normalized == nil || normalized.Total() == 0 {
		return
	}
	cost := s.realtimeCost(normalized)
	if cost > 0 {
		s.mu.Lock()
		s.intervalActual += cost
		s.totalActual += cost
		s.mu.Unlock()
	}
	// The spend row and the key's TPM counters are written by the session's
	// booking worker: both touch the shared spend pipeline and Redis, and a
	// full Kafka/LiteLLM queue blocks for seconds, which must not stall the
	// audio relay. The budget accounting above stays synchronous so interval
	// settlement sees the cost immediately.
	delta := s.newDeltaLogContext(normalized, at)
	s.enqueueBooking(realtimeUsageBooking{delta: delta, tokens: normalized.Total()})
}

// consumeRealtimeTokens charges the reported tokens to the key's TPM
// counters.
//
// This is the only place a realtime session charges its tokens: the spend
// rows of the session carry no TPM entities, so the spend logger does not
// charge them a second time.
func (s *realtimeSession) consumeRealtimeTokens(tokens int) {
	if tokens <= 0 || !s.proxy.keyRateLimitsEnabled || s.proxy.keyRateLimiter == nil {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	for _, entity := range s.log.rateLimitedTPMEntities {
		s.proxy.keyRateLimiter.ConsumeTokensCtx(ctx, entity, tokens)
	}
}

// realtimeCost is what one usage report costs the client, margin included.
// It is computed here (and again by the spend logger) so the session's
// budget accounting sees the same number the client is billed.
func (s *realtimeSession) realtimeCost(usage *converter.TokenUsage) float64 {
	price := s.log.ModelPrice
	if price == nil {
		return 0
	}
	costs := price.CalculateCostsWithResolver(usage, s.proxy.billingPriceResolver(s.log))
	if costs == nil {
		return 0
	}
	// The margin is applied to a copy: the spend logger applies it to its
	// own costs, and applying it twice would bill the client twice.
	margined := *costs
	s.log.applyCostMargin(&margined)
	return margined.TotalCost
}

// newDeltaLogContext builds the spend row of one usage report.
//
// The row carries its own request id (so it never collides with another
// row) and the session's id, which ties all rows of one session together
// in the spend logs.
func (s *realtimeSession) newDeltaLogContext(usage *converter.TokenUsage, at time.Time) *RequestLogContext {
	delta := &RequestLogContext{
		RequestID:             requestid.New(),
		EventID:               requestid.New(),
		StartTime:             at,
		Request:               s.request,
		Token:                 s.log.Token,
		TokenInfo:             s.log.TokenInfo,
		Scope:                 s.log.Scope,
		PublicModelID:         s.log.PublicModelID,
		CanonicalModelID:      s.log.CanonicalModelID,
		ModelID:               s.log.ModelID,
		RealModelID:           s.log.RealModelID,
		SessionID:             s.sessionID,
		Credential:            s.credential,
		ActualCredentialName:  s.log.ActualCredentialName,
		TargetURL:             s.targetURL,
		TokenUsage:            usage,
		Status:                "success",
		HTTPStatus:            200,
		StreamOutcome:         "completed",
		PublicAliasID:         s.log.PublicAliasID,
		BillingProfileID:      s.log.BillingProfileID,
		BillingProfileSHA256:  s.log.BillingProfileSHA256,
		BillingOrganizationID: s.log.BillingOrganizationID,
		BillingPriceSource:    s.log.BillingPriceSource,
		BillingProfileVersion: s.log.BillingProfileVersion,
		BillingPriceLive:      s.log.BillingPriceLive,
		OrganizationPolicy:    s.log.OrganizationPolicy,
	}
	// The price was resolved once for the session; the rows of the session
	// are billed from that very row.
	delta.setBillingPrice(s.log.PriceModelID, s.log.ModelPrice, s.log.PriceWindow)
	// The key's TPM limit is charged by the session itself (see
	// consumeRealtimeTokens), and only there. The spend row must not carry
	// the TPM entities: the spend logger would charge the same tokens a
	// second time, and a key with a TPM limit would run into it at half the
	// limit it was given.
	return delta
}
