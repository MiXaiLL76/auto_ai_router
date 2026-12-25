package proxy

import (
	"context"
	"encoding/json"
	"errors"
	"maps"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb/auth"
	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	routermodels "github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/scope"
	"github.com/mixaill76/auto_ai_router/internal/video"
)

// VideoIdempotencyKeys reports whether an organization already has a job for
// an Idempotency-Key.
type VideoIdempotencyKeys interface {
	HasIdempotencyKey(ctx context.Context, org, idem string) (bool, error)
}

// videoProvider names the provider of every video job in spend logs and cost margins.
const videoProvider = "runway"

type VideoPrincipalResolver struct {
	proxy *Proxy
	keys  VideoIdempotencyKeys
}

// NewVideoPrincipalResolver builds the resolver. keys may be nil; then every
// create counts against RPM, including a repeat of an Idempotency-Key.
func NewVideoPrincipalResolver(p *Proxy, keys VideoIdempotencyKeys) *VideoPrincipalResolver {
	return &VideoPrincipalResolver{proxy: p, keys: keys}
}

func (r *VideoPrincipalResolver) ResolvePrincipal(w http.ResponseWriter, req *http.Request, model string) (video.Principal, error) {
	if r == nil || r.proxy == nil {
		WriteErrorServiceUnavailable(w, "Service unavailable")
		return video.Principal{}, errors.New("video admission unavailable")
	}
	tokenInfo, visibility, ok := r.proxy.AuthenticateClientRequestScoped(w, req)
	if !ok {
		return video.Principal{}, errors.New("video authentication failed")
	}
	// The master key has no verification-token row to hold a budget against.
	if tokenInfo.IsMasterKey {
		WriteErrorNotFound(w, "Video is not enabled for this key")
		return video.Principal{}, errors.New("video master key")
	}
	policy, dangling := r.proxy.OrganizationPolicyForTokenInfo(tokenInfo)
	// A deleted team loses its price overrides, so its jobs could not be
	// priced and billed under the same team.
	if dangling || tokenInfo.TeamDangling {
		WriteErrorForbidden(w, "Forbidden")
		return video.Principal{}, errors.New("video organization unavailable")
	}
	// A key without an organization owns its jobs and is priced from
	// model_prices_link; an organization needs its own video policy.
	if policy == nil && (tokenInfo.DirectOrganizationID != "" || tokenInfo.TeamOrganizationID != "") {
		WriteErrorNotFound(w, "Video is not enabled for this organization")
		return video.Principal{}, errors.New("video organization policy missing")
	}

	principal := video.Principal{
		APIKeyHash:    tokenInfo.Token,
		UserID:        tokenInfo.UserID,
		TeamID:        tokenInfo.TeamID,
		BillingTeamID: tokenInfo.TeamID,
		Currency:      "USD",
		Payer:         string(tokenInfo.Payer),
	}
	if policy != nil {
		principal.OrganizationID = policy.OrganizationID
		principal.PriceProfileID = policy.PriceProfileID
		principal.PriceProfileSHA256 = policy.ProfileSHA256
	}
	if model == "" {
		return principal, nil
	}
	// The video worker uses its own provider client. It cannot enforce
	// credential visibility for a new job.
	if visibility.HasCredentialRestriction() {
		WriteErrorServiceUnavailable(w, errNoPermittedCredential.Error())
		return video.Principal{}, errNoPermittedCredential
	}

	price, source, err := r.videoPrice(req.Context(), w, tokenInfo, policy, visibility, model)
	if err != nil {
		return video.Principal{}, err
	}
	if price == nil || price.OutputCostPerVideoPerSecond <= 0 {
		WriteErrorServiceUnavailable(w, "Model pricing unavailable")
		return video.Principal{}, errors.New("video model price unavailable")
	}
	principal.RatePerSecond = strconv.FormatFloat(price.OutputCostPerVideoPerSecond, 'f', -1, 64)
	// principal.PriceProfileSHA256 above was set from the organization's
	// file-loaded profile before the price itself was resolved; when the DB
	// source won, it must be overwritten here, or settlement metadata would
	// keep claiming the file checksum for a charge billed from a different
	// payload entirely (see organization_policy.go's applyPriceSourceToLogCtx,
	// the same fix for text/vision requests).
	principal.PriceSource = source.Source
	if source.Source == priceSourceDB {
		principal.PriceProfileSHA256 = source.SHA256
		principal.PriceProfileVersion = source.Version
	}
	// The key hierarchy's cost margin applies as it does to text requests.
	if margin, ok := tokenInfo.CostMargin(videoProvider, model); ok {
		principal.MarginPercent = strconv.FormatFloat(margin.Percentage, 'f', -1, 64)
		principal.MarginFixedAmount = strconv.FormatFloat(margin.FixedAmount, 'f', -1, 64)
	}
	limited := tokenInfo
	if limited.OrganizationID != principal.OrganizationID {
		limited = tokenInfo.Clone()
		limited.OrganizationID = principal.OrganizationID
	}
	if !r.isRepeat(req, principal.Scope()) && r.proxy.videoRateLimited(req.Context(), limited) {
		WriteErrorRateLimit(w, "Rate limit exceeded")
		return video.Principal{}, errors.New("video rate limit exceeded")
	}
	return principal, nil
}

// videoPrice resolves the model the key may use and its price: from the
// organization policy when there is one, from model_prices_link otherwise.
// The price overrides of the key's team and key apply in both cases.
func (r *VideoPrincipalResolver) videoPrice(ctx context.Context, w http.ResponseWriter, info *dbmodels.TokenInfo, policy *routermodels.OrganizationPolicy, visibility scope.Context, model string) (*routermodels.ModelPrice, priceSourceInfo, error) {
	prices := r.proxy.requestBillingPrices(&RequestLogContext{TokenInfo: info})
	if policy != nil {
		resolution, err := r.proxy.modelManager.ResolveOrganizationModelScoped(policy, model, visibility)
		if err != nil {
			WriteErrorNotFound(w, "Model "+model+" not found")
			return nil, priceSourceInfo{}, err
		}
		if !r.proxy.IsOrganizationModelAllowedForToken(info, policy, model) {
			WriteErrorForbidden(w, "Model not allowed")
			return nil, priceSourceInfo{}, errors.New("video model not allowed")
		}
		// Same price-source decision admitOrganizationModel applies for
		// text/vision requests, so a custom-priced organization's video jobs
		// are covered by shadow comparison and the DB source during
		// canary/full too, not just its chat traffic.
		effectivePrice, source := r.proxy.effectiveOrganizationPrice(ctx, policy, keyHashForPricing(info), resolution.PriceModelID, resolution.ModelPrice)
		return prices.Apply(resolution.PriceModelID, effectivePrice), source, nil
	}
	if !r.proxy.modelManager.IsClientModelIDRoutable(model) {
		WriteErrorNotFound(w, "Model "+model+" not found")
		return nil, priceSourceInfo{Source: priceSourceFile}, errors.New("video model not found")
	}
	if !r.proxy.IsModelAllowedForToken(info, model) {
		WriteErrorForbidden(w, "Model not allowed")
		return nil, priceSourceInfo{Source: priceSourceFile}, errors.New("video model not allowed")
	}
	_, price := prices.Lookup(model)
	return price, priceSourceInfo{Source: priceSourceFile}, nil
}

// isRepeat reports a create whose Idempotency-Key already has a job. It
// returns that job instead of creating one, so it does not count against RPM.
func (r *VideoPrincipalResolver) isRepeat(req *http.Request, org string) bool {
	idem := strings.TrimSpace(req.Header.Get("Idempotency-Key"))
	if r.keys == nil || idem == "" {
		return false
	}
	exists, err := r.keys.HasIdempotencyKey(req.Context(), org, idem)
	return err == nil && exists
}

// videoRateLimited records one request against every RPM limit of the key and
// reports whether one is exceeded. A video job uses no tokens, so TPM limits
// do not apply to it.
func (p *Proxy) videoRateLimited(ctx context.Context, info *dbmodels.TokenInfo) bool {
	if !p.keyRateLimitsEnabled || p.keyRateLimiter == nil {
		return false
	}
	for _, level := range budgetLevels(info) {
		if level.rpm == nil {
			continue
		}
		// Register as the request path does: the limiter config is shared.
		p.keyRateLimiter.AddCredentialWithTPM(level.entity, int(*level.rpm), limitOrUnlimited(level.tpm))
		if !p.keyRateLimiter.AllowCtx(ctx, level.entity) {
			return true
		}
	}
	return false
}

// VideoTokenLoader reads a token's limits and committed spend inside a
// transaction.
type VideoTokenLoader interface {
	LoadTokenInfo(context.Context, auth.TokenQuerier, string) (*dbmodels.TokenInfo, error)
}

// VideoTxBeginner starts the transaction a video budget hold is taken in.
type VideoTxBeginner interface {
	BeginTx(context.Context, pgx.TxOptions) (pgx.Tx, error)
}

// VideoBilling holds a job's quoted amount against every budget of its key
// from admission until the job ends. A hold is a job that is not terminal and
// has a reservation_id; settling turns it into spend before the job completes.
type VideoBilling struct {
	committer litellmdb.SpendCommitter
	db        VideoTxBeginner
	tokens    VideoTokenLoader
}

func NewVideoBilling(committer litellmdb.SpendCommitter, db VideoTxBeginner, tokens VideoTokenLoader) *VideoBilling {
	return &VideoBilling{committer: committer, db: db, tokens: tokens}
}

// videoHoldsQuery sums the amounts other jobs hold, per budget level of the
// key. User-level holds leave out the jobs an organization pays for, by the
// payer recorded at admission; a job admitted before the payer was recorded
// has none and is counted, an overcount. They include the user's team jobs,
// which only overcounts while personal_organization_id is unset. An empty
// user, team or organization is NULL, so it matches no other job.
const videoHoldsQuery = `
SELECT
  COALESCE(SUM(amount) FILTER (WHERE principal->>'api_key_hash' = $2), 0)::float8,
  COALESCE(SUM(amount) FILTER (WHERE principal->>'user_id' = $3
    AND principal->>'payer' IS DISTINCT FROM 'organization'), 0)::float8,
  COALESCE(SUM(amount) FILTER (WHERE principal->>'team_id' = $4), 0)::float8,
  COALESCE(SUM(amount) FILTER (WHERE organization_id = $5), 0)::float8,
  COALESCE(SUM(amount) FILTER (WHERE principal->>'team_id' = $4 AND principal->>'user_id' = $3), 0)::float8,
  COALESCE(SUM(amount) FILTER (WHERE organization_id = $5 AND principal->>'user_id' = $3), 0)::float8
FROM (
  SELECT organization_id, principal, NULLIF(quoted_amount, '')::numeric AS amount
  FROM air_video_jobs
  WHERE reservation_id <> '' AND id <> $1
    AND state NOT IN ('completed','failed','cancelled','submission_unknown')
    AND (principal->>'api_key_hash' = $2 OR principal->>'user_id' = NULLIF($3, '')
      OR principal->>'team_id' = NULLIF($4, '') OR organization_id = NULLIF($5, ''))
) held`

// Reserve takes the hold. Under per-entity advisory locks it reads the holds
// of other jobs first and the committed spend second, both READ COMMITTED: a
// job that settles in between is then counted twice, never missed, because
// settling commits its spend before the job leaves the held states.
func (b *VideoBilling) Reserve(ctx context.Context, job *video.Job, _ string) (video.Reservation, error) {
	if job == nil || b == nil || b.db == nil || b.tokens == nil {
		return video.Reservation{}, video.ErrInvalid
	}
	amount, err := strconv.ParseFloat(job.QuotedAmount, 64)
	if err != nil || amount < 0 {
		return video.Reservation{}, video.ErrInvalid
	}
	reservation := video.Reservation{ID: job.ID, Handle: job.ID, Amount: job.QuotedAmount, Currency: job.Currency}

	tx, err := b.db.BeginTx(ctx, pgx.TxOptions{IsoLevel: pgx.ReadCommitted})
	if err != nil {
		return video.Reservation{}, err
	}
	defer func() { _ = tx.Rollback(context.Background()) }()

	var held string
	err = tx.QueryRow(ctx, `SELECT reservation_id FROM air_video_jobs WHERE id=$1 AND state='reserving' FOR UPDATE`, job.ID).Scan(&held)
	if errors.Is(err, pgx.ErrNoRows) {
		return video.Reservation{}, video.ErrStateChanged
	}
	if err != nil {
		return video.Reservation{}, err
	}
	if held != "" {
		return reservation, nil
	}

	p := job.Principal
	for _, entity := range videoHoldEntities(p) {
		if _, err = tx.Exec(ctx, `SELECT pg_advisory_xact_lock(hashtextextended($1, 0))`, "air_video_hold:"+entity); err != nil {
			return video.Reservation{}, err
		}
	}
	var holds videoHolds
	err = tx.QueryRow(ctx, videoHoldsQuery, job.ID, p.APIKeyHash, p.UserID, p.TeamID, p.OrganizationID).Scan(
		&holds.key, &holds.user, &holds.team, &holds.org, &holds.teamMember, &holds.orgMember)
	if err != nil {
		return video.Reservation{}, err
	}
	info, err := b.tokens.LoadTokenInfo(ctx, tx, p.APIKeyHash)
	if errors.Is(err, dbmodels.ErrTokenNotFound) {
		return video.Reservation{}, video.ErrQuota
	}
	if err != nil {
		return video.Reservation{}, err
	}
	// Locks, holds and limits must name the job's team, user, organization and
	// payer. A key moved since the job was created is refused, not checked
	// against another team's budget, and so is one whose payer changed: Settle
	// charges the payer recorded at admission.
	org := info.DirectOrganizationID
	if org == "" {
		org = info.TeamOrganizationID
	}
	if info.TeamID != p.TeamID || info.UserID != p.UserID || org != p.OrganizationID || string(info.Payer) != p.Payer {
		return video.Reservation{}, video.ErrQuota
	}
	info.OrganizationID = p.OrganizationID
	if info.Validate("") != nil || videoBudgetExceeded(budgetLevels(info), holds, amount) {
		return video.Reservation{}, video.ErrQuota
	}

	if _, err = tx.Exec(ctx, `UPDATE air_video_jobs SET reservation_id=$1,updated_at=now() WHERE id=$1`, job.ID); err != nil {
		return video.Reservation{}, err
	}
	if err = tx.Commit(ctx); err != nil {
		return video.Reservation{}, err
	}
	return reservation, nil
}

// videoHoldEntities are the lock names of every budget a job of p can hold
// against, in a fixed order so concurrent reservations cannot deadlock.
func videoHoldEntities(p video.Principal) []string {
	entities := []string{"key:" + p.APIKeyHash}
	if p.UserID != "" {
		entities = append(entities, "user:"+p.UserID)
	}
	if p.TeamID != "" {
		entities = append(entities, "team:"+p.TeamID)
		if p.UserID != "" {
			entities = append(entities, "teammember:"+p.TeamID+":"+p.UserID)
		}
	}
	if p.OrganizationID != "" {
		entities = append(entities, "org:"+p.OrganizationID)
		if p.UserID != "" {
			entities = append(entities, "orgmember:"+p.OrganizationID+":"+p.UserID)
		}
	}
	slices.Sort(entities)
	return entities
}

type videoHolds struct{ key, user, team, org, teamMember, orgMember float64 }

func (h videoHolds) of(level dbmodels.BudgetLevel) float64 {
	switch level {
	case dbmodels.BudgetLevelKey:
		return h.key
	case dbmodels.BudgetLevelUser:
		return h.user
	case dbmodels.BudgetLevelTeam:
		return h.team
	case dbmodels.BudgetLevelOrganization:
		return h.org
	case dbmodels.BudgetLevelTeamMember:
		return h.teamMember
	case dbmodels.BudgetLevelOrganizationMember:
		return h.orgMember
	}
	return 0
}

// videoBudgetExceeded applies the reservation rule of the request path: the
// spend, the other holds and this job may reach the budget but not pass it.
// Key budget windows count every hold of the key, which only overcounts.
func videoBudgetExceeded(levels []budgetLevel, holds videoHolds, amount float64) bool {
	for _, level := range levels {
		if level.maxBudget != nil && level.dbSpend+holds.of(level.level)+amount > *level.maxBudget {
			return true
		}
	}
	return false
}

func (b *VideoBilling) Settle(ctx context.Context, job *video.Job, _ string) error {
	return b.commitSpend(ctx, job, true, "success", nil)
}

// Release logs the failed job with zero spend. A job SettleUnfinished already
// logged keeps that row: CommitSpend writes one row per job.
func (b *VideoBilling) Release(ctx context.Context, job *video.Job, _ string) error {
	return b.SettleUnfinished(ctx, job, "")
}

// SettleUnfinished logs a job that ends without a result, for its ErrorCode
// and ErrorMessage. With a providerCost the client is charged the quoted
// amount, and the provider's charge is in provider_reported_cost.
func (b *VideoBilling) SettleUnfinished(ctx context.Context, job *video.Job, providerCost string) error {
	if job == nil {
		return video.ErrInvalid
	}
	status, message := videoError(job)
	extra := map[string]any{}
	addErrorInformation(extra, message, status, mapHTTPStatusToErrorClass(status))
	if providerCost != "" {
		cost, err := strconv.ParseFloat(providerCost, 64)
		if err != nil || cost < 0 {
			return video.ErrInvalid
		}
		extra["provider_reported_cost"] = cost
	}
	return b.commitSpend(ctx, job, providerCost != "", "failure", extra)
}

// videoError is the HTTP status and message a text request would log for the
// same failure: a video job fails in the background and has no status of its
// own. The provider's text is never logged, only the router's own wording. The
// upper-case codes are Runway's failureCode.
func videoError(job *video.Job) (int, string) {
	status, body := http.StatusBadGateway, ""
	switch code := job.ErrorCode; {
	case code == "cancelled":
		return StatusClientClosedRequest, "Cancelled by the client"
	case code == "insufficient_quota":
		return http.StatusPaymentRequired, "Budget exceeded"
	case code == "internal_error":
		return http.StatusInternalServerError, job.ErrorMessage
	case code == "submission_unknown":
		return http.StatusBadGateway, job.ErrorMessage
	case strings.Contains(code, "SAFETY."):
		status, body = http.StatusBadRequest, `{"error":{"code":"content_policy_violation"}}`
	case code == "ASSET.INVALID":
		status, body = http.StatusBadRequest, `{"error":{"message":"Invalid image data"}}`
	case code == "THIRD_PARTY.UNAVAILABLE":
		status = http.StatusServiceUnavailable
	}
	return status, classifiedErrorMessage(status, []byte(body))
}

func (b *VideoBilling) commitSpend(ctx context.Context, job *video.Job, charge bool, status string, extra map[string]any) error {
	if job == nil || b == nil || b.committer == nil {
		return video.ErrInvalid
	}
	var spend float64
	if charge {
		var err error
		if spend, err = strconv.ParseFloat(job.QuotedAmount, 64); err != nil || spend < 0 {
			return video.ErrInvalid
		}
	}
	fields := map[string]any{
		"air_event_id":                       job.ID,
		"requested_model":                    job.Request.Model,
		"video_duration_seconds":             job.Request.DurationSeconds,
		"output_cost_per_video_second":       job.Principal.RatePerSecond,
		"organization_price_profile_id":      job.Principal.PriceProfileID,
		"organization_price_profile_sha256":  job.Principal.PriceProfileSHA256,
		"organization_price_source":          job.Principal.PriceSource,
		"organization_price_profile_version": job.Principal.PriceProfileVersion,
		"margin_percent":                     job.Principal.MarginPercent,
		"margin_fixed_amount":                job.Principal.MarginFixedAmount,
	}
	maps.Copy(fields, extra)
	metadata, err := json.Marshal(fields)
	if err != nil {
		return err
	}
	end := time.Now().UTC()
	// The payer is the one recorded at admission. A job admitted before it was
	// recorded has none and settles once by the old rules, as with
	// personal_organization_id unset.
	_, err = b.committer.CommitSpend(ctx, &dbmodels.SpendLogEntry{
		RequestID:         job.ID,
		AirEventID:        job.ID,
		StartTime:         job.CreatedAt,
		EndTime:           end,
		RequestDurationMS: int(end.Sub(job.CreatedAt).Milliseconds()),
		CallType:          "avideo_generation",
		APIBase:           "/v1/videos",
		Model:             job.Request.Model,
		ModelID:           videoProvider + ":" + job.Request.Model,
		ModelGroup:        job.Request.Model,
		CustomLLMProvider: videoProvider,
		Metadata:          string(metadata),
		Spend:             spend,
		APIKey:            job.Principal.APIKeyHash,
		UserID:            job.Principal.UserID,
		TeamID:            job.Principal.TeamID,
		BillingTeamID:     job.Principal.BillingTeamID,
		OrganizationID:    job.Principal.OrganizationID,
		Payer:             dbmodels.Payer(job.Principal.Payer),
		Status:            status,
	})
	return err
}
