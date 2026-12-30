package video

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math/big"
	"strings"
	"time"

	"github.com/google/uuid"
)

type ServiceConfig struct {
	Store     Store
	Objects   ObjectStore
	Billing   Billing
	Provider  Provider          // asked on cancel whether generation has started; nil leaves that to the worker
	Models    map[string]string // public model name -> provider model
	UploadTTL time.Duration
	Now       func() time.Time
}

type Service struct {
	store     Store
	objects   ObjectStore
	billing   Billing
	provider  Provider
	models    map[string]string
	uploadTTL time.Duration
	now       func() time.Time
}

func NewService(cfg ServiceConfig) (*Service, error) {
	if cfg.Store == nil || cfg.Objects == nil || cfg.Billing == nil {
		return nil, ErrInvalid
	}
	if len(cfg.Models) == 0 {
		cfg.Models = defaultModels
	}
	if cfg.UploadTTL <= 0 {
		cfg.UploadTTL = 15 * time.Minute
	}
	if cfg.Now == nil {
		cfg.Now = time.Now
	}
	return &Service{store: cfg.Store, objects: cfg.Objects, billing: cfg.Billing, provider: cfg.Provider, models: cfg.Models, uploadTTL: cfg.UploadTTL, now: cfg.Now}, nil
}

func (s *Service) Create(ctx context.Context, p Principal, idem string, request CreateRequest) (*Job, bool, error) {
	req, err := request.normalized(s.models)
	if err != nil {
		return nil, false, err
	}
	if err = validCreatePrincipal(p); err != nil {
		return nil, false, err
	}
	if idem == "" {
		idem = "auto-" + uuid.NewString()
	}
	raw, err := json.Marshal(req)
	if err != nil {
		return nil, false, err
	}
	sum := sha256.Sum256(raw)
	hash := hex.EncodeToString(sum[:])
	if strings.HasPrefix(req.InputImageID, "upl_") {
		upload, getErr := s.store.GetUpload(ctx, p.Scope(), req.InputImageID)
		if getErr != nil || upload.State != "completed" || upload.Purpose != "video_input_image" {
			return nil, false, ErrInvalid
		}
	}
	job, duplicate, err := s.store.CreateJob(ctx, p, idem, req, hash)
	if err != nil {
		return nil, false, err
	}
	amount := job.QuotedAmount
	reservation := Reservation{Amount: amount, Currency: p.Currency}
	if duplicate {
		return job, true, nil
	}
	reservation, err = s.billing.Reserve(ctx, job, job.ID+":reserve")
	if errors.Is(err, ErrQuota) {
		if _, rejectErr := s.store.RejectJob(ctx, job, "insufficient_quota", "usage reservation failed"); rejectErr == nil {
			return nil, false, ErrQuota
		}
		// The refusal is not saved and the worker may still hold the budget
		// later, so the client keeps the job rather than a 402 without its ID.
		err = ErrStateChanged
	}
	if errors.Is(err, ErrStateChanged) {
		// Report the job's current state: a concurrent cancel may have moved it on.
		if current, getErr := s.store.GetJob(ctx, p.Scope(), job.ID); getErr == nil {
			if current.ErrorCode == "insufficient_quota" {
				// The refusal was saved, though its confirmation was lost.
				return nil, false, ErrQuota
			}
			return current, false, nil
		}
	}
	if err != nil {
		// The job stays in reserving and the worker retries the hold before
		// submitting, so the client keeps the job it would otherwise lose.
		return job, false, nil
	}
	if reservation.Amount == "" {
		reservation.Amount = amount
	}
	if reservation.Currency == "" {
		reservation.Currency = p.Currency
	}
	activated, err := s.store.ActivateJob(ctx, job, reservation)
	if err == nil {
		return activated, false, nil
	}
	if errors.Is(err, ErrStateChanged) {
		current, getErr := s.store.GetJob(ctx, p.Scope(), job.ID)
		if getErr == nil && current.RequestHash == hash {
			return current, true, nil
		}
	}
	// The hold is committed and the worker activates the job, so the client
	// keeps it instead of retrying into a second charged job.
	return job, false, nil
}

func (s *Service) Get(ctx context.Context, org, id string) (*Job, error) {
	return s.store.GetJob(ctx, org, id)
}

// Cancel refuses a job the provider has taken out of its queue: it keeps the
// credits of a generation cancelled while running. The worker checks again
// before cancelling, since the task may start after this check.
func (s *Service) Cancel(ctx context.Context, org, id string) (*Job, error) {
	job, err := s.store.GetJob(ctx, org, id)
	if err != nil {
		return nil, err
	}
	switch job.State {
	case StateCompleted:
		return nil, ErrCompleted
	case StateStoring, StateSettling:
		return nil, ErrGenerating
	case StateSubmitted, StateProcessing:
		if s.provider == nil {
			break
		}
		task, err := s.provider.Poll(ctx, job.ProviderJobID)
		switch {
		case errors.Is(err, ErrNotFound): // nothing is left to generate
		case err != nil:
			return nil, fmt.Errorf("%w: %v", ErrProviderUnavailable, err)
		case task.Status != StatusQueued:
			return nil, ErrGenerating
		}
	}
	return s.store.RequestCancel(ctx, org, id)
}
func (s *Service) Content(ctx context.Context, org, id string) (*Object, error) {
	j, err := s.store.GetJob(ctx, org, id)
	if err != nil {
		return nil, err
	}
	if j.State != StateCompleted {
		return nil, ErrNotReady
	}
	return s.objects.OpenResult(ctx, j)
}
func (s *Service) CreateUpload(ctx context.Context, org string, r UploadRequest) (*Upload, error) {
	if err := r.validate(); err != nil {
		return nil, err
	}
	return s.store.CreateUpload(ctx, org, r, s.now().UTC(), s.uploadTTL)
}
func (s *Service) PutUpload(ctx context.Context, org, id, contentType string, body io.Reader) error {
	u, err := s.store.GetUpload(ctx, org, id)
	if err != nil {
		return err
	}
	if u.State == "completed" {
		return nil
	}
	if u.State != "created" || !u.ExpiresAt.After(s.now()) {
		return ErrNotFound
	}
	return s.objects.PutUpload(ctx, u, contentType, body)
}
func (s *Service) CompleteUpload(ctx context.Context, org, id string) (*Upload, error) {
	u, err := s.store.GetUpload(ctx, org, id)
	if err != nil {
		return nil, err
	}
	if u.State == "completed" {
		return u, nil
	}
	if !u.ExpiresAt.After(s.now()) {
		return nil, ErrNotFound
	}
	if err = s.objects.VerifyUpload(ctx, u); err != nil {
		return nil, err
	}
	return s.store.CompleteUpload(ctx, org, id)
}

func validCreatePrincipal(p Principal) error {
	if strings.TrimSpace(p.Scope()) == "" || strings.TrimSpace(p.RatePerSecond) == "" || strings.TrimSpace(p.Currency) == "" {
		return ErrAuthentication
	}
	// An organization is priced from its tariff profile; a key without one from model_prices_link.
	if p.OrganizationID != "" && (strings.TrimSpace(p.PriceProfileID) == "" || strings.TrimSpace(p.PriceProfileSHA256) == "") {
		return ErrAuthentication
	}
	_, err := quote(p, 1)
	return err
}

// quote is rate × seconds × (1 + margin percent) + margin fixed amount, exact
// to the decimal places its parts need.
func quote(p Principal, seconds int) (string, error) {
	amount, ok := new(big.Rat).SetString(strings.TrimSpace(p.RatePerSecond))
	if !ok || amount.Sign() < 0 {
		return "", ErrInvalid
	}
	amount.Mul(amount, big.NewRat(int64(seconds), 1))
	places := decimalPlaces(p.RatePerSecond)
	if p.MarginPercent != "" {
		percent, ok := new(big.Rat).SetString(p.MarginPercent)
		if !ok {
			return "", ErrInvalid
		}
		amount.Mul(amount, percent.Add(percent, big.NewRat(1, 1)))
		places += decimalPlaces(p.MarginPercent)
	}
	if p.MarginFixedAmount != "" {
		fixed, ok := new(big.Rat).SetString(p.MarginFixedAmount)
		if !ok {
			return "", ErrInvalid
		}
		amount.Add(amount, fixed)
		places = max(places, decimalPlaces(p.MarginFixedAmount))
	}
	if amount.Sign() < 0 {
		return "", ErrInvalid
	}
	return amount.FloatString(places), nil
}
func decimalPlaces(v string) int {
	if i := strings.IndexByte(v, '.'); i >= 0 {
		return len(strings.TrimRight(v[i+1:], "0"))
	}
	return 0
}
