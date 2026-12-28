package models

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"log/slog"
	"strings"
)

// decodedProfileRow keeps a decoded row together with the JSON key it was
// written under, so reference validation can iterate each row exactly once
// after the lookup map has been normalized into raw and normalized keys.
type decodedProfileRow struct {
	modelID string
	price   *ModelPrice
}

// DecodeStrictPriceProfile decodes a price-profile payload with the same
// strict rules an organization tariff file is held to: duplicate JSON keys,
// unknown fields, trailing data and a dangling image_generation_tool_model
// reference are all rejected. It is the one decoder shared by org-tariff
// files (loadStrictOrganizationPriceProfile) and air_price_profile rows read
// from the LiteLLM database, so a given payload prices the same way no
// matter where the router reads it from.
//
// label names the payload's kind in error messages (e.g. "organization
// tariff" for a file, "price profile" for a database row) -- the decoder
// itself is shared, but an error naming the wrong kind of source would
// mislead whoever reads it while diagnosing a sync failure.
//
// The returned hex string is the SHA-256 of data, for callers that store a
// digest alongside the payload and need to detect one that no longer
// matches it.
func DecodeStrictPriceProfile(data []byte, label string) (map[string]*ModelPrice, string, error) {
	if err := rejectDuplicateJSONKeys(data); err != nil {
		return nil, "", err
	}

	var raw map[string]json.RawMessage
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&raw); err != nil {
		return nil, "", fmt.Errorf("failed to parse %s JSON: %w", label, err)
	}
	if err := ensureJSONEOF(label, decoder); err != nil {
		return nil, "", err
	}

	decoded := make(map[string]*ModelPrice, len(raw))
	rows := make([]decodedProfileRow, 0, len(raw))
	for modelID, row := range raw {
		price, err := decodeStrictPriceRow(label, modelID, row)
		if err != nil {
			return nil, "", err
		}
		price.sourceRow = strings.ToLower(strings.TrimSpace(modelID))
		decoded[modelID] = price
		rows = append(rows, decodedProfileRow{modelID: modelID, price: price})
	}
	// Normalize the lookup map exactly like loadPriceDocument does for the
	// default price list: keep the folded raw key and add the provider-
	// prefix-stripped key, so a profile keyed by a differently cased or
	// provider-prefixed name matches the same requests the global registry
	// would match.
	prices := normalizeProfilePriceKeys(decoded)
	if err := validateStrictPriceReferences(label, prices, rows); err != nil {
		return nil, "", err
	}

	sum := sha256.Sum256(data)
	return prices, hex.EncodeToString(sum[:]), nil
}

// normalizeProfilePriceKeys builds the lookup map for a decoded price profile
// with the same two-key layout as price_loader.go's normalizeModelPrices:
// every row is stored under its folded raw key and under NormalizeModelName.
// When two prefixed rows collapse onto the same normalized key, the bare model
// name (no "/") wins regardless of map iteration order, matching the global
// loader's collision rule.
//
// The collision is logged the same way the global loader logs it, so an
// operator who priced one model under both "glm-5.3-flash" and
// "z-ai/glm-5.3-flash" and silently got the bare row's price can find out
// from the router log which key won.
func normalizeProfilePriceKeys(prices map[string]*ModelPrice) map[string]*ModelPrice {
	normalizedPrices := make(map[string]*ModelPrice, len(prices)*2)
	normalizedSources := make(map[string]string, len(prices))
	for modelID, price := range prices {
		if price == nil {
			continue
		}
		normalized := NormalizeModelName(modelID)
		raw := strings.ToLower(strings.TrimSpace(modelID))
		if raw != normalized {
			normalizedPrices[raw] = price
		}
		if existing, exists := normalizedSources[normalized]; exists {
			existingIsBare := !strings.Contains(existing, "/")
			newIsBare := !strings.Contains(modelID, "/")
			if existingIsBare && !newIsBare {
				// The bare row owns the shared normalized key; the
				// prefixed row's own raw key was already stored above,
				// so it is not lost.
				continue
			}
			slog.Warn("normalized model name collision: entry will be overwritten",
				"normalized_name", normalized,
				"existing_entry", existing,
				"new_entry", modelID,
			)
		}
		normalizedSources[normalized] = modelID
		normalizedPrices[normalized] = price
	}
	return normalizedPrices
}
