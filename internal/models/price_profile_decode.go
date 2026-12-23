package models

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
)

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

	prices := make(map[string]*ModelPrice, len(raw))
	for modelID, row := range raw {
		price, err := decodeStrictPriceRow(label, modelID, row)
		if err != nil {
			return nil, "", err
		}
		prices[modelID] = price
	}
	if err := validateStrictPriceReferences(label, prices); err != nil {
		return nil, "", err
	}

	sum := sha256.Sum256(data)
	return prices, hex.EncodeToString(sum[:]), nil
}
