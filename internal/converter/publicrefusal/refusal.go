// Package publicrefusal exposes classifier decisions without forwarding
// provider-controlled prose or private extension fields to the client.
package publicrefusal

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
)

// Unknown explains a refusal that carries no category at all (a null category).
const Unknown = "The model declined this request; no public reason was provided."

// Unrecognized explains a refusal whose category this package does not publish.
// It differs from Unknown so that a router behind another AIR can still tell a
// null category (which Anthropic does not bill before output) from one it
// cannot name (which may be billed).
const Unrecognized = "The model declined this request for a reason this router does not publish."

// UnrecognizedCategory stands for any unpublished category once it has crossed
// an AIR adapter; the provider's own value is never forwarded.
const UnrecognizedCategory = "unrecognized"

// categories are the published ones, in the order CategoryFromMessage tries them.
var categories = []string{"reasoning_extraction", "frontier_llm", "cyber", "bio", "general_harms", "cryptanalysis"}

// Explanation is intentionally an allowlist, not a scrubber for arbitrary text.
// A provider can echo credentials, URLs or customer input in explanation or even
// category. Only a recognized category determines the public explanation.
func Explanation(category string) string {
	switch category {
	case "reasoning_extraction":
		return "The safety classifier identified a request to reproduce internal reasoning."
	case "frontier_llm":
		return "The safety classifier identified a request related to developing competing AI models."
	case "cyber":
		return "The safety classifier identified a potential cybersecurity harm."
	case "bio":
		return "The safety classifier identified a potential biological harm."
	case "general_harms":
		return "The safety classifier identified a potential usage-policy violation."
	case "cryptanalysis":
		return "The safety classifier identified a request related to breaking widely used cryptography."
	case "":
		return Unknown
	default:
		return Unrecognized
	}
}

// published reports whether category is one this package names to clients.
func published(category string) bool {
	explanation := Explanation(category)
	return explanation != Unknown && explanation != Unrecognized
}

func Message(category string) string {
	message := Explanation(category)
	if published(category) {
		message += " (category: " + category + ")"
	}
	return message
}

// CategoryFromMessage restores the public category across AIR's Chat adapter.
// Unknown text and unknown categories never become native refusal details.
func CategoryFromMessage(message string) string {
	for _, category := range categories {
		if message == Message(category) {
			return category
		}
	}
	if message == Unrecognized {
		return UnrecognizedCategory
	}
	return ""
}

// CategoryFromDetails is the category public refusal details stand for:
// UnrecognizedCategory when they carry no category but the Unrecognized
// explanation, which only Details writes.
func CategoryFromDetails(category, explanation string) string {
	if category == "" && explanation == Unrecognized {
		return UnrecognizedCategory
	}
	return category
}

func Details(category string) map[string]any {
	var publicCategory any
	if published(category) {
		publicCategory = category
	}
	return map[string]any{"type": "refusal", "category": publicCategory, "explanation": Explanation(category)}
}

// SanitizeEnvelope only visits protocol envelopes, never model text, tool
// arguments, thinking blocks or arbitrary user-defined objects.
func SanitizeEnvelope(obj map[string]any) bool {
	changed := false
	if reason, _ := obj["stop_reason"].(string); reason == "refusal" {
		details, _ := obj["stop_details"].(map[string]any)
		category, _ := details["category"].(string)
		explanation, _ := details["explanation"].(string)
		// Already-public details stay as they are: an Unrecognized refusal must
		// not turn into a null one on the next AIR.
		public := Details(CategoryFromDetails(category, explanation))
		if len(details) != len(public) || details["type"] != public["type"] ||
			details["category"] != public["category"] || details["explanation"] != public["explanation"] {
			obj["stop_details"] = public
			changed = true
		}
	} else if _, present := obj["stop_details"]; present && obj["stop_details"] != nil {
		// Details are defined only for refusal; never expose misplaced extensions.
		obj["stop_details"] = nil
		changed = true
	}
	for _, key := range []string{"message", "delta"} {
		if child, ok := obj[key].(map[string]any); ok && SanitizeEnvelope(child) {
			changed = true
		}
	}
	return changed
}

func SanitizeJSON(body []byte) ([]byte, bool, error) {
	var obj map[string]any
	decoder := json.NewDecoder(bytes.NewReader(body))
	decoder.UseNumber()
	if err := decoder.Decode(&obj); err != nil {
		return nil, false, err
	}
	// Reject a valid object followed by garbage; never pass the suffix through.
	var extra any
	if err := decoder.Decode(&extra); err != io.EOF {
		return nil, false, errors.New("invalid refusal response JSON")
	}
	if !SanitizeEnvelope(obj) {
		return body, false, nil
	}
	clean, err := json.Marshal(obj)
	return clean, true, err
}
