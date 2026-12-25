// Package thoughtsig recognizes the Gemini thought signatures a client sends
// back with a conversation and remembers which credential issued them.
//
// Gemini 3 and 4 attach a thought signature to every function call (and, on
// models with prefix-bound signatures, to answer text) and require the same
// platform to verify it on the next turn: a signature issued by Vertex AI is
// refused by the Gemini API and the other way round ("Invalid thought
// signature" / "Corrupted thought signature", HTTP 400). A signature is only
// valid on the credential that minted it, so the router has to route a turn
// carrying one back to its issuer instead of the best-priority credential.
package thoughtsig

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"strings"

	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"github.com/mixaill76/auto_ai_router/internal/jsonscan"
)

// Signature is one thought signature found in a request body.
type Signature struct {
	// Value is the signature exactly as the provider issued it (the bytes the
	// client echoed back), used to look up its issuer.
	Value []byte
}

// Key is the stable identity of a signature: its SHA-256 in hex. Signatures
// are long opaque byte strings; the store keys on the hash so its key length
// and charset do not depend on what a client sends.
func Key(signature []byte) string {
	sum := sha256.Sum256(signature)
	return hex.EncodeToString(sum[:])
}

// Latest returns the last thought signature carried by a Chat Completions or
// Responses request body, or nil when the body carries none. A body that
// cannot be scanned falls back to a decoded walk, so a signature is never
// missed because of an unusual shape.
//
// Signatures are recognized where the converters put them:
//   - a tool call id or call_id after converterutil.ThoughtSignatureSeparator
//     (the id suffix the router appends, and LiteLLM's own);
//   - provider_specific_fields.thought_signature / .thought_signatures
//     (Chat: on a tool call or on an assistant message's signed text);
//   - thought_signature on an output_text content part (Responses).
//
// A signature is also recognized in its Google wire spelling (thoughtSignature
// / thoughtSignatures), and the id suffix is seen on any string whose name is
// "id" or "call_id" (the two fields the converters embed it into).
func Latest(body []byte) *Signature {
	if len(body) == 0 || !mayCarrySignature(body) {
		return nil
	}
	if sig, ok := latestFromScan(body); ok {
		return sig
	}
	return latestFromDecoded(body)
}

// mayCarrySignature is the cheap pre-check that keeps the scan off ordinary
// requests: a body that spells neither the id separator nor a signature member
// in any recognized spelling carries no signature. A body with a backslash may
// spell them with JSON escapes (\u005f for "_", \u002f ...), so such a body
// always goes on to the scanner, which decodes names and values.
func mayCarrySignature(body []byte) bool {
	if bytes.IndexByte(body, '\\') >= 0 {
		return true
	}
	for _, marker := range [...]string{
		converterutil.ThoughtSignatureSeparator,
		"thought_signature",
		"thoughtSignature",
	} {
		if bytes.Contains(body, []byte(marker)) {
			return true
		}
	}
	return false
}

// latestFromScan walks the document with the jsonscan syntax scanner, in
// document order, without decoding any value it does not need. ok is false
// when the scanner cannot promise the answer a decode would give; the caller
// then decodes instead.
func latestFromScan(body []byte) (*Signature, bool) {
	var latest *Signature
	match := func(name string) bool {
		return isIDKey(name) || isSignatureKey(name)
	}
	members, ok := jsonscan.FindKeyValues(body, match)
	if !ok {
		return nil, false
	}
	for _, member := range members {
		var sig *Signature
		switch {
		case isIDKey(member.Name):
			if id, isString := jsonscan.String(member.Value); isString {
				if raw := IDSignature(id); len(raw) > 0 {
					sig = &Signature{Value: raw}
				}
			}
		default:
			sig = signatureFromValue(member.Value)
		}
		if sig != nil {
			latest = sig
		}
	}
	return latest, true
}

// isIDKey lists the fields the converters embed a signature into: a Chat tool
// call's id, its result's tool_call_id, and a Responses call_id (replayed on
// the call and on its output).
func isIDKey(name string) bool {
	switch name {
	case "id", "call_id", "tool_call_id":
		return true
	}
	return false
}

// isSignatureKey lists the object member names that carry a thought signature.
// Both spellings the converters use (snake_case) and the camelCase Google uses
// in its own wire format are recognized.
func isSignatureKey(name string) bool {
	switch name {
	case "thought_signature", "thought_signatures", "thoughtSignature", "thoughtSignatures":
		return true
	}
	return false
}

// signatureFromValue extracts the signature bytes from the value of a
// signature-carrying member: a base64 string (thought_signature), an array of
// base64 strings (thought_signatures), or an array of {signature} objects
// (the Chat signed-text shape, whose signature is a base64 string).
func signatureFromValue(raw []byte) *Signature {
	raw = trimSpace(raw)
	if len(raw) == 0 {
		return nil
	}
	if raw[0] == '"' {
		value, ok := jsonscan.String(raw)
		if !ok {
			return nil
		}
		return signatureFromEncoded(value)
	}
	if raw[0] != '[' {
		return nil
	}
	elements, ok := jsonscan.ScanArray(raw)
	if !ok {
		return nil
	}
	var latest *Signature
	for _, element := range elements {
		element = trimSpace(element)
		switch {
		case len(element) > 0 && element[0] == '"':
			if value, ok := jsonscan.String(element); ok {
				if sig := signatureFromEncoded(value); sig != nil {
					latest = sig
				}
			}
		case len(element) > 0 && element[0] == '{':
			if sig := signatureFromObject(element); sig != nil {
				latest = sig
			}
		}
	}
	return latest
}

// signatureFromObject reads the "signature" member of a signed-text entry
// ({"start":..,"end":..,"signature":"<base64>"}).
func signatureFromObject(raw []byte) *Signature {
	top, ok := jsonscan.ScanTop(raw)
	if !ok {
		return nil
	}
	value, ok := top.Raw("signature")
	if !ok {
		return nil
	}
	encoded, ok := jsonscan.String(trimSpace(value))
	if !ok {
		return nil
	}
	return signatureFromEncoded(encoded)
}

// signatureFromEncoded turns an encoded signature (base64, any alphabet) into
// a Signature, or nil when it is not a decodable non-empty signature.
func signatureFromEncoded(encoded string) *Signature {
	if encoded == "" || encoded == string(converterutil.SkipThoughtSignatureValidator) {
		return nil
	}
	decoded := converterutil.DecodeBase64(encoded)
	if len(decoded) == 0 {
		return nil
	}
	return &Signature{Value: decoded}
}

// latestFromDecoded is the fallback for a body the scanner rejected: it
// decodes into a generic tree and searches it. Map iteration order is random,
// so signatures from different branches cannot be ordered here; the last one
// visited in a slice, or the only one, wins. The scanner path handles every
// well-formed body, so this is a safety net rather than the normal path.
func latestFromDecoded(body []byte) *Signature {
	var doc any
	if err := json.Unmarshal(body, &doc); err != nil {
		return nil
	}
	var latest *Signature
	var visit func(any)
	visit = func(value any) {
		switch v := value.(type) {
		case map[string]any:
			for key, child := range v {
				if isSignatureKey(key) {
					if sig := signatureFromDecoded(child); sig != nil {
						latest = sig
					}
					continue
				}
				if isIDKey(key) {
					if id, ok := child.(string); ok {
						if raw := IDSignature(id); len(raw) > 0 {
							latest = &Signature{Value: raw}
						}
					}
					continue
				}
				visit(child)
			}
		case []any:
			for _, child := range v {
				visit(child)
			}
		}
	}
	visit(doc)
	return latest
}

func signatureFromDecoded(value any) *Signature {
	switch v := value.(type) {
	case string:
		return signatureFromEncoded(v)
	case []any:
		var latest *Signature
		for _, item := range v {
			switch entry := item.(type) {
			case string:
				if sig := signatureFromEncoded(entry); sig != nil {
					latest = sig
				}
			case map[string]any:
				if encoded, ok := entry["signature"].(string); ok {
					if sig := signatureFromEncoded(encoded); sig != nil {
						latest = sig
					}
				}
			}
		}
		return latest
	}
	return nil
}

// IDSignature extracts the thought signature embedded in a tool call id or
// call_id after converterutil.ThoughtSignatureSeparator (nil when absent).
func IDSignature(id string) []byte {
	if !strings.Contains(id, converterutil.ThoughtSignatureSeparator) {
		return nil
	}
	_, signature := converterutil.SplitToolCallIDSignature(id)
	return signature
}

func trimSpace(raw []byte) []byte {
	start := 0
	for start < len(raw) {
		switch raw[start] {
		case ' ', '\t', '\n', '\r':
			start++
			continue
		}
		break
	}
	end := len(raw)
	for end > start {
		switch raw[end-1] {
		case ' ', '\t', '\n', '\r':
			end--
			continue
		}
		break
	}
	return raw[start:end]
}
