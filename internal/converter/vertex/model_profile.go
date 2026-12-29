package vertex

import (
	"strings"

	"google.golang.org/genai"
)

// geminiModelProfile pins the capabilities of a Gemini model its ID does not reveal.
// The package otherwise decides by substring ("image", "gemini-3"), and
// gemini-nano-banana-2.1 contains neither. A profile wins over those heuristics.
type geminiModelProfile struct {
	id              string
	imageGeneration bool
	// image is the grid size mapping picks from; explicit values outside it are rejected.
	image geminiImageProfile
	// thinkingLevels are the accepted levels, lowest first; empty: no configurable thinking.
	thinkingLevels []genai.ThinkingLevel
	// defaultThinkingLevel is the model's own default, which the router never lowers.
	defaultThinkingLevel genai.ThinkingLevel
	// rejectsSamplingParams: the model answers 400 to temperature, topP, topK, seed, logprobs.
	rejectsSamplingParams bool
	// maxInputImages caps the image parts of one request (0: no cap).
	maxInputImages int
	// unbilledSearchContext: Google Search context is not charged as input tokens.
	unbilledSearchContext bool
	// thinkingLevelsOnly: the model takes nothing but its thinking levels. A native
	// thinking_budget, or a thinking_level MINIMAL that is not one of them, is refused
	// with 400 (Google documents 400 for both rather than mapping them), and a
	// compatibility request to turn thinking off gets the lowest level: thinking
	// cannot be disabled.
	thinkingLevelsOnly bool
	// ignoresSamplingParams: temperature, topP and topK have no effect and are dropped.
	ignoresSamplingParams bool
	// singleCandidate: candidateCount is rejected upstream, so n=1 is not sent and
	// n>1 is refused with 400.
	singleCandidate bool
	// noModelPrefill: the conversation may not end with a model turn.
	noModelPrefill bool
	// tokenLimit is one limit for input and output together (output counts thinking,
	// function calls and the answer); 0 when the model has separate limits.
	tokenLimit int
	// longDecode: generation past the single-request output cap stops with finish
	// reason CONTINUATION and goes on in requests carrying its continuation token.
	longDecode bool
	// functionCallIDs: a function response must carry its call's ID, and the call
	// its own thought signature. The chat route keeps the IDs Gemini gives calls and
	// sends them back on calls and responses; both routes append the signature to the
	// ID the client sees (converterutil.EncodeToolCallIDWithSignature). Without it the chat
	// route makes up tool call IDs and sends none, and a call_id stays the bare ID
	// (with a signature it runs past the 64 characters OpenAI takes).
	functionCallIDs bool
	// billsRepeatedSearches: every Google Search query the model runs is billed, a
	// second run with the same text too; without it a response's queries count once
	// per text.
	billsRepeatedSearches bool
	// prefixBoundSignatures preserves signed text and keeps the signature
	// only on the first function call of each model turn.
	prefixBoundSignatures bool
	// prefixMismatchBehavior is sent only for models that support it.
	prefixMismatchBehavior  string
	rejectsMaxOutputTokens  bool
	rejectsTextOnlyResponse bool
	skipsForceStreamTTFT    bool
	// Exact matches on the previous grid keep their price tier when the model changes.
	legacyImageProfile        *geminiImageProfile
	exactImageSizePassthrough bool
	// exactSizeMinArea, exactSizeMaxArea and exactSizeMaxRatio bound an exact
	// image_size passthrough (see exactImageSizePassthrough): width*height
	// must fall in [exactSizeMinArea, exactSizeMaxArea] with an aspect ratio
	// no more extreme than exactSizeMaxRatio:1 or 1:exactSizeMaxRatio. Each
	// model that sets exactImageSizePassthrough must set its own bounds here
	// instead of sharing another model's.
	exactSizeMinArea            int
	exactSizeMaxArea            int
	exactSizeMaxRatio           int
	coversRequestedImageSize    bool
	supportsImageOutputOptions  bool
	limitsConcurrentGenerations bool
	// supportsMediaResolution: the model accepts the media_resolution request
	// parameter and the per-image image_url.media_resolution override.
	supportsMediaResolution bool
	// maxMaskPixels limits an inline mask's width*height; 0: not checked.
	maxMaskPixels int
}

var geminiModelProfiles = []geminiModelProfile{
	{
		// The 3.1 Flash Image grid without 512px. 9:21 is listed by Vertex only, not
		// by the Gemini API, so it stays out until both routes accept it.
		id:              "gemini-nano-banana-2.1",
		imageGeneration: true,
		image:           geminiImageProfile{ratios: gemini31FlashImageRatios, resolutions: gemini3ImageResolutions},
		thinkingLevels: []genai.ThinkingLevel{
			genai.ThinkingLevelMinimal,
			genai.ThinkingLevelMedium,
			genai.ThinkingLevelHigh,
		},
		defaultThinkingLevel:  genai.ThinkingLevelMedium,
		rejectsSamplingParams: true,
		maxInputImages:        14,
		unbilledSearchContext: true,
	},
	{
		// Nano Banana 3: checked live on the Gemini API and Vertex, 2026-12-11.
		id:              "gemini-nano-banana-3",
		imageGeneration: true,
		image:           geminiImageProfile{ratios: nanoBanana3ImageRatios, resolutions: nanoBanana3ImageResolutions},
		thinkingLevels: []genai.ThinkingLevel{
			genai.ThinkingLevelMinimal,
			genai.ThinkingLevelMedium,
			genai.ThinkingLevelHigh,
		},
		defaultThinkingLevel:        genai.ThinkingLevelMedium,
		rejectsSamplingParams:       true,
		rejectsMaxOutputTokens:      true,
		rejectsTextOnlyResponse:     true,
		skipsForceStreamTTFT:        true,
		singleCandidate:             true,
		maxInputImages:              14,
		unbilledSearchContext:       true,
		legacyImageProfile:          &nanoBanana2_1ImageProfile,
		exactImageSizePassthrough:   true,
		exactSizeMinArea:            nanoBanana3ExactSizeMinArea,
		exactSizeMaxArea:            nanoBanana3ExactSizeMaxArea,
		exactSizeMaxRatio:           nanoBanana3ExactSizeMaxRatio,
		coversRequestedImageSize:    true,
		supportsImageOutputOptions:  true,
		limitsConcurrentGenerations: true,
		supportsMediaResolution:     true,
		maxMaskPixels:               2048 * 2048,
	},
	{
		// Gemini 4 Argon. Its name passes the Gemini 2.5 budget checks and a Gemini 3
		// rule would turn medium into HIGH, so its rules live here.
		id: "gemini-4-argon",
		thinkingLevels: []genai.ThinkingLevel{
			genai.ThinkingLevelLow,
			genai.ThinkingLevelMedium,
			genai.ThinkingLevelHigh,
		},
		defaultThinkingLevel:  genai.ThinkingLevelMedium,
		thinkingLevelsOnly:    true,
		ignoresSamplingParams: true,
		singleCandidate:       true,
		noModelPrefill:        true,
		tokenLimit:            1048576,
		longDecode:            true,
		functionCallIDs:       true,
		billsRepeatedSearches: true,
	},
	{
		// Gemini 4 Carbon takes Argon's rules.
		id: "gemini-4-carbon",
		thinkingLevels: []genai.ThinkingLevel{
			genai.ThinkingLevelLow,
			genai.ThinkingLevelMedium,
			genai.ThinkingLevelHigh,
		},
		defaultThinkingLevel:  genai.ThinkingLevelMedium,
		thinkingLevelsOnly:    true,
		ignoresSamplingParams: true,
		singleCandidate:       true,
		noModelPrefill:        true,
		tokenLimit:            1048576,
		longDecode:            true,
		functionCallIDs:       true,
		billsRepeatedSearches: true,
	},
	{
		id: "gemini-4-hydrogen",
		thinkingLevels: []genai.ThinkingLevel{
			genai.ThinkingLevelLow, genai.ThinkingLevelMedium, genai.ThinkingLevelHigh,
			genai.ThinkingLevelXhigh,
		},
		defaultThinkingLevel:   genai.ThinkingLevelHigh,
		thinkingLevelsOnly:     true,
		ignoresSamplingParams:  true,
		singleCandidate:        true,
		noModelPrefill:         true,
		tokenLimit:             1048576,
		longDecode:             true,
		functionCallIDs:        true,
		billsRepeatedSearches:  true,
		unbilledSearchContext:  true,
		prefixBoundSignatures:  true,
		prefixMismatchBehavior: "DROP",
	},
	{
		id: "gemini-4-neon",
		thinkingLevels: []genai.ThinkingLevel{
			genai.ThinkingLevelLow, genai.ThinkingLevelMedium, genai.ThinkingLevelHigh,
			genai.ThinkingLevelXhigh,
		},
		defaultThinkingLevel:  genai.ThinkingLevelHigh,
		thinkingLevelsOnly:    true,
		ignoresSamplingParams: true,
		singleCandidate:       true,
		noModelPrefill:        true,
		tokenLimit:            1048576,
		longDecode:            true,
		functionCallIDs:       true,
		billsRepeatedSearches: true,
		prefixBoundSignatures: true,
	},
	{
		// Gemini Helium takes Neon's rules and the MINIMAL level.
		id: "gemini-helium",
		thinkingLevels: []genai.ThinkingLevel{
			genai.ThinkingLevelMinimal, genai.ThinkingLevelLow, genai.ThinkingLevelMedium,
			genai.ThinkingLevelHigh, genai.ThinkingLevelXhigh,
		},
		defaultThinkingLevel:  genai.ThinkingLevelHigh,
		thinkingLevelsOnly:    true,
		ignoresSamplingParams: true,
		singleCandidate:       true,
		noModelPrefill:        true,
		tokenLimit:            1048576,
		longDecode:            true,
		functionCallIDs:       true,
		billsRepeatedSearches: true,
		prefixBoundSignatures: true,
	},
}

// Strip provider paths such as google/ or publishers/google/models/.
func geminiModelName(model string) string {
	name := strings.ToLower(strings.TrimSpace(model))
	return name[strings.LastIndexByte(name, '/')+1:]
}

// Per-image and request-level media_resolution are opt-in per model profile: only
// the models this feature was verified against (Nano Banana 3) accept the field.
// No version-string fallback: another model with a similar name must never gain a
// new validation rule or a new outbound wire field from a heuristic.
func SupportsPartMediaResolution(model string) bool {
	p := lookupGeminiModelProfile(model)
	return p != nil && p.supportsMediaResolution
}

// defaultMaskPixelBudget is the inline mask pixel budget for a model profile
// that tags images with reference-type roles (hasImageOptions, the only way
// applyImageReferenceType is ever reached with a mask) but does not set its
// own maxMaskPixels: such a profile still decodes a client-supplied PNG mask
// into memory, so a missing maxMaskPixels must never silently mean unchecked.
const defaultMaskPixelBudget = 2048 * 2048

// MaxMaskPixels is the inline mask pixel budget of model: the profile's own
// value when it sets one, defaultMaskPixelBudget when the profile supports
// image reference-type tagging but didn't set one, 0 (unchecked) only for a
// model that cannot reach mask conversion at all.
func MaxMaskPixels(model string) int {
	return lookupGeminiModelProfile(model).maskPixelBudget()
}

// maskPixelBudget is MaxMaskPixels' logic on the profile itself, factored out
// so it can be unit-tested against a synthetic profile without registering one
// in geminiModelProfiles.
func (p *geminiModelProfile) maskPixelBudget() int {
	if p == nil || !p.hasImageOptions() {
		return 0
	}
	if p.maxMaskPixels > 0 {
		return p.maxMaskPixels
	}
	return defaultMaskPixelBudget
}

func lookupGeminiModelProfile(model string) *geminiModelProfile {
	name := geminiModelName(model)
	if name == "" {
		return nil
	}
	for i := range geminiModelProfiles {
		if matchesGeminiModelID(name, geminiModelProfiles[i].id) {
			return &geminiModelProfiles[i]
		}
	}
	return nil
}

// matchesGeminiModelID reports whether name is id or a version of it ("-preview…",
// "-001", "@001"); another variant such as "-lite" is a different model.
func matchesGeminiModelID(name, id string) bool {
	rest, ok := strings.CutPrefix(name, id)
	if !ok {
		return false
	}
	switch {
	case rest == "", strings.HasPrefix(rest, "@"), strings.HasPrefix(rest, "-preview"):
		return true
	default:
		return len(rest) > 1 && rest[0] == '-' && rest[1] >= '0' && rest[1] <= '9'
	}
}

// hasThinkingLevels reports whether the profile pins the model's thinking levels.
func (p *geminiModelProfile) hasThinkingLevels() bool {
	return p != nil && len(p.thinkingLevels) > 0
}

func (p *geminiModelProfile) hasImageOptions() bool {
	return p != nil && p.supportsImageOutputOptions
}

func (p *geminiModelProfile) hasMediaResolution() bool {
	return p != nil && p.supportsMediaResolution
}

// thinkingLevel resolves a level or effort name to the highest supported level not
// above it ("low" → MINIMAL without LOW), the lowest one for "none". ok is false for
// a name that is not a level.
func (p *geminiModelProfile) thinkingLevel(requested string) (genai.ThinkingLevel, bool) {
	name := thinkingName(requested)
	if name == "none" {
		return p.thinkingLevels[0], true
	}
	rank, ok := thinkingLevelRank[name]
	if !ok {
		return "", false
	}
	resolved := p.thinkingLevels[0]
	for _, level := range p.thinkingLevels {
		if thinkingLevelRank[strings.ToLower(string(level))] <= rank {
			resolved = level
		}
	}
	return resolved, true
}

// thinkingConfig is thinkingLevel with the model default for an empty or unknown name.
func (p *geminiModelProfile) thinkingConfig(requested string, includeThoughts bool) *genai.ThinkingConfig {
	level, ok := p.thinkingLevel(requested)
	if !ok {
		level = p.defaultThinkingLevel
	}
	return &genai.ThinkingConfig{IncludeThoughts: includeThoughts, ThinkingLevel: level}
}
