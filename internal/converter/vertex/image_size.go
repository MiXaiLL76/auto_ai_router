package vertex

import (
	"fmt"
	"math"
	"regexp"
	"slices"
	"strconv"
	"strings"

	converterutil "github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"google.golang.org/genai"
)

type geminiImageRatio struct {
	value               string
	ratioWidth          int
	ratioHeight         int
	resolution1KWidth   int
	resolution1KHeight  int
	resolutionOverrides map[string]geminiImageDimensions
}

type geminiImageDimensions struct {
	width  int
	height int
}

type geminiImageResolution struct {
	value string
	scale float64
}

type geminiImageProfile struct {
	ratios      []geminiImageRatio
	resolutions []geminiImageResolution
}

type geminiImageConfig struct {
	aspectRatio string
	imageSize   string
}

var gemini25ImageRatios = []geminiImageRatio{
	{value: "1:1", ratioWidth: 1, ratioHeight: 1, resolution1KWidth: 1024, resolution1KHeight: 1024},
	{value: "2:3", ratioWidth: 2, ratioHeight: 3, resolution1KWidth: 832, resolution1KHeight: 1248},
	{value: "3:2", ratioWidth: 3, ratioHeight: 2, resolution1KWidth: 1248, resolution1KHeight: 832},
	{value: "3:4", ratioWidth: 3, ratioHeight: 4, resolution1KWidth: 864, resolution1KHeight: 1184},
	{value: "4:3", ratioWidth: 4, ratioHeight: 3, resolution1KWidth: 1184, resolution1KHeight: 864},
	{value: "4:5", ratioWidth: 4, ratioHeight: 5, resolution1KWidth: 896, resolution1KHeight: 1152},
	{value: "5:4", ratioWidth: 5, ratioHeight: 4, resolution1KWidth: 1152, resolution1KHeight: 896},
	{value: "9:16", ratioWidth: 9, ratioHeight: 16, resolution1KWidth: 768, resolution1KHeight: 1344},
	{value: "16:9", ratioWidth: 16, ratioHeight: 9, resolution1KWidth: 1344, resolution1KHeight: 768},
	{value: "21:9", ratioWidth: 21, ratioHeight: 9, resolution1KWidth: 1536, resolution1KHeight: 672},
}

var gemini3ImageRatios = []geminiImageRatio{
	{value: "1:1", ratioWidth: 1, ratioHeight: 1, resolution1KWidth: 1024, resolution1KHeight: 1024},
	{value: "2:3", ratioWidth: 2, ratioHeight: 3, resolution1KWidth: 848, resolution1KHeight: 1264},
	{value: "3:2", ratioWidth: 3, ratioHeight: 2, resolution1KWidth: 1264, resolution1KHeight: 848},
	{value: "3:4", ratioWidth: 3, ratioHeight: 4, resolution1KWidth: 896, resolution1KHeight: 1200},
	{value: "4:3", ratioWidth: 4, ratioHeight: 3, resolution1KWidth: 1200, resolution1KHeight: 896},
	{value: "4:5", ratioWidth: 4, ratioHeight: 5, resolution1KWidth: 928, resolution1KHeight: 1152},
	{value: "5:4", ratioWidth: 5, ratioHeight: 4, resolution1KWidth: 1152, resolution1KHeight: 928},
	{value: "9:16", ratioWidth: 9, ratioHeight: 16, resolution1KWidth: 768, resolution1KHeight: 1376},
	{value: "16:9", ratioWidth: 16, ratioHeight: 9, resolution1KWidth: 1376, resolution1KHeight: 768},
	{value: "21:9", ratioWidth: 21, ratioHeight: 9, resolution1KWidth: 1584, resolution1KHeight: 672},
}

var gemini31FlashImageRatios = []geminiImageRatio{
	{value: "1:1", ratioWidth: 1, ratioHeight: 1, resolution1KWidth: 1024, resolution1KHeight: 1024},
	{value: "1:4", ratioWidth: 1, ratioHeight: 4, resolution1KWidth: 512, resolution1KHeight: 2048},
	{value: "1:8", ratioWidth: 1, ratioHeight: 8, resolution1KWidth: 384, resolution1KHeight: 3072},
	{value: "2:3", ratioWidth: 2, ratioHeight: 3, resolution1KWidth: 848, resolution1KHeight: 1264},
	{value: "3:2", ratioWidth: 3, ratioHeight: 2, resolution1KWidth: 1264, resolution1KHeight: 848},
	{value: "3:4", ratioWidth: 3, ratioHeight: 4, resolution1KWidth: 896, resolution1KHeight: 1200},
	{value: "4:1", ratioWidth: 4, ratioHeight: 1, resolution1KWidth: 2048, resolution1KHeight: 512},
	{value: "4:3", ratioWidth: 4, ratioHeight: 3, resolution1KWidth: 1200, resolution1KHeight: 896},
	{value: "4:5", ratioWidth: 4, ratioHeight: 5, resolution1KWidth: 928, resolution1KHeight: 1152},
	{value: "5:4", ratioWidth: 5, ratioHeight: 4, resolution1KWidth: 1152, resolution1KHeight: 928},
	{value: "8:1", ratioWidth: 8, ratioHeight: 1, resolution1KWidth: 3072, resolution1KHeight: 384},
	{value: "9:16", ratioWidth: 9, ratioHeight: 16, resolution1KWidth: 768, resolution1KHeight: 1376},
	{value: "16:9", ratioWidth: 16, ratioHeight: 9, resolution1KWidth: 1376, resolution1KHeight: 768},
	{
		value:              "21:9",
		ratioWidth:         21,
		ratioHeight:        9,
		resolution1KWidth:  1584,
		resolution1KHeight: 672,
		resolutionOverrides: map[string]geminiImageDimensions{
			"512": {width: 792, height: 168},
		},
	},
}

// nanoBanana3ImageRatios is Nano Banana 3's own grid: checked live on the Gemini
// API and Vertex, 2026-12-11. 1K is the baseline; 2K is not a uniform ×2 of 1K for
// every ratio (Google's own figures), so the ratios where it differs carry 2K/4K/8K
// as explicit overrides — 4K and 8K are a confirmed ×2 and ×4 of 2K, not of 1K.
var nanoBanana3ImageRatios = []geminiImageRatio{
	{value: "1:1", ratioWidth: 1, ratioHeight: 1, resolution1KWidth: 1024, resolution1KHeight: 1024},
	{value: "1:4", ratioWidth: 1, ratioHeight: 4, resolution1KWidth: 512, resolution1KHeight: 2048},
	{value: "1:8", ratioWidth: 1, ratioHeight: 8, resolution1KWidth: 352, resolution1KHeight: 2816},
	{value: "2:3", ratioWidth: 2, ratioHeight: 3, resolution1KWidth: 832, resolution1KHeight: 1248},
	{value: "3:2", ratioWidth: 3, ratioHeight: 2, resolution1KWidth: 1248, resolution1KHeight: 832},
	{
		value: "3:4", ratioWidth: 3, ratioHeight: 4, resolution1KWidth: 864, resolution1KHeight: 1152,
		resolutionOverrides: map[string]geminiImageDimensions{
			"2K": {width: 1752, height: 2336},
			"4K": {width: 3504, height: 4672},
			"8K": {width: 7008, height: 9344},
		},
	},
	{value: "4:1", ratioWidth: 4, ratioHeight: 1, resolution1KWidth: 2048, resolution1KHeight: 512},
	{
		value: "4:3", ratioWidth: 4, ratioHeight: 3, resolution1KWidth: 1152, resolution1KHeight: 864,
		resolutionOverrides: map[string]geminiImageDimensions{
			"2K": {width: 2336, height: 1752},
			"4K": {width: 4672, height: 3504},
			"8K": {width: 9344, height: 7008},
		},
	},
	{
		value: "4:5", ratioWidth: 4, ratioHeight: 5, resolution1KWidth: 895, resolution1KHeight: 1120,
		resolutionOverrides: map[string]geminiImageDimensions{
			"2K": {width: 1817, height: 2272},
			"4K": {width: 3634, height: 4544},
			"8K": {width: 7268, height: 9088},
		},
	},
	{
		value: "5:4", ratioWidth: 5, ratioHeight: 4, resolution1KWidth: 1120, resolution1KHeight: 895,
		resolutionOverrides: map[string]geminiImageDimensions{
			"2K": {width: 2272, height: 1817},
			"4K": {width: 4544, height: 3634},
			"8K": {width: 9088, height: 7268},
		},
	},
	{value: "8:1", ratioWidth: 8, ratioHeight: 1, resolution1KWidth: 2816, resolution1KHeight: 352},
	{
		value: "9:16", ratioWidth: 9, ratioHeight: 16, resolution1KWidth: 756, resolution1KHeight: 1344,
		resolutionOverrides: map[string]geminiImageDimensions{
			"2K": {width: 1530, height: 2720},
			"4K": {width: 3060, height: 5440},
			"8K": {width: 6120, height: 10880},
		},
	},
	{
		value: "16:9", ratioWidth: 16, ratioHeight: 9, resolution1KWidth: 1344, resolution1KHeight: 756,
		resolutionOverrides: map[string]geminiImageDimensions{
			"2K": {width: 2720, height: 1530},
			"4K": {width: 5440, height: 3060},
			"8K": {width: 10880, height: 6120},
		},
	},
	{
		value: "21:9", ratioWidth: 21, ratioHeight: 9, resolution1KWidth: 1493, resolution1KHeight: 640,
		resolutionOverrides: map[string]geminiImageDimensions{
			"2K": {width: 3061, height: 1312},
			"4K": {width: 6122, height: 2624},
			"8K": {width: 12244, height: 5248},
		},
	},
}

var (
	fixed1KImageResolutions = []geminiImageResolution{{scale: 1}}
	oneKImageResolutions    = []geminiImageResolution{{value: "1K", scale: 1}}
	gemini3ImageResolutions = []geminiImageResolution{
		{value: "1K", scale: 1},
		{value: "2K", scale: 2},
		{value: "4K", scale: 4},
	}
	gemini31FlashImageResolutions = []geminiImageResolution{
		{value: "512", scale: 0.5},
		{value: "1K", scale: 1},
		{value: "2K", scale: 2},
		{value: "4K", scale: 4},
	}
	// nanoBanana3ImageResolutions must stay ascending by size: resolution selection
	// for this model (smallestCoveringGeminiImageResolution) relies on the order to
	// pick the smallest preset that covers a requested size, clamping to the last
	// (8K) when none does.
	nanoBanana3ImageResolutions = []geminiImageResolution{
		{value: "1K", scale: 1},
		{value: "2K", scale: 2},
		{value: "4K", scale: 4},
		{value: "8K", scale: 8},
	}
)

// nanoBanana2_1ImageProfile is Nano Banana 2.1's own grid, used only as a second
// exact-match source for Nano Banana 3's OpenAI size mapping (rule 1): a size that
// lands exactly on one of 2.1's own (ratio, resolution) pairs keeps the same price
// tier moving from 2.1 to 3, even though Nano Banana 3's own pixels for that tier
// differ. Not used for anything else.
var nanoBanana2_1ImageProfile = geminiImageProfile{ratios: gemini31FlashImageRatios, resolutions: gemini3ImageResolutions}

// Custom dimensions on Nano Banana 3 span 0.25–4 megapixels and ratios from 1:8 to 8:1.
// These are Nano Banana 3's own bounds, set on its model profile
// (exactSizeMinArea/exactSizeMaxArea/exactSizeMaxRatio); withinExactImageSizeBounds
// itself takes the profile so a future model with exactImageSizePassthrough set
// supplies its own bounds instead of inheriting these.
const (
	nanoBanana3ExactSizeMinArea  = 512 * 512
	nanoBanana3ExactSizeMaxArea  = 2048 * 2048
	nanoBanana3ExactSizeMaxRatio = 8
)

func geminiImageProfileForModel(model string) geminiImageProfile {
	if profile := lookupGeminiModelProfile(model); profile != nil && profile.imageGeneration {
		return profile.image
	}
	lower := strings.ToLower(model)
	switch {
	case strings.Contains(lower, "gemini-3.1-flash-lite-image"):
		return geminiImageProfile{ratios: gemini3ImageRatios, resolutions: oneKImageResolutions}
	case strings.Contains(lower, "gemini-3.1-flash-image"):
		return geminiImageProfile{ratios: gemini31FlashImageRatios, resolutions: gemini31FlashImageResolutions}
	case strings.Contains(lower, "gemini-3-pro-image"):
		return geminiImageProfile{ratios: gemini3ImageRatios, resolutions: gemini3ImageResolutions}
	default:
		return geminiImageProfile{ratios: gemini25ImageRatios, resolutions: fixed1KImageResolutions}
	}
}

func mapGeminiImageSize(model, size string) (*geminiImageConfig, error) {
	size = strings.TrimSpace(size)
	if size == "" || strings.EqualFold(size, "auto") {
		return nil, nil
	}

	width, height, ratioOnly, err := parseGeminiImageSize(size)
	if err != nil {
		return nil, err
	}

	modelProfile := lookupGeminiModelProfile(model)
	profile := geminiImageProfileForModel(model)
	if !ratioOnly {
		if config, ok := exactGeminiImageConfig(profile, width, height); ok {
			return config, nil
		}
		if modelProfile != nil && modelProfile.legacyImageProfile != nil {
			if config, ok := exactGeminiImageConfig(*modelProfile.legacyImageProfile, width, height); ok {
				return config, nil
			}
		}
		if modelProfile != nil && modelProfile.exactImageSizePassthrough && withinExactImageSizeBounds(modelProfile, width, height) {
			return &geminiImageConfig{imageSize: fmt.Sprintf("%dx%d", width, height)}, nil
		}
	}

	ratio := nearestGeminiImageRatio(profile.ratios, width, height)
	resolution := defaultGeminiImageResolution(profile.resolutions)
	if !ratioOnly {
		if modelProfile != nil && modelProfile.coversRequestedImageSize {
			resolution = smallestCoveringGeminiImageResolution(profile.resolutions, ratio, width, height)
		} else {
			resolution = nearestGeminiImageResolution(profile.resolutions, ratio, width, height)
		}
	}

	return &geminiImageConfig{aspectRatio: ratio.value, imageSize: resolution.value}, nil
}

// withinExactImageSizeBounds reports whether width x height is inside profile's
// own exact pixel size passthrough bounds (exactSizeMinArea/exactSizeMaxArea/
// exactSizeMaxRatio) — each model with exactImageSizePassthrough set carries its
// own bounds, so this never falls back to another model's numbers.
func withinExactImageSizeBounds(profile *geminiModelProfile, width, height int) bool {
	if profile == nil || width <= 0 || height <= 0 || width > profile.exactSizeMaxArea/height {
		return false
	}
	maxRatio := profile.exactSizeMaxRatio
	return width*height >= profile.exactSizeMinArea && width <= maxRatio*height && height <= maxRatio*width
}

// smallestCoveringGeminiImageResolution returns the smallest resolution in
// resolutions (kept ascending by size) whose dimensions for ratio are not smaller
// than width x height on either side, 3% tolerance; the largest resolution when
// none covers it (a request bigger than the top preset clamps to that preset).
func smallestCoveringGeminiImageResolution(
	resolutions []geminiImageResolution,
	ratio geminiImageRatio,
	width, height int,
) geminiImageResolution {
	const tolerance = 0.97
	for _, resolution := range resolutions {
		dims := ratio.dimensions(resolution)
		if float64(dims.width) >= float64(width)*tolerance && float64(dims.height) >= float64(height)*tolerance {
			return resolution
		}
	}
	return resolutions[len(resolutions)-1]
}

// dimensions is the image size the model returns for ratio at resolution: the 1K
// size scaled, unless the grid lists another one (3.1 Flash 21:9 at 512 is 792x168).
func (ratio geminiImageRatio) dimensions(resolution geminiImageResolution) geminiImageDimensions {
	if override, ok := ratio.resolutionOverrides[resolution.value]; ok {
		return override
	}
	return geminiImageDimensions{
		width:  int(math.Round(float64(ratio.resolution1KWidth) * resolution.scale)),
		height: int(math.Round(float64(ratio.resolution1KHeight) * resolution.scale)),
	}
}

func exactGeminiImageConfig(profile geminiImageProfile, width, height int) (*geminiImageConfig, bool) {
	for _, ratio := range profile.ratios {
		for _, resolution := range profile.resolutions {
			if dimensions := ratio.dimensions(resolution); dimensions.width == width && dimensions.height == height {
				return &geminiImageConfig{
					aspectRatio: ratio.value,
					imageSize:   resolution.value,
				}, true
			}
		}
	}

	return nil, false
}

func parseGeminiImageSize(size string) (int, int, bool, error) {
	width, height, ratioOnly, ok := converterutil.ParseImageDimensions(size)
	if !ok {
		return 0, 0, false, imageValidationError("size", "Invalid image size", "invalid_image_size")
	}
	// "16x9" is a ratio written with the pixel separator.
	if !ratioOnly && width <= 32 && height <= 32 {
		ratioOnly = true
	}

	return width, height, ratioOnly, nil
}

func nearestGeminiImageRatio(ratios []geminiImageRatio, width, height int) geminiImageRatio {
	requested := float64(width) / float64(height)
	nearest := ratios[0]
	nearestDistance := math.Inf(1)
	for _, ratio := range ratios {
		candidate := float64(ratio.ratioWidth) / float64(ratio.ratioHeight)
		distance := math.Abs(math.Log(requested / candidate))
		if distance < nearestDistance {
			nearest = ratio
			nearestDistance = distance
		}
	}
	return nearest
}

func defaultGeminiImageResolution(resolutions []geminiImageResolution) geminiImageResolution {
	for _, resolution := range resolutions {
		if resolution.scale == 1 {
			return resolution
		}
	}
	return resolutions[0]
}

func nearestGeminiImageResolution(
	resolutions []geminiImageResolution,
	ratio geminiImageRatio,
	width, height int,
) geminiImageResolution {
	nearest := resolutions[0]
	nearestDistance := math.Inf(1)
	for _, resolution := range resolutions {
		candidate := ratio.dimensions(resolution)
		widthDistance := math.Log(float64(width) / float64(candidate.width))
		heightDistance := math.Log(float64(height) / float64(candidate.height))
		distance := widthDistance*widthDistance + heightDistance*heightDistance
		if distance < nearestDistance {
			nearest = resolution
			nearestDistance = distance
		}
	}
	return nearest
}

// validateGeminiImageConfig upper-cases imageSize ("2k" → "2K") and, for a profiled
// model, rejects an aspectRatio / imageSize outside its grid before Google does.
// A model whose profile allows exact pixel size passthrough (Nano Banana 3) may
// instead carry imageSize as a literal "<width>x<height>" within bounds; that form
// is left as given (not upper-cased) and may not be combined with aspectRatio,
// matching what Google itself rejects.
func validateGeminiImageConfig(model string, imageConfig *genai.ImageConfig) error {
	if imageConfig == nil {
		return nil
	}
	imageConfig.AspectRatio = strings.TrimSpace(imageConfig.AspectRatio)
	trimmedSize := strings.TrimSpace(imageConfig.ImageSize)
	profile := lookupGeminiModelProfile(model)

	if err := validateImageOutputOptions(profile, imageConfig); err != nil {
		return err
	}

	if profile != nil && profile.exactImageSizePassthrough {
		if width, height, ok := parseExactGeminiImageSize(trimmedSize); ok {
			if imageConfig.AspectRatio != "" {
				return exactImageSizeError(trimmedSize, "an exact image_size may not be combined with aspect_ratio")
			}
			if !withinExactImageSizeBounds(profile, width, height) {
				return exactImageSizeError(trimmedSize, fmt.Sprintf(
					"an exact image_size must be between %d and %d pixels in area with an aspect ratio between 1:%d and %d:1",
					profile.exactSizeMinArea, profile.exactSizeMaxArea, profile.exactSizeMaxRatio, profile.exactSizeMaxRatio))
			}
			imageConfig.ImageSize = fmt.Sprintf("%dx%d", width, height)
			return nil
		}
	}
	imageConfig.ImageSize = strings.ToUpper(trimmedSize)
	if profile == nil || !profile.imageGeneration {
		return nil
	}
	if ratios := profile.image.ratioValues(); imageConfig.AspectRatio != "" && !slices.Contains(ratios, imageConfig.AspectRatio) {
		return unsupportedImageConfigError("aspect_ratio", imageConfig.AspectRatio, ratios)
	}
	if sizes := profile.image.resolutionValues(); imageConfig.ImageSize != "" && !slices.Contains(sizes, imageConfig.ImageSize) {
		return unsupportedImageConfigError("image_size", imageConfig.ImageSize, sizes)
	}
	return nil
}

// validateImageOutputOptions normalizes and validates Background and Task —
// set only by parseImageConfig, and only for a model whose profile says it
// supports them (see geminiModelProfile.supportsImageOutputOptions) — against
// Google's own enum values. Runs before any image-size branch so it applies
// regardless of which one the request takes.
func validateImageOutputOptions(profile *geminiModelProfile, imageConfig *genai.ImageConfig) error {
	if !profile.hasImageOptions() {
		// Not advertised for this model: never validated, never forwarded.
		imageConfig.Background, imageConfig.Task = "", ""
		return nil
	}
	if imageConfig.Background != "" {
		normalized := genai.Background(strings.ToUpper(string(imageConfig.Background)))
		if !slices.Contains(validGeminiBackgrounds, normalized) {
			return unsupportedImageConfigError("background", string(imageConfig.Background), []string{"auto", "opaque", "transparent"})
		}
		imageConfig.Background = normalized
	}
	if imageConfig.Task != "" {
		normalized := genai.ImageTask(strings.ToUpper(strings.TrimSpace(string(imageConfig.Task))))
		if !slices.Contains(validGeminiImageTasks, normalized) {
			return unsupportedImageConfigError("task", string(imageConfig.Task), []string{"upscale", "svg_layering"})
		}
		imageConfig.Task = normalized
	}
	// Direct upsampling rejects imageConfig.background: the source images keep
	// their look, and Google answers a combined request with 400 (see
	// https://docs.cloud.google.com/gemini/platform/models/capabilities/upscale-images).
	if imageConfig.Task == genai.ImageTaskUpscale && imageConfig.Background != "" {
		return &converterutil.RequestValidationError{
			Param:   "background",
			Code:    "unsupported_value",
			Message: "background cannot be combined with task upscale",
		}
	}
	return nil
}

var (
	validGeminiBackgrounds = []genai.Background{genai.BackgroundAuto, genai.BackgroundOpaque, genai.BackgroundTransparent}
	validGeminiImageTasks  = []genai.ImageTask{genai.ImageTaskUpscale, genai.ImageTaskSvgLayering}
)

// parseExactGeminiImageSize parses a literal "<width>x<height>" image size (the
// pixel-passthrough form), case-insensitively on the separator. ok is false for
// anything else, including the grid preset names ("1K", "2K", ...).
func parseExactGeminiImageSize(size string) (width, height int, ok bool) {
	m := exactImageSizePattern.FindStringSubmatch(strings.ToLower(size))
	if m == nil {
		return 0, 0, false
	}
	width, errW := strconv.Atoi(m[1])
	height, errH := strconv.Atoi(m[2])
	if errW != nil || errH != nil || width <= 0 || height <= 0 {
		return 0, 0, false
	}
	return width, height, true
}

var exactImageSizePattern = regexp.MustCompile(`^(\d+)x(\d+)$`)

func (p geminiImageProfile) ratioValues() []string {
	values := make([]string, 0, len(p.ratios))
	for _, ratio := range p.ratios {
		values = append(values, ratio.value)
	}
	return values
}

func (p geminiImageProfile) resolutionValues() []string {
	values := make([]string, 0, len(p.resolutions))
	for _, resolution := range p.resolutions {
		if resolution.value != "" {
			values = append(values, resolution.value)
		}
	}
	return values
}

func exactImageSizeError(value, reason string) error {
	return imageValidationError("image_size", fmt.Sprintf("Invalid image_size %q: %s", value, reason), "invalid_value")
}

func unsupportedImageConfigError(param, value string, supported []string) error {
	return imageValidationError(param,
		fmt.Sprintf("Unsupported %s %q for this model; supported values: %s", param, value, strings.Join(supported, ", ")),
		"invalid_value")
}

// ImageConfigForSize maps an OpenAI image size ("1024x1536", "16:9") to the model's
// Gemini imageConfig as the images endpoints do, checked like an explicit one; nil
// for an empty or "auto" size.
// Exported for use by sub-packages (e.g. vertex/responses).
func ImageConfigForSize(model, size string) (*genai.ImageConfig, error) {
	config, err := mapGeminiImageSize(model, size)
	if err != nil || config == nil {
		return nil, err
	}
	imageConfig := &genai.ImageConfig{AspectRatio: config.aspectRatio, ImageSize: config.imageSize}
	if err := validateGeminiImageConfig(model, imageConfig); err != nil {
		return nil, err
	}
	return imageConfig, nil
}

func applyGeminiImageSize(genConfig map[string]interface{}, model, size string) error {
	config, err := mapGeminiImageSize(model, size)
	if err != nil {
		return err
	}
	if config == nil {
		return nil
	}

	// An exact pixel size (Nano Banana 3) carries no aspectRatio at all: Google
	// rejects the two together, even an empty aspectRatio string.
	imageConfig := map[string]interface{}{}
	if config.aspectRatio != "" {
		imageConfig["aspectRatio"] = config.aspectRatio
	}
	if config.imageSize != "" {
		imageConfig["imageSize"] = config.imageSize
	}
	genConfig["image_config"] = imageConfig
	return nil
}
