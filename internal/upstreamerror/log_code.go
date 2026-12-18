package upstreamerror

import "strings"

// LogErrorCode returns the classifier's code for a failed request, for the
// spend log's error_code field. It is deliberately more specific than the
// client-facing classification in one place only: a body whose ONLY signal is a
// provider's image constraint (an unsupported image format, more images than
// the model accepts, an image over its size limit) is reported as
// invalid_image_format / too_many_images / image_too_large even when the
// client's message stays the generic "Invalid request".
//
// The image markers are matched here rather than in the client-facing
// classifier because they are not proved against production wording yet, and a
// false positive there would change what a client is told. The log can afford
// the narrower reading: it only has to say what kind of wall the request hit,
// and air.attempts keeps the provider's own message for the exact words.
func LogErrorCode(statusCode int, body []byte) string {
	classified, ok := ClassifyStatus(statusCode, body)
	if ok && classified.Code != "" && classified.Code != "invalid_request" && classified.Code != "api_error" {
		return classified.Code
	}
	if code := imageConstraintCode(body); code != "" {
		return code
	}
	if ok {
		return classified.Code
	}
	return ""
}

// imageConstraintCode recognizes a provider's image constraint in an error body,
// or "" when the body says nothing about images.
func imageConstraintCode(body []byte) string {
	if len(body) == 0 {
		return ""
	}
	joined := strings.ToLower(string(body))
	switch {
	case hasImageTooManySignal(joined):
		return "too_many_images"
	case hasImageTooLargeSignal(joined) && mentionsImage(joined):
		return "image_too_large"
	case hasImageFormatSignal(joined) && mentionsImage(joined):
		return "invalid_image_format"
	}
	return ""
}

// mentionsImage reports whether a body names an image at all. Several size and
// format markers are not image-specific on their own ("maximum allowed size",
// "unsupported media type"), and without this a generic 413 or a 415 about the
// JSON content type was labelled an image failure.
func mentionsImage(body string) bool {
	return strings.Contains(body, "image")
}

// hasImageTooManySignal reports a body saying the request carried more images
// than the model accepts.
func hasImageTooManySignal(body string) bool {
	for _, marker := range []string{
		"too many images",
		"more than 20 images",
		"maximum number of images",
		"number of images in the request",
		"images in the request exceeds",
	} {
		if strings.Contains(body, marker) {
			return true
		}
	}
	return false
}

// hasImageTooLargeSignal reports a body saying an image is over the model's
// size limit.
func hasImageTooLargeSignal(body string) bool {
	for _, marker := range []string{
		"image is too large",
		"image too large",
		"image exceeds the maximum",
		"image exceeds the size",
		"image size exceeds",
		"image is larger than",
		"maximum allowed size",
	} {
		if strings.Contains(body, marker) {
			return true
		}
	}
	return false
}

// hasImageFormatSignal reports a body saying an image is in a format the model
// cannot read.
func hasImageFormatSignal(body string) bool {
	for _, marker := range []string{
		"unsupported image format",
		"image format is not supported",
		"only png and jpeg",
		"only png or jpeg",
		"png and jpeg images",
		"image media type",
		"unsupported media type",
	} {
		if strings.Contains(body, marker) {
			return true
		}
	}
	return false
}
