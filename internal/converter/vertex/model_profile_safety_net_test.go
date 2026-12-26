package vertex

import "testing"

// These guard the two safety nets added on top of model_profile.go /
// image_size.go: a model profile that enables image reference-type tagging
// (masks) or exact image_size passthrough must never silently end up
// unchecked, or share another model's numeric bounds, just because it forgot
// to set its own.

func TestMaskPixelBudgetDefaultsWhenImageOptionsProfileOmitsItsOwn(t *testing.T) {
	cases := []struct {
		name    string
		profile *geminiModelProfile
		want    int
	}{
		{"nil profile is unchecked", nil, 0},
		{"no image options is unchecked", &geminiModelProfile{maxMaskPixels: 0}, 0},
		{
			"image options without its own budget falls back to the default",
			&geminiModelProfile{supportsImageOutputOptions: true},
			defaultMaskPixelBudget,
		},
		{
			"image options with its own budget keeps it, even below the default",
			&geminiModelProfile{supportsImageOutputOptions: true, maxMaskPixels: 1024 * 1024},
			1024 * 1024,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := tc.profile.maskPixelBudget(); got != tc.want {
				t.Fatalf("maskPixelBudget() = %d, want %d", got, tc.want)
			}
		})
	}
}

func TestWithinExactImageSizeBoundsUsesTheProfilesOwnBounds(t *testing.T) {
	// A hypothetical second model with much tighter bounds than Nano Banana 3's:
	// it must never accept a size only Nano Banana 3's bounds would allow.
	tight := &geminiModelProfile{exactSizeMinArea: 100 * 100, exactSizeMaxArea: 200 * 200, exactSizeMaxRatio: 2}

	if !withinExactImageSizeBounds(tight, 150, 150) {
		t.Fatalf("150x150 should be within tight's own bounds")
	}
	if withinExactImageSizeBounds(tight, 2000, 2000) {
		t.Fatalf("2000x2000 is within Nano Banana 3's bounds but must be rejected under tight's own, smaller bounds")
	}
	if withinExactImageSizeBounds(tight, 190, 50) {
		t.Fatalf("190x50 exceeds tight's own max aspect ratio (2:1) and must be rejected")
	}
	if withinExactImageSizeBounds(nil, 150, 150) {
		t.Fatalf("a nil profile must never be treated as within bounds")
	}

	nb3 := lookupGeminiModelProfile(nanoBanana3)
	if nb3 == nil {
		t.Fatal("gemini-nano-banana-3 profile not found")
	}
	if nb3.exactSizeMinArea != nanoBanana3ExactSizeMinArea || nb3.exactSizeMaxArea != nanoBanana3ExactSizeMaxArea || nb3.exactSizeMaxRatio != nanoBanana3ExactSizeMaxRatio {
		t.Fatalf("gemini-nano-banana-3 profile bounds drifted from its own named constants: got min=%d max=%d ratio=%d",
			nb3.exactSizeMinArea, nb3.exactSizeMaxArea, nb3.exactSizeMaxRatio)
	}
}
