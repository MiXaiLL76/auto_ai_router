package vertex

import (
	"github.com/stretchr/testify/require"
	"testing"
)

func TestReview522InvalidOptions(t *testing.T) {
	for name, body := range map[string]string{
		"mask padded size":   `{"image":"gs://bucket/img.png","mask":"gs://bucket/mask.png","prompt":"edit","image_size":" 4k "}`,
		"upscale background": `{"image":"gs://bucket/img.png","task":"upscale","background":"opaque","image_size":"2K"}`,
	} {
		t.Run(name, func(t *testing.T) {
			out, err := OpenAIToVertexForCredential([]byte(body), false, true, nanoBanana3, "application/json", true)
			require.Error(t, err, string(out))
		})
	}
}
