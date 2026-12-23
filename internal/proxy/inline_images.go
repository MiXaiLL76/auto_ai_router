package proxy

import (
	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
)

func (p *Proxy) inlineImageURLs(body []byte, path string, budget *converterutil.ImageFetchBudget) ([]byte, error) {
	var format visionBodyFormat
	var param string
	switch path {
	case "/v1/chat/completions":
		format, param = visionFormatChat, "messages.content.image_url.url"
	case "/v1/responses":
		format, param = visionFormatResponses, "input_image.image_url"
	default:
		return body, nil
	}
	root, err := decodeVisionBody(body)
	if err != nil {
		return nil, err
	}
	changed := false
	// Normalize only the traversal view. Keep the original object on the wire.
	view := root
	if item, ok := root["input"].(map[string]any); ok && format == visionFormatResponses {
		view = map[string]any{"input": []any{item}}
	}
	for _, ref := range collectVisionImages(view, format) {
		if !isHTTPImageURL(ref.url) {
			continue
		}
		block, err := p.downloadImage.Fetch(ref.url, param, budget)
		if err != nil {
			return nil, err
		}
		dataURL := "data:" + block.Source.MediaType + ";base64," + block.Source.Data
		part := ref.container[ref.index].(map[string]any)
		if image, ok := part["image_url"].(map[string]any); ok {
			image["url"] = dataURL
		} else {
			part["image_url"] = dataURL
		}
		changed = true
	}
	if !changed {
		return body, nil
	}
	return marshalVisionJSON(root)
}
