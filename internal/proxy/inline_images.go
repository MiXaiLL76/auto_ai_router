package proxy

import (
	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

func (p *Proxy) inlineImageURLs(body *reqbody.Body, path string, budget *converterutil.ImageFetchBudget) (*reqbody.Body, error) {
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
	// A Qodo-flagged finding (#529): with inline downloading enabled, every
	// request's whole body was decoded into map[string]any (decodeVisionRequest)
	// even when it carried no image at all - the common case for a text-only
	// chat. analyzeInputMedia already does the cheap jsonscan-based check
	// this needs (input_media.go's own doc comment: a decode pays for every
	// tool schema and every turn of history even when only a part's type is
	// ever read), so a request with no image_url/input_image/image part never
	// reaches decodeVisionRequest at all. A false positive here (a part jsonscan
	// recognizes but collectVisionImages/isHTTPImageURL later decides is not
	// an http(s) URL to fetch) still falls through to the unchanged slow
	// path below - only a true negative is ever skipped.
	if analyzeInputMedia(body, format) == nil {
		return body, nil
	}
	root, err := decodeVisionRequest(body, format)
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
	inlined, err := marshalVisionJSON(root[visionItemsKey(format)])
	if err != nil {
		return nil, err
	}
	return body.Set(visionItemsKey(format), inlined), nil
}
