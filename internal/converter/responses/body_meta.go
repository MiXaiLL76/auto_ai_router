package responses

import (
	"encoding/json"

	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

// ExtractResponsesMetadataBody is ExtractResponsesMetadata of b.
func ExtractResponsesMetadataBody(b *reqbody.Body) ResponsesMetadata {
	return ExtractResponsesMetadata(b.Subset("store", "previous_response_id", "metadata", "ttl", "text"))
}

// InputArrayBody is ExtractInputArray of b.
func InputArrayBody(b *reqbody.Body) json.RawMessage {
	return ExtractInputArray(b.Subset("input"))
}
