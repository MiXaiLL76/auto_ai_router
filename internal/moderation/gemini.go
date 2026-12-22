package moderation

import (
	"encoding/json"
	"mime"
	"strconv"
	"strings"
)

type geminiAdapter struct{}

type geminiInputBlock struct {
	Type     string `json:"type"`
	Text     string `json:"text,omitempty"`
	Data     string `json:"data,omitempty"`
	MIMEType string `json:"mime_type,omitempty"`
	URI      string `json:"uri,omitempty"`
}

func (geminiAdapter) Encode(model string, input []InputBlock, questions map[string]Question) ([]byte, []string, error) {
	blocks := make([]geminiInputBlock, 0, len(input))
	var skipped []string
	for index, block := range input {
		if block.Type == "attachment" {
			// ParseMediaType lowercases the type and removes parameters. Send
			// the same canonical value that we use for classification.
			mediaType, _, err := mime.ParseMediaType(block.MIMEType)
			if err != nil {
				skipped = append(skipped, "content["+strconv.Itoa(index)+"] (invalid media type)")
				continue
			}
			block.MIMEType = mediaType
		}
		kind, supported := geminiBlockType(block)
		if !supported {
			// One attachment the API cannot read must not lose the verdict on
			// everything else: Decisions answers 400 for an unsupported media
			// type, and that error would turn the whole check -- text included
			// -- into "no verdict" and let the request through.
			skipped = append(skipped, "content["+strconv.Itoa(index)+"] "+block.MIMEType+" (media type not supported by the modifier)")
			continue
		}
		blocks = append(blocks, geminiInputBlock{
			Type: kind, Text: block.Text, Data: block.Data,
			MIMEType: block.MIMEType, URI: block.URL,
		})
	}
	encoded, err := json.Marshal(struct {
		Model     string              `json:"model"`
		Input     []geminiInputBlock  `json:"input"`
		Questions map[string]Question `json:"questions"`
	}{model, blocks, questions})
	return encoded, skipped, err
}

// geminiBlockType maps a block onto the Decisions input type, reporting whether
// the API accepts that media type at all. Decisions takes images, audio, video
// and only PDF among documents; anything else (a text file, an archive, an
// unknown MIME type) would make the whole request fail.
func geminiBlockType(block InputBlock) (string, bool) {
	if block.Type != "attachment" {
		return "text", true
	}
	switch {
	case strings.HasPrefix(block.MIMEType, "image/"):
		return "image", true
	case strings.HasPrefix(block.MIMEType, "audio/"):
		return "audio", true
	case strings.HasPrefix(block.MIMEType, "video/"):
		return "video", true
	case block.MIMEType == "application/pdf":
		return "document", true
	default:
		return "", false
	}
}

func (geminiAdapter) Decode(data []byte, result Result, questions map[string]Question, threshold float64, fail func(string, string) Result) Result {
	var reply struct {
		Answers map[string]struct {
			Type string   `json:"type"`
			Noul *float64 `json:"noul"`
		} `json:"answers"`
		PromptFeedback struct {
			BlockReason string `json:"block_reason"`
		} `json:"prompt_feedback"`
	}
	if json.Unmarshal(data, &reply) != nil {
		return fail("response", "invalid moderation response JSON")
	}
	if reply.PromptFeedback.BlockReason != "" {
		return fail("safety", "moderation API did not evaluate the input")
	}
	probabilities := make(map[string]*float64, len(questions))
	for key, a := range reply.Answers {
		if a.Type == "noul" {
			probabilities[key] = a.Noul
		}
	}
	return evaluate(probabilities, result, questions, threshold, fail)
}
