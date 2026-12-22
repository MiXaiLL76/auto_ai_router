package moderation

import (
	"encoding/json"
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"
)

// decisionAdapter owns the wire format of a model family.
type decisionAdapter interface {
	// Encode builds the Decisions request and reports the blocks it had to
	// leave out because the API cannot read that media type, so the caller can
	// record them alongside the verdict.
	Encode(model string, input []InputBlock, questions map[string]Question) ([]byte, []string, error)
	Decode(data []byte, result Result, questions map[string]Question, threshold float64, fail func(string, string) Result) Result
}

func newDecisionAdapter(model string) (decisionAdapter, error) {
	if strings.HasPrefix(model, "gemini-") {
		return geminiAdapter{}, nil
	}
	return nil, fmt.Errorf("unsupported moderation model family %q", model)
}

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
	scores := make(map[string]float64, len(questions))
	maximum := -1.0
	var categories []string
	for key := range questions {
		answer, ok := reply.Answers[key]
		if !ok || answer.Type != "noul" || answer.Noul == nil || math.IsNaN(*answer.Noul) || *answer.Noul < 0 || *answer.Noul > 1 {
			return fail("response", "missing or invalid moderation probability")
		}
		score := *answer.Noul * 100
		scores[key] = score
		if score > maximum {
			maximum = score
		}
		// Compare in the probability scale the API answers in. Multiplying by
		// 100 and comparing to the threshold made 0.58 read as
		// 57.99999999999999 and miss a threshold of 58.
		if *answer.Noul >= threshold/100 {
			categories = append(categories, key)
		}
	}
	sort.Strings(categories)
	result.Score, result.Scores = &maximum, scores
	result.MatchedQuestions = categories
	result.Outcome = "allow"
	if len(categories) > 0 {
		result.Outcome = "block"
		result.Block = true
		result.Categories = strings.Join(categories, ", ")
	}
	return result
}
