package moderation

import (
	"encoding/json"
	"fmt"
	"math"
	"sort"
	"strings"
)

// decisionAdapter owns the wire format of a model family.
type decisionAdapter interface {
	Encode(model string, input []InputBlock, questions map[string]Question) ([]byte, error)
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

func (geminiAdapter) Encode(model string, input []InputBlock, questions map[string]Question) ([]byte, error) {
	blocks := make([]geminiInputBlock, 0, len(input))
	for _, block := range input {
		kind := "text"
		if block.Type == "attachment" {
			switch {
			case strings.HasPrefix(block.MIMEType, "image/"):
				kind = "image"
			case strings.HasPrefix(block.MIMEType, "audio/"):
				kind = "audio"
			case strings.HasPrefix(block.MIMEType, "video/"):
				kind = "video"
			default:
				kind = "document"
			}
		}
		blocks = append(blocks, geminiInputBlock{
			Type: kind, Text: block.Text, Data: block.Data,
			MIMEType: block.MIMEType, URI: block.URL,
		})
	}
	return json.Marshal(struct {
		Model     string              `json:"model"`
		Input     []geminiInputBlock  `json:"input"`
		Questions map[string]Question `json:"questions"`
	}{model, blocks, questions})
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
		if score >= threshold {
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
