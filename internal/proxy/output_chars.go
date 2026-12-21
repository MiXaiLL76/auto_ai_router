package proxy

// The answer's length in characters, for the spend log's output_chars.
//
// A stream's length comes from the completion accumulator, which already holds
// the answer text (see completionTokenAccumulator.OutputChars). A buffered
// response has no such accumulator, so its body is read here -- once, at log
// time, from the body the client is about to receive.

import (
	"encoding/json"
	"unicode/utf8"

	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
)

// outputCharsFromBody returns the length in characters of the answer text in a
// buffered response body: Chat Completions (choices[].message.content or a
// legacy choices[].text), Messages (content[].text) or Responses API
// (output[].content[].text). Zero for a body of none of those shapes, or one
// that does not decode.
func outputCharsFromBody(body []byte, endpoint string) int {
	if len(body) == 0 {
		return 0
	}
	switch endpoint {
	case "/v1/messages":
		return messagesOutputChars(body)
	case "/v1/responses":
		return responsesOutputChars(body)
	default:
		return chatOutputChars(body)
	}
}

func chatOutputChars(body []byte) int {
	var resp struct {
		Choices []struct {
			Text    string `json:"text"`
			Message struct {
				Content          json.RawMessage `json:"content"`
				ReasoningContent string          `json:"reasoning_content"`
				// reasoning is the second spelling OpenAI-compatible providers
				// use (OpenRouter, vLLM, Ollama); the streaming accumulator reads
				// both through converterutil.ReasoningText, and a buffered
				// answer must count the same text as its streamed equivalent.
				Reasoning string `json:"reasoning"`
			} `json:"message"`
		} `json:"choices"`
	}
	if json.Unmarshal(body, &resp) != nil {
		return 0
	}
	total := 0
	for _, choice := range resp.Choices {
		total += utf8.RuneCountInString(choice.Text)
		total += contentTextChars(choice.Message.Content)
		total += utf8.RuneCountInString(converterutil.ReasoningText(choice.Message.ReasoningContent, choice.Message.Reasoning))
	}
	return total
}

func messagesOutputChars(body []byte) int {
	var resp struct {
		Content []struct {
			Type     string `json:"type"`
			Text     string `json:"text"`
			Thinking string `json:"thinking"`
		} `json:"content"`
	}
	if json.Unmarshal(body, &resp) != nil {
		return 0
	}
	total := 0
	for _, block := range resp.Content {
		switch block.Type {
		case "text":
			total += utf8.RuneCountInString(block.Text)
		case "thinking":
			total += utf8.RuneCountInString(block.Thinking)
		}
	}
	return total
}

func responsesOutputChars(body []byte) int {
	var resp struct {
		OutputText string `json:"output_text"`
		Output     []struct {
			Type    string `json:"type"`
			Content []struct {
				Type    string `json:"type"`
				Text    string `json:"text"`
				Refusal string `json:"refusal"`
			} `json:"content"`
			Summary []struct {
				Text string `json:"text"`
			} `json:"summary"`
		} `json:"output"`
	}
	if json.Unmarshal(body, &resp) != nil {
		return 0
	}
	// output_text is an aggregate the Responses API repeats beside the
	// detailed output[] -- the same answer, not more text. It is a fallback
	// for a body that carries only the aggregate, never summed with it.
	if len(resp.Output) == 0 {
		return utf8.RuneCountInString(resp.OutputText)
	}
	total := 0
	for _, item := range resp.Output {
		for _, content := range item.Content {
			total += utf8.RuneCountInString(content.Text)
			total += utf8.RuneCountInString(content.Refusal)
		}
		for _, summary := range item.Summary {
			total += utf8.RuneCountInString(summary.Text)
		}
	}
	return total
}

// contentTextChars is the text of a Chat message's content, which is either a
// string or an array of parts carrying "text".
func contentTextChars(raw json.RawMessage) int {
	if len(raw) == 0 {
		return 0
	}
	var text string
	if json.Unmarshal(raw, &text) == nil {
		return utf8.RuneCountInString(text)
	}
	var parts []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	if json.Unmarshal(raw, &parts) != nil {
		return 0
	}
	total := 0
	for _, part := range parts {
		total += utf8.RuneCountInString(part.Text)
	}
	return total
}
