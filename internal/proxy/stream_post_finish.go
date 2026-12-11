package proxy

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"mime"
	"net/http"
	"slices"
)

// sseEventBuffer reassembles the SSE events of a stream read in chunks: an
// event ends at an empty line. It holds the incomplete rest and remembers how
// far it has scanned, so an event split over many reads is scanned once.
type sseEventBuffer struct {
	pending []byte
	scan    int
	line    int
}

// next passes each event chunk completes to each, in order, and returns what
// each returned. The incomplete rest is held for the next call; final passes
// it on as the last event.
func (b *sseEventBuffer) next(chunk []byte, final bool, each func(event []byte) []byte) []byte {
	b.pending = append(b.pending, chunk...)
	var output []byte
	eventStart := 0
	for b.scan < len(b.pending) {
		next := bytes.IndexByte(b.pending[b.scan:], '\n')
		if next < 0 {
			b.scan = len(b.pending)
			break
		}
		end := b.scan + next
		if len(bytes.TrimSuffix(b.pending[b.line:end], []byte("\r"))) == 0 {
			output = append(output, each(b.pending[eventStart:end+1])...)
			eventStart = end + 1
		}
		b.scan = end + 1
		b.line = b.scan
	}
	if final {
		output = append(output, each(b.pending[eventStart:])...)
		*b = sseEventBuffer{}
		return output
	}
	if eventStart > 0 {
		b.pending = b.pending[:copy(b.pending, b.pending[eventStart:])]
		b.scan -= eventStart
		b.line -= eventStart
	}
	return output
}

// sseEventData returns the data of one SSE event: its data lines joined by
// newlines, as the SSE format defines it, with surrounding whitespace
// trimmed.
func sseEventData(event []byte) []byte {
	var data []byte
	lines := 0
	for line := range bytes.SplitSeq(event, []byte("\n")) {
		value, ok := bytes.CutPrefix(line, []byte("data:"))
		if !ok {
			continue
		}
		value = bytes.TrimPrefix(bytes.TrimSuffix(value, []byte("\r")), []byte(" "))
		switch lines {
		case 0:
			data = value
		case 1:
			// One buffer for the rest, so joining stays linear.
			data = append(make([]byte, 0, len(event)), data...)
			fallthrough
		default:
			data = append(append(data, '\n'), value...)
		}
		lines++
	}
	return bytes.TrimSpace(data)
}

// withSSEEventData returns event with its data replaced by data, one data
// line per line of data, in place of the first data line; its other fields
// and framing are kept.
func withSSEEventData(event, data []byte) []byte {
	var output []byte
	replaced := false
	for line := range bytes.SplitAfterSeq(event, []byte("\n")) {
		if !bytes.HasPrefix(line, []byte("data:")) {
			output = append(output, line...)
		} else if !replaced {
			ending := line[len(bytes.TrimRight(line, "\r\n")):]
			for i, dataLine := range bytes.Split(data, []byte("\n")) {
				if i > 0 {
					output = append(output, ending...)
				}
				output = append(output, "data: "...)
				output = append(output, dataLine...)
			}
			output = append(output, ending...)
			replaced = true
		}
	}
	return output
}

// chatPostFinishFilter holds an incomplete SSE event and tracks which choices
// have finished in this response.
type chatPostFinishFilter struct {
	events  sseEventBuffer
	choices map[int]chatPostFinishChoice
	report  func(int, string, []string)
}

type chatPostFinishChoice struct {
	reason   string
	reported bool
}

func (p *Proxy) newChatPostFinishFilter(ctx context.Context, headers http.Header, endpoint string, status int, model string, logCtx *RequestLogContext) *chatPostFinishFilter {
	if endpoint != "/v1/chat/completions" || status < http.StatusOK || status >= http.StatusMultipleChoices {
		return nil
	}
	mediaType, _, err := mime.ParseMediaType(headers.Get("Content-Type"))
	if err != nil || mediaType != "text/event-stream" {
		return nil
	}
	headers.Del("Content-Length")
	dropRepresentationIntegrityHeaders(headers)
	return &chatPostFinishFilter{
		choices: make(map[int]chatPostFinishChoice),
		report: func(index int, reason string, fields []string) {
			p.logger.WarnContext(ctx, "Dropped choice after finish_reason in Chat Completions stream",
				"request_id", logContextRequestID(logCtx), "model", clientVisibleResponseModel(logCtx, model),
				"choice_index", index, "finish_reason", reason, "late_fields", fields)
		},
	}
}

func (f *chatPostFinishFilter) filter(chunk []byte, final bool) []byte {
	if f == nil {
		return chunk
	}
	return f.events.next(chunk, final, f.filterEvent)
}

func (f *chatPostFinishFilter) filterEvent(event []byte) []byte {
	payload := sseEventData(event)
	if len(payload) == 0 || payload[0] != '{' {
		return event
	}

	var body map[string]json.RawMessage
	var choices []json.RawMessage
	if json.Unmarshal(payload, &body) != nil || json.Unmarshal(body["choices"], &choices) != nil {
		return event
	}
	kept := choices[:0]
	// Commit finishes after the event so the records in the terminal event
	// itself are preserved.
	var finished []int
	for _, raw := range choices {
		var choice map[string]json.RawMessage
		var index *int
		if json.Unmarshal(raw, &choice) != nil || json.Unmarshal(choice["index"], &index) != nil || index == nil {
			kept = append(kept, raw)
			continue
		}
		choiceIndex := *index
		state := f.choices[choiceIndex]
		if state.reason != "" && !slices.Contains(finished, choiceIndex) {
			if !state.reported {
				f.report(choiceIndex, state.reason, lateChoiceFields(choice))
				state.reported = true
				f.choices[choiceIndex] = state
			}
			continue
		}
		if state.reason == "" {
			var reason string
			if json.Unmarshal(choice["finish_reason"], &reason) == nil && reason != "" {
				f.choices[choiceIndex] = chatPostFinishChoice{reason: reason}
				finished = append(finished, choiceIndex)
			}
		}
		kept = append(kept, raw)
	}
	usage := body["usage"]
	hasError := hasSSEValue(body["error"])
	splitUsage := len(finished) > 0 && hasSSEValue(usage) && !hasError
	if len(kept) == len(choices) && !splitUsage {
		return event
	}
	if len(kept) == 0 && !hasSSEValue(usage) && !hasError {
		return nil
	}

	body["choices"], _ = json.Marshal(kept)
	if splitUsage {
		delete(body, "usage")
	}
	filtered, _ := json.Marshal(body)
	output := withSSEEventData(event, filtered)
	if splitUsage {
		usageChunk := map[string]json.RawMessage{"choices": json.RawMessage("[]"), "usage": usage}
		for _, field := range []string{"id", "object", "created", "model", "system_fingerprint", "service_tier"} {
			if value, ok := body[field]; ok {
				usageChunk[field] = value
			}
		}
		stats, _ := json.Marshal(usageChunk)
		if !bytes.HasSuffix(output, []byte("\n\n")) && !bytes.HasSuffix(output, []byte("\n\r\n")) {
			// An EOF tail may have no event delimiter.
			ending := []byte("\n\n")
			if bytes.HasSuffix(output, []byte("\n")) {
				ending = ending[:1]
			}
			output = append(output, ending...)
		}
		output = append(output, "data: "...)
		output = append(output, stats...)
		output = append(output, "\n\n"...)
	}
	return output
}

func hasSSEValue(value json.RawMessage) bool {
	return len(value) != 0 && !bytes.Equal(value, []byte("null"))
}

func lateChoiceFields(choice map[string]json.RawMessage) []string {
	var delta map[string]json.RawMessage
	_ = json.Unmarshal(choice["delta"], &delta)
	fields := make([]string, 0, len(choice)+len(delta))
	for field := range choice {
		switch field {
		case "index":
		case "delta":
			for name := range delta {
				fields = append(fields, name)
			}
		default:
			fields = append(fields, field)
		}
	}
	slices.Sort(fields)
	return fields
}

type chatPostFinishWriter struct {
	dst    io.Writer
	filter *chatPostFinishFilter
}

func (w chatPostFinishWriter) Write(chunk []byte) (int, error) {
	if data := w.filter.filter(chunk, false); len(data) > 0 {
		if _, err := w.dst.Write(data); err != nil {
			return 0, err
		}
	}
	return len(chunk), nil
}
