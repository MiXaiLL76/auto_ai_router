package proxy

import (
	"encoding/json"
	"fmt"
	"math/rand"
	"testing"
)

// TestAnalyzeRequestMedia_MatchesDetectMediaNeeds builds many random
// single-key Chat and Responses bodies -- audio, client/server video,
// images, tool definitions, nested tool-result content, in random
// combinations -- and checks that analyzeRequestMedia's mediaNeeds (the
// single-walk, format-aware entry point orchestrator.go now uses) agrees
// with detectMediaNeeds (the original, format-agnostic two-key scan, still
// exercised directly by TestDetectMediaNeeds) on every one of them. Same
// validation virrius's own prototype used (200,000 random bodies against
// detectMediaNeeds).
//
// "Single-key": every generated body carries exactly the one items key its
// format names (messages for Chat, input for Responses), like a real
// request -- never both. detectMediaNeeds scans both keys unconditionally
// where analyzeRequestMedia only reads the format's own key (visionItemsKey),
// so the two deliberately diverge on a body that carries media under the
// other key; TestAnalyzeRequestMedia_IgnoresForeignKeyMedia below pins that
// down on its own, instead of this generator producing bodies that would
// make the fatal-on-mismatch loop below meaningless for the dual-key case.
func TestAnalyzeRequestMedia_MatchesDetectMediaNeeds(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	const n = 20000
	for i := 0; i < n; i++ {
		chat := i%2 == 0
		body, format := randomMediaBody(rng, chat)
		want := detectMediaNeeds(body)
		_, got := analyzeRequestMedia(body, format)
		if got != want {
			t.Fatalf("case %d (chat=%v): analyzeRequestMedia=%+v detectMediaNeeds=%+v\nbody: %s", i, chat, got, want, body)
		}
	}
}

// TestAnalyzeRequestMedia_IgnoresForeignKeyMedia documents and locks in the
// divergence TestAnalyzeRequestMedia_MatchesDetectMediaNeeds's doc comment
// flags: a body carrying media under the key its own format does NOT read
// (e.g. an input array with a video_read_call item on a /v1/chat/completions
// body, which only reads messages) must not change analyzeRequestMedia's
// result -- that media can never reach the request's own converter (it reads
// one key, by the same visionItemsKey rule analyzeInputMedia already used
// before this change), so it is never actually forwarded, and
// analyzeRequestMedia correctly leaves it undetected. detectMediaNeeds, being
// format-agnostic, picks it up regardless (checked here too, so the
// assertion documents the real difference rather than hiding it).
func TestAnalyzeRequestMedia_IgnoresForeignKeyMedia(t *testing.T) {
	rng := rand.New(rand.NewSource(2))
	const n = 5000
	divergedOnce := false
	for i := 0; i < n; i++ {
		chat := i%2 == 0
		ownBody, format := randomMediaBody(rng, chat)
		foreignBody, _ := randomMediaBody(rng, !chat)

		var own, foreign map[string]any
		if err := json.Unmarshal(ownBody, &own); err != nil {
			t.Fatalf("unmarshal own body: %v", err)
		}
		if err := json.Unmarshal(foreignBody, &foreign); err != nil {
			t.Fatalf("unmarshal foreign body: %v", err)
		}
		foreignKey := "input"
		if !chat {
			foreignKey = "messages"
		}
		own[foreignKey] = foreign[foreignKey]
		combined, err := json.Marshal(own)
		if err != nil {
			t.Fatalf("marshal combined body: %v", err)
		}

		wantOwnOnly := detectMediaNeeds(ownBody)
		_, gotCombined := analyzeRequestMedia(combined, format)
		if gotCombined != wantOwnOnly {
			t.Fatalf("case %d (chat=%v): analyzeRequestMedia leaked foreign-key media: combined=%+v own-key-only=%+v\nbody: %s",
				i, chat, gotCombined, wantOwnOnly, combined)
		}

		// detectMediaNeeds is format-agnostic: it reads the foreign key too,
		// so on a case where the foreign body actually carried media,
		// detectMediaNeeds(combined) picks up strictly more than
		// wantOwnOnly -- recorded below to confirm this test exercised a
		// genuine divergence at least once, not just vacuously-equal bodies.
		if detectMediaNeeds(combined) != wantOwnOnly {
			divergedOnce = true
		}
	}
	if !divergedOnce {
		t.Fatal("no case in this run actually carried media under the foreign key -- the random bodies never diverged, so this test proved nothing")
	}
}

// randomMediaPart is one random content-part shape across both wire shapes.
func randomMediaPart(rng *rand.Rand, responses bool) map[string]any {
	choices := []func() map[string]any{
		func() map[string]any { return map[string]any{"type": "text", "text": "hi"} },
		func() map[string]any {
			return map[string]any{"type": "input_audio", "input_audio": map[string]any{"data": "QkFTRTY0", "format": "wav"}}
		},
		func() map[string]any {
			return map[string]any{"type": "video_url", "video_url": map[string]any{"url": "https://example.com/a.mp4"}}
		},
		func() map[string]any {
			return map[string]any{"type": "image_url", "image_url": map[string]any{"url": "https://example.com/a.png"}}
		},
	}
	if responses {
		choices = append(choices,
			func() map[string]any {
				return map[string]any{"type": "input_video", "video_url": "https://example.com/a.mp4"}
			},
			func() map[string]any {
				return map[string]any{"type": "input_image", "image_url": "https://example.com/a.png"}
			},
		)
	} else {
		choices = append(choices,
			func() map[string]any {
				return map[string]any{"type": "video", "source": map[string]any{"type": "url", "url": "https://example.com/a.mp4"}}
			},
		)
	}
	part := choices[rng.Intn(len(choices))]()
	// Occasionally nest the same shape of content one level deeper (tool_result).
	if rng.Intn(4) == 0 {
		part["content"] = []any{randomMediaPart(rng, responses)}
	}
	return part
}

// randomMediaBody builds one random Chat or Responses body: a few messages or
// input items, each with a few random content parts, plus an optional
// video_read tool and an optional top-level input_audio item (Responses only).
func randomMediaBody(rng *rand.Rand, chat bool) ([]byte, visionBodyFormat) {
	numItems := 1 + rng.Intn(4)
	items := make([]any, 0, numItems)
	for i := 0; i < numItems; i++ {
		numParts := 1 + rng.Intn(3)
		parts := make([]any, 0, numParts)
		for j := 0; j < numParts; j++ {
			parts = append(parts, randomMediaPart(rng, !chat))
		}
		item := map[string]any{"role": "user", "content": parts}
		if !chat && rng.Intn(5) == 0 {
			// A function_call_output item: audio in "output" is toolOutputAudio.
			item = map[string]any{"type": "function_call_output", "call_id": "c", "output": parts}
		}
		if !chat && rng.Intn(6) == 0 {
			// A top-level input_audio item instead of a message.
			item = map[string]any{"type": "input_audio", "audio_url": "data:audio/wav;base64,QkFTRTY0"}
		}
		if !chat && rng.Intn(8) == 0 {
			execs := []string{"", "client", "server"}
			item = map[string]any{"type": "video_read_call", "call_id": "c", "execution": execs[rng.Intn(3)], "video_id": "v"}
		}
		items = append(items, item)
	}
	root := map[string]any{"model": "m"}
	format := visionFormatChat
	if chat {
		root["messages"] = items
	} else {
		root["input"] = items
		format = visionFormatResponses
	}
	if rng.Intn(3) == 0 {
		execs := []string{"", "client", "server"}
		root["tools"] = []any{map[string]any{"type": "video_read", "execution": execs[rng.Intn(3)]}}
	}
	body, err := json.Marshal(root)
	if err != nil {
		panic(fmt.Sprintf("marshal: %v", err))
	}
	return body, format
}
