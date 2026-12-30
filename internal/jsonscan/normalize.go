package jsonscan

import "unicode/utf8"

// Normalize scans body and repairs what would make its text ambiguous, so that
// everyone who reads it afterwards needs only one way to do it:
//
//   - words are written as text, not as \u0061 escapes (see HasEscapedASCII);
//   - strings are valid UTF-8, one U+FFFD per invalid byte, as encoding/json
//     decodes them;
//   - each top-level name occurs once, the last value winning, as in a decode.
//
// The result is the same JSON value. A body with none of this, nearly every
// one, is returned as it is, not copied. It returns false for anything that is
// not one valid JSON object.
func Normalize(body []byte) (*Top, bool) {
	top, ok := ScanTop(body)
	if !ok {
		return nil, false
	}
	clean, changed := body, false
	if top.escapedASCII {
		clean, changed = unescapeWords(clean), true
	}
	if !utf8.Valid(clean) {
		clean, changed = repairUTF8(clean), true
	}
	if changed {
		if top, ok = ScanTop(clean); !ok {
			return nil, false
		}
	}
	if top.HasDuplicates() || top.HasEscapedNames() {
		top = top.RewriteTop()
	}
	return top, true
}

// unescapeWords writes the escapes HasEscapedASCII reports as the characters
// they stand for. body is valid JSON.
func unescapeWords(body []byte) []byte {
	out := make([]byte, 0, len(body))
	for i := 0; i < len(body); {
		if body[i] != '\\' {
			out = append(out, body[i])
			i++
			continue
		}
		if body[i+1] == 'u' && body[i+2] == '0' && body[i+3] == '0' && isEscapedWordByte(body[i+4], body[i+5]) {
			out = append(out, hexValue(body[i+4])<<4|hexValue(body[i+5]))
			i += 6
			continue
		}
		out = append(out, body[i], body[i+1])
		i += 2
	}
	return out
}

func hexValue(c byte) byte {
	if isDigit(c) {
		return c - '0'
	}
	return c | 0x20 - 'a' + 10
}

func repairUTF8(body []byte) []byte {
	out := make([]byte, 0, len(body)+16)
	for len(body) > 0 {
		r, size := utf8.DecodeRune(body)
		out = utf8.AppendRune(out, r)
		body = body[size:]
	}
	return out
}
