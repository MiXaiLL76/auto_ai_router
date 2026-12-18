package jsonscan

// SpliceArray returns body with body[offset:offset+n] replaced by a JSON array
// of elements, in a single allocation.
func SpliceArray(body []byte, offset, n int, elements [][]byte) []byte {
	size := len(body) - n + 2
	for _, e := range elements {
		size += len(e) + 1
	}
	out := make([]byte, 0, size)
	out = append(out, body[:offset]...)
	out = append(out, '[')
	for i, e := range elements {
		if i > 0 {
			out = append(out, ',')
		}
		out = append(out, e...)
	}
	out = append(out, ']')
	return append(out, body[offset+n:]...)
}
