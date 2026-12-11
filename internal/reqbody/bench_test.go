package reqbody

import (
	"bytes"
	"compress/gzip"
	"encoding/json"
	"encoding/json/jsontext"
	"io"
	"os"
	"sync"
	"testing"
)

var agentBody = sync.OnceValue(func() []byte {
	f, err := os.Open("testdata/agent300k-openai.json.gz")
	if err != nil {
		panic(err)
	}
	defer func() { _ = f.Close() }()
	zr, err := gzip.NewReader(f)
	if err != nil {
		panic(err)
	}
	return must(io.ReadAll(zr))
})

func newAgentBody(b *testing.B) *Body {
	body := FromBytes(agentBody(), nil)
	if !body.Valid() {
		b.Fatal("agent body is not valid")
	}
	return body
}

func TestAgentBody(t *testing.T) {
	buf := agentBody()
	b := FromBytes(buf, nil)
	ref, err := decodeV1(buf)
	if err != nil {
		t.Fatal(err)
	}
	if !b.Valid() || b.Anomaly() != 0 || len(names(b)) != len(ref) || !b.Has("messages") {
		t.Fatalf("names = %q, Anomaly = %b", names(b), b.Anomaly())
	}
	noErr(t, b.SetString("model", "other"))
	b.Delete("user")
	noErr(t, b.Set("stream", jsontext.Value("false")))
	checkOutput(t, b)
}

func BenchmarkRead(b *testing.B) {
	buf := agentBody()
	lim := NewLimiter(0, nil)
	rd := bytes.NewReader(buf)
	b.SetBytes(int64(len(buf)))
	b.ReportAllocs()
	for b.Loop() {
		rd.Reset(buf)
		body, err := Read(rd, int64(len(buf)), 1<<30, lim)
		if err != nil {
			b.Fatal(err)
		}
		body.Release()
	}
}

func BenchmarkFromBytes(b *testing.B) {
	buf := agentBody()
	b.SetBytes(int64(len(buf)))
	b.ReportAllocs()
	for b.Loop() {
		FromBytes(buf, nil).Release()
	}
}

func BenchmarkReadCanonicalize(b *testing.B) {
	buf := agentBody()
	buf = append(buf[:len(buf)-1:len(buf)-1], []byte(`,"model":"dup","bad":"`+"\xff"+`"}`)...)
	b.SetBytes(int64(len(buf)))
	b.ReportAllocs()
	for b.Loop() {
		body := FromBytes(buf, nil)
		if body.Anomaly() != DuplicateNames|InvalidUTF8 {
			b.Fatal(body.Anomaly())
		}
		body.Release()
	}
}

// BenchmarkField does four lookups per op.
func BenchmarkField(b *testing.B) {
	body := newAgentBody(b)
	b.ReportAllocs()
	for b.Loop() {
		for _, name := range []string{"model", "stream", "max_tokens", "messages"} {
			if _, ok := body.Field(name); !ok {
				b.Fatal(name)
			}
		}
	}
}

func BenchmarkSetWriteTo(b *testing.B) {
	body := newAgentBody(b)
	b.SetBytes(int64(len(agentBody())))
	b.ReportAllocs()
	models := [2]string{"model-a", "model-b"}
	i := 0
	for b.Loop() {
		i++
		if err := body.SetString("model", models[i%2]); err != nil {
			b.Fatal(err)
		}
		if err := body.Set("stream_options", jsontext.Value(`{"include_usage":true}`)); err != nil {
			b.Fatal(err)
		}
		r, err := body.Reader()
		if err != nil {
			b.Fatal(err)
		}
		if _, err := r.(io.WriterTo).WriteTo(io.Discard); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkSetReader(b *testing.B) {
	body := newAgentBody(b)
	b.SetBytes(int64(len(agentBody())))
	b.ReportAllocs()
	var dst bytes.Buffer
	dst.Grow(len(agentBody()) + 1024)
	models := [2]string{"model-a", "model-b"}
	i := 0
	for b.Loop() {
		i++
		if err := body.SetString("model", models[i%2]); err != nil {
			b.Fatal(err)
		}
		r, err := body.Reader()
		if err != nil {
			b.Fatal(err)
		}
		dst.Reset()
		if _, err := dst.ReadFrom(io.LimitReader(r, 1<<30)); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkSetBytes(b *testing.B) {
	body := newAgentBody(b)
	b.SetBytes(int64(len(agentBody())))
	b.ReportAllocs()
	models := [2]string{"model-a", "model-b"}
	i := 0
	for b.Loop() {
		i++
		if err := body.SetString("model", models[i%2]); err != nil {
			b.Fatal(err)
		}
		if len(body.Bytes()) == 0 {
			b.Fatal("empty")
		}
	}
}

func BenchmarkBytesUnchanged(b *testing.B) {
	body := newAgentBody(b)
	b.ReportAllocs()
	for b.Loop() {
		if len(body.Bytes()) == 0 {
			b.Fatal("empty")
		}
	}
}

// BenchmarkBaselineUnmarshalRawMap is the encoding/json cost of one decode into map[string]json.RawMessage.
func BenchmarkBaselineUnmarshalRawMap(b *testing.B) {
	buf := agentBody()
	b.SetBytes(int64(len(buf)))
	b.ReportAllocs()
	for b.Loop() {
		var m map[string]json.RawMessage
		if err := json.Unmarshal(buf, &m); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkBaselineIsValid is the cost of strict jsontext validation alone.
func BenchmarkBaselineIsValid(b *testing.B) {
	buf := agentBody()
	b.SetBytes(int64(len(buf)))
	b.ReportAllocs()
	for b.Loop() {
		if !jsontext.Value(buf).IsValid(jsontext.AllowDuplicateNames(true)) {
			b.Fatal("invalid")
		}
	}
}

// BenchmarkBaselineIsValidStrict is strict jsontext validation with duplicate names checked at every depth.
func BenchmarkBaselineIsValidStrict(b *testing.B) {
	buf := agentBody()
	b.SetBytes(int64(len(buf)))
	b.ReportAllocs()
	for b.Loop() {
		if !jsontext.Value(buf).IsValid() {
			b.Fatal("invalid")
		}
	}
}

// BenchmarkReader streams a view with 3 edits to a writer.
func BenchmarkReader(b *testing.B) {
	body := newAgentBody(b)
	noErr(b, body.SetString("model", "model-a"))
	noErr(b, body.Set("stream_options", jsontext.Value(`{"include_usage":false}`)))
	body.Delete("user")
	b.SetBytes(body.Len())
	b.ReportAllocs()
	for b.Loop() {
		r, err := body.Reader()
		if err != nil {
			b.Fatal(err)
		}
		if _, err := io.Copy(io.Discard, r); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkReaderRead reads a view with 3 edits through a 32 KiB buffer.
func BenchmarkReaderRead(b *testing.B) {
	body := newAgentBody(b)
	noErr(b, body.SetString("model", "model-a"))
	noErr(b, body.Set("stream_options", jsontext.Value(`{"include_usage":false}`)))
	body.Delete("user")
	buf := make([]byte, 32<<10)
	b.SetBytes(body.Len())
	b.ReportAllocs()
	for b.Loop() {
		r, err := body.Reader()
		if err != nil {
			b.Fatal(err)
		}
		for {
			if _, err := r.Read(buf); err == io.EOF {
				break
			} else if err != nil {
				b.Fatal(err)
			}
		}
	}
}

// BenchmarkIndex is the top-level index pass with duplicate names checked at every depth and at the top level only.
func BenchmarkIndex(b *testing.B) {
	buf := agentBody()
	for _, tc := range []struct {
		name string
		opts []jsontext.Options
	}{
		{"duplicates-every-depth", nil},
		{"duplicates-top-level", []jsontext.Options{jsontext.AllowDuplicateNames(true)}},
	} {
		b.Run(tc.name, func(b *testing.B) {
			ms := make([]member, 0, lookupThreshold)
			b.SetBytes(int64(len(buf)))
			b.ReportAllocs()
			for b.Loop() {
				var err error
				if ms, _, err = scanObject(buf, ms[:0], tc.opts...); err != nil {
					b.Fatal(err)
				}
				if _, dup := indexNames(buf, ms); dup {
					b.Fatal("dup")
				}
			}
		})
	}
}

// BenchmarkIdentEscape is the escape scan Read runs on every valid body.
func BenchmarkIdentEscape(b *testing.B) {
	buf := agentBody()
	b.SetBytes(int64(len(buf)))
	for b.Loop() {
		if hasIdentEscape(buf) {
			b.Fatal("escape")
		}
	}
}

// BenchmarkCloneEdit clones a view and edits the clone.
func BenchmarkCloneEdit(b *testing.B) {
	base := newAgentBody(b)
	noErr(b, base.SetString("model", "gpt-4o"))
	b.ReportAllocs()
	for b.Loop() {
		c := base.Clone()
		if err := c.SetString("model", "model-a"); err != nil {
			b.Fatal(err)
		}
	}
}
