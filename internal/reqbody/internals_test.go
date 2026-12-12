package reqbody

import (
	"bytes"
	"encoding/json"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"runtime"
	"strings"
	"testing"
	"weak"
)

func TestFieldMatchesRawMessage(t *testing.T) {
	docs := []string{string(agentBody())}
	for _, tc := range indexCases {
		docs = append(docs, tc.in)
	}
	many, _ := manyMembers(lookupThreshold * 4)
	docs = append(docs, many)
	for _, doc := range docs {
		var raw map[string]json.RawMessage
		noErr(t, json.Unmarshal([]byte(doc), &raw))
		b := mustFrom(t, doc)
		if len(names(b)) != len(raw) {
			t.Fatalf("names %d, encoding/json %d", len(names(b)), len(raw))
		}
		for name, want := range raw {
			if got, ok := b.Field(name); !ok || !bytes.Equal(got, want) {
				t.Fatalf("Field(%q) = %.40q, %v; encoding/json %.40q", name, got, ok, want)
			}
		}
	}
}

func TestCloneCopyOnWrite(t *testing.T) {
	base := mustFrom(t, `{"model":"a","n":1,"m":[1]}`)
	noErr(t, base.SetString("model", "b"))
	c := base.Clone()
	if &c.edits[0] != &base.edits[0] {
		t.Fatalf("Clone copied the edit list")
	}
	noErr(t, c.Set("n", jsontext.Value("2")))
	if &c.edits[0] == &base.edits[0] {
		t.Fatalf("an edit of a clone did not copy the edit list")
	}
	c2 := base.Clone()
	base.Delete("m")
	for _, tc := range []struct {
		b    *Body
		want string
	}{
		{base, `{"model":"b","n":1}`},
		{c, `{"model":"b","n":2,"m":[1]}`},
		{c2, `{"model":"b","n":1,"m":[1]}`},
	} {
		if got := string(checkOutput(t, tc.b)); got != tc.want {
			t.Errorf("view = %s, want %s", got, tc.want)
		}
	}
	e := mustFrom(t, `{"a":1}`)
	noErr(t, e.Set("x", jsontext.Value("1")))
	e.Delete("x")
	e1 := e.Clone()
	noErr(t, e.Set("y", jsontext.Value("2")))
	noErr(t, e1.Set("z", jsontext.Value("3")))
	if got, got1 := string(e.Bytes()), string(e1.Bytes()); got != `{"a":1,"y":2}` || got1 != `{"a":1,"z":3}` {
		t.Fatalf("views sharing an empty edit list: %s and %s", got, got1)
	}
}

func TestSetEqualValueIsNoEdit(t *testing.T) {
	const in = `{"model":"a","n":1}`
	b := mustFrom(t, in)
	noErr(t, b.SetString("model", "a"))
	noErr(t, b.Set("n", jsontext.Value(" 1 ")))
	if b.Edited() {
		t.Fatalf("setting equal values edited the body")
	}
	noErr(t, b.SetString("model", "b"))
	noErr(t, b.SetString("model", "a"))
	if out := b.Bytes(); b.Edited() || string(out) != in || len(b.edits) != 0 {
		t.Fatalf("restoring the original value left an edit: %s", out)
	}
	noErr(t, b.Set("x", jsontext.Value("1")))
	noErr(t, b.Set("x", jsontext.Value("1")))
	if got := string(b.Bytes()); got != `{"model":"a","n":1,"x":1}` || len(b.edits) != 1 {
		t.Fatalf("output %s, %d edits", got, len(b.edits))
	}
}

func TestLookupTable(t *testing.T) {
	var sb strings.Builder
	sb.WriteByte('{')
	var want []string
	for i := range lookupThreshold * 3 {
		name := fmt.Sprintf("k%d", i)
		switch i % 10 {
		case 3:
			name = fmt.Sprintf("q\"%d", i)
		case 7:
			name = fmt.Sprintf("n\n%d", i)
		}
		if i > 0 {
			sb.WriteByte(',')
		}
		sb.Write(must(jsontext.AppendQuote(nil, name)))
		fmt.Fprintf(&sb, ":%d", i)
		want = append(want, name)
	}
	sb.WriteByte('}')
	in := sb.String()
	for _, b := range []*Body{FromBytes([]byte(in), nil), mustFrom(t, `{}`).Derive([]byte(in))} {
		if !b.Valid() || b.buf.table == nil {
			t.Fatalf("Valid %v, table %v", b.Valid(), b.buf.table != nil)
		}
		for i, name := range want {
			if got, ok := b.Field(name); !ok || string(got) != fmt.Sprint(i) {
				t.Fatalf("Field(%q) = %s, %v", name, got, ok)
			}
		}
		for _, name := range []string{"k", "k1000", `q"4`, "n\n3", ""} {
			if b.Has(name) {
				t.Fatalf("Has(%q) = true", name)
			}
		}
		noErr(t, b.Set(want[13], jsontext.Value(`"x"`)))
		b.Delete(want[17])
		checkOutput(t, b)
	}
	dup := mustFrom(t, `{}`).Derive([]byte(in[:len(in)-1] + `,"k5":0}`))
	if dup.Valid() {
		t.Fatalf("derived body with a duplicate name among many is valid")
	}
}

// naiveIdentEscape is a reference for hasIdentEscape: every backslash in order.
func naiveIdentEscape(data []byte) bool {
	for i := 0; i < len(data); i++ {
		if data[i] != '\\' {
			continue
		}
		if i+5 < len(data) && data[i+1] == 'u' && data[i+2] == '0' && data[i+3] == '0' {
			hi, lo := unhex(data[i+4]), unhex(data[i+5])
			if hi >= 0 && lo >= 0 && isIdent(byte(hi<<4|lo)) {
				return true
			}
		}
		i++
	}
	return false
}

func TestHasIdentEscape(t *testing.T) {
	b64 := strings.Repeat("u0Au00x0u", 2000)
	zeros := strings.Repeat("0,", 3000)
	text := strings.Repeat(`a \"q\" \n \\ `, 500)
	for _, tc := range []struct {
		in   string
		want bool
	}{
		{`{"a":"x"}`, false},
		{`{"a":"\u0041"}`, true},
		{`{"\u005f":1}`, true},
		{`{"a":"\\u0041"}`, false},
		{`{"a":"\\\u0041"}`, true},
		{`{"a":"\\\\u0041"}`, false},
		{`{"a":"\u003c\u0026\u00e9\u001f\u0060\u007b"}`, false},
		{`{"a":"\u0040\u005b\u0030\u0039"}`, true},
		{`{"a":"u0041 \u004"}`, false},
		{`{"a":"` + b64 + `"}`, false},
		{`{"a":"` + b64 + `\u007a"}`, true},
		{`{"a":[` + zeros + `0],"b":"\u0061"}`, true},
		{`{"a":[` + zeros + `0],"b":"\u00610"}`, true},
		{`{"a":"` + text + `"}`, false},
		{`{"a":"` + text + `\u0039"}`, true},
		{`"\u0041"`, true},
		{`\u0041`, true},
		{``, false},
	} {
		got := hasIdentEscape([]byte(tc.in))
		if got != tc.want || got != naiveIdentEscape([]byte(tc.in)) {
			t.Errorf("hasIdentEscape(%.60q) = %v, want %v", tc.in, got, tc.want)
		}
	}
	if hasIdentEscape(agentBody()) || naiveIdentEscape(agentBody()) {
		t.Errorf("agent body has identifier escapes")
	}
}

func TestCommitWithOpenReader(t *testing.T) {
	lim := NewLimiter(0, nil)
	b := FromBytes(bytes.Clone(agentBody()), lim)
	v := b.Clone()
	noErr(t, v.SetString("model", "model-a"))
	ref := FromBytes(bytes.Clone(agentBody()), nil)
	noErr(t, ref.SetString("model", "model-a"))
	want := ref.Bytes()

	req, _ := http.NewRequest(http.MethodPost, "http://example.com/v1/chat/completions", nil)
	noErr(t, v.AttachTo(req))
	head := make([]byte, 1000)
	_, err := io.ReadFull(req.Body, head)
	noErr(t, err)
	b.Commit()
	if lim.InFlight() != 0 || !v.Released() {
		t.Fatalf("after Commit: InFlight %d, Released %v", lim.InFlight(), v.Released())
	}
	if got := append(head, readAllOrFail(t, req.Body)...); !bytes.Equal(got, want) {
		t.Fatalf("reader opened before Commit gave %d bytes, want %d", len(got), len(want))
	}
	if _, err := req.GetBody(); !errors.Is(err, ErrReleased) {
		t.Fatalf("GetBody after Commit = %v", err)
	}

	var got []byte
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got, _ = io.ReadAll(r.Body)
	}))
	defer srv.Close()
	b2 := FromBytes(bytes.Clone(agentBody()), lim)
	v2 := b2.Clone()
	noErr(t, v2.SetString("model", "model-a"))
	req2, _ := http.NewRequest(http.MethodPost, srv.URL, nil)
	noErr(t, v2.AttachTo(req2))
	b2.Commit()
	resp, err := srv.Client().Do(req2)
	noErr(t, err)
	_ = resp.Body.Close()
	if !bytes.Equal(got, want) || lim.InFlight() != 0 {
		t.Fatalf("server got %d bytes, want %d; InFlight %d", len(got), len(want), lim.InFlight())
	}
}

func TestHoldPinsLaterBuffers(t *testing.T) {
	lim := NewLimiter(0, nil)
	b := FromBytes([]byte(`{"model":"a","n":1}`), lim)
	root := lim.InFlight()
	v := b.Clone()
	noErr(t, v.SetString("model", "b"))
	unhold := v.Hold()
	flat := v.Bytes()
	big := `"` + strings.Repeat("x", largeValue) + `"`
	noErr(t, v.Set("big", jsontext.Value(big)))
	b.Commit()
	if v.Released() || lim.InFlight() < root+int64(len(flat))+largeValue {
		t.Fatalf("held view after Commit: Released %v, InFlight %d", v.Released(), lim.InFlight())
	}
	if got := string(checkOutput(t, v)); got != `{"model":"b","n":1,"big":`+big+`}` {
		t.Fatalf("held view = %.40s", got)
	}
	unhold()
	if !v.Released() || lim.InFlight() != 0 {
		t.Fatalf("last unhold: Released %v, InFlight %d", v.Released(), lim.InFlight())
	}
	b.Release()
	if lim.InFlight() != 0 {
		t.Fatalf("InFlight = %d after Release", lim.InFlight())
	}
}

// committedViews reads a body, derives a buffer and commits; it returns the views and weak pointers to both buffers.
func committedViews(t *testing.T, lim *Limiter) (views []*Body, client, derived weak.Pointer[byte]) {
	body := agentBody()
	b, err := Read(bytes.NewReader(body), int64(len(body)), 1<<30, lim)
	noErr(t, err)
	client = weak.Make(&b.buf.data[0])
	d := b.Derive(bytes.Repeat([]byte(" "), 1<<20))
	derived = weak.Make(&d.buf.data[0])
	proxy := b.Clone()
	noErr(t, proxy.SetString("model", "model-a"))
	readAllOrFail(t, mustReader(t, proxy))
	if !proxy.Contains(`"model-a"`) || proxy.Len() <= 0 {
		t.Fatalf("proxy view lost its edit")
	}
	b.Commit()
	return []*Body{b, d, proxy}, client, derived
}

func TestCommitDropsBuffers(t *testing.T) {
	lim := NewLimiter(0, nil)
	views, client, derived := committedViews(t, lim)
	runtime.GC()
	runtime.GC()
	if client.Value() != nil || derived.Value() != nil {
		t.Fatalf("buffers alive after Commit: client %v, derived %v", client.Value() != nil, derived.Value() != nil)
	}
	if lim.InFlight() != 0 {
		t.Fatalf("InFlight = %d", lim.InFlight())
	}
	for _, v := range views {
		if !v.Released() {
			t.Fatalf("view not released")
		}
	}
	runtime.KeepAlive(views)
}

// countingReader counts the bytes read through it.
type countingReader struct {
	r io.Reader
	n int
}

func (c *countingReader) Read(p []byte) (int, error) {
	n, err := c.r.Read(p)
	c.n += n
	return n, err
}

func TestReadRefusesPipeUnread(t *testing.T) {
	lim := NewLimiter(100, nil)
	held := FromBytes(make([]byte, 60), lim)
	for _, tc := range []struct {
		cl   int64
		max  int64
		want error
	}{{101, 100, ErrTooLarge}, {50, 1000, ErrOverloaded}} {
		pr, pw := io.Pipe()
		wrote := make(chan int)
		go func() {
			n, _ := pw.Write(make([]byte, tc.cl))
			wrote <- n
		}()
		cr := &countingReader{r: pr}
		if _, err := Read(cr, tc.cl, tc.max, lim); !errors.Is(err, tc.want) {
			t.Fatalf("Read(cl %d, max %d) = %v, want %v", tc.cl, tc.max, err, tc.want)
		}
		_ = pr.CloseWithError(io.ErrClosedPipe)
		if n := <-wrote; n != 0 || cr.n != 0 {
			t.Fatalf("Read consumed %d bytes before refusing (writer saw %d)", cr.n, n)
		}
	}
	held.Release()
	if lim.InFlight() != 0 {
		t.Fatalf("InFlight = %d", lim.InFlight())
	}
}

func TestReadAllocs(t *testing.T) {
	if debugRelease {
		t.Skip("release stacks allocate under reqbodydebug")
	}
	body := agentBody()
	lim := NewLimiter(0, nil)
	rd := bytes.NewReader(body)
	allocs := testing.AllocsPerRun(20, func() {
		rd.Reset(body)
		b, err := Read(rd, int64(len(body)), 1<<30, lim)
		if err != nil || !b.Valid() {
			t.Fatalf("Read: %v", err)
		}
		b.Release()
	})
	if allocs > 3 {
		t.Fatalf("Read allocates %v times per body", allocs)
	}
}

func TestReaderDoesNotCopy(t *testing.T) {
	b := FromBytes(bytes.Clone(agentBody()), nil)
	noErr(t, b.SetString("model", "model-a"))
	noErr(t, b.Set("stream_options", jsontext.Value(`{"include_usage":false}`)))
	b.Delete("user")
	buf := make([]byte, 32<<10)
	const runs = 20
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	for range runs {
		r := mustReader(t, b)
		if _, err := io.CopyBuffer(io.Discard, struct{ io.Reader }{r}, buf); err != nil {
			t.Fatal(err)
		}
		r = mustReader(t, b)
		if _, err := io.Copy(io.Discard, r); err != nil {
			t.Fatal(err)
		}
	}
	runtime.ReadMemStats(&after)
	if perRun := (after.TotalAlloc - before.TotalAlloc) / runs; perRun > 64<<10 {
		t.Fatalf("two Reader passes allocate %d bytes for a %d-byte body", perRun, b.Len())
	}
}
