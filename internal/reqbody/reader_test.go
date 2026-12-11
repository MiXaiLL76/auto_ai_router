package reqbody

import (
	"bytes"
	"encoding/json/jsontext"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestReaderCloseDuringRead(t *testing.T) {
	b := FromBytes(bytes.Clone(agentBody()), nil)
	noErr(t, b.SetString("model", "model-a"))
	for range 50 {
		r := mustReader(t, b)
		started := make(chan struct{})
		done := make(chan error, 1)
		go func() {
			p := make([]byte, 512)
			_, err := r.Read(p)
			close(started)
			for err == nil {
				_, err = r.Read(p)
			}
			done <- err
		}()
		<-started
		noErr(t, r.Close())
		if err := <-done; !errors.Is(err, errReaderClosed) && err != io.EOF {
			t.Fatalf("Read next to Close = %v", err)
		}
	}
}

func TestAttachToHTTP2EarlyResponse(t *testing.T) {
	srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusRequestEntityTooLarge)
	}))
	srv.EnableHTTP2 = true
	srv.StartTLS()
	defer srv.Close()
	b := FromBytes(bytes.Clone(agentBody()), nil)
	noErr(t, b.SetString("model", "model-a"))
	for range 20 {
		req, _ := http.NewRequest(http.MethodPost, srv.URL+"/v1/chat/completions", nil)
		noErr(t, b.AttachTo(req))
		resp, err := srv.Client().Do(req)
		noErr(t, err)
		_ = resp.Body.Close()
		if resp.ProtoMajor != 2 || resp.StatusCode != http.StatusRequestEntityTooLarge {
			t.Fatalf("response %s %d", resp.Proto, resp.StatusCode)
		}
	}
}

type closingWriter struct {
	r io.Closer
	n int
}

func (w *closingWriter) Write(p []byte) (int, error) {
	w.n += len(p)
	_ = w.r.Close()
	return len(p), nil
}

func TestReaderCloseDuringWriteTo(t *testing.T) {
	b := mustFrom(t, `{"a":1,"b":2}`)
	noErr(t, b.Set("a", jsontext.Value("3")))
	r := mustReader(t, b).(*reader)
	w := &closingWriter{r: r}
	n, err := r.WriteTo(w)
	if !errors.Is(err, errReaderClosed) || n != int64(w.n) || r.chunks != nil {
		t.Fatalf("WriteTo next to Close = %d, %v; chunks %d", n, err, len(r.chunks))
	}
}
