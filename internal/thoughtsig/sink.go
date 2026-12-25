package thoughtsig

import "sync"

// Sink collects the thought signatures a converted provider response hands to
// the client, for the credential that produced it. The proxy records them
// after the response is delivered successfully: a failed or cut-off attempt
// must not teach the store a mapping the client never received.
type Sink struct {
	mu         sync.Mutex
	credential string
	values     [][]byte
}

// NewSink returns a sink tagged with the credential whose response it observes.
func NewSink(credential string) *Sink {
	return &Sink{credential: credential}
}

// Add records one signature the response carries. Empty signatures (the dummy
// validator, a model without signatures) are ignored.
func (s *Sink) Add(signature []byte) {
	if s == nil || len(signature) == 0 {
		return
	}
	s.mu.Lock()
	s.values = append(s.values, append([]byte(nil), signature...))
	s.mu.Unlock()
}

// Credential is the credential the sink was created for.
func (s *Sink) Credential() string {
	if s == nil {
		return ""
	}
	return s.credential
}

// Signatures returns a copy of the collected signatures, in the order they
// were emitted.
func (s *Sink) Signatures() [][]byte {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([][]byte, len(s.values))
	for i, value := range s.values {
		out[i] = append([]byte(nil), value...)
	}
	return out
}
