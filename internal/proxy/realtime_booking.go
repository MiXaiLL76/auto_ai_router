package proxy

// Asynchronous spend booking for realtime sessions.
//
// A realtime session reports usage from its relay goroutine (on every
// response.done for Qwen, on every turn for Gemini). Writing the spend row
// calls the shared spend pipeline, whose Kafka and LiteLLM queues block for
// up to five seconds when they are full; doing that inline stalls the audio
// relay and, with a handful of sessions, the whole pod. Each session
// therefore hands its booking to a small per-session worker; the worker is
// drained in close(), before the session leaves the registry and before the
// spend sinks are shut down.

// realtimeBookingQueueSize is how many usage reports one session may have
// waiting for the spend sink. A provider reports once per turn/response, so
// 64 covers a long sink stall while keeping the memory per session tiny.
const realtimeBookingQueueSize = 64

type realtimeUsageBooking struct {
	delta  *RequestLogContext
	tokens int
}

// startBookingWorker starts the session's single spend-booking goroutine.
func (s *realtimeSession) startBookingWorker() {
	s.bookingMu.Lock()
	defer s.bookingMu.Unlock()
	if s.bookingCh != nil || s.bookingClosed {
		return
	}
	s.bookingCh = make(chan realtimeUsageBooking, realtimeBookingQueueSize)
	ch := s.bookingCh
	s.bookingWG.Add(1)
	go func() {
		defer s.bookingWG.Done()
		for booking := range ch {
			s.processBooking(booking)
		}
	}()
}

// stopBookingWorker closes the queue and waits until every queued report has
// been written. It is safe to call on a session that never started its
// worker (a session refused before run) and more than once.
func (s *realtimeSession) stopBookingWorker() {
	s.bookingMu.Lock()
	ch := s.bookingCh
	if ch == nil || s.bookingClosed {
		s.bookingClosed = true
		s.bookingMu.Unlock()
		return
	}
	s.bookingClosed = true
	close(ch)
	s.bookingMu.Unlock()
	s.bookingWG.Wait()
}

// enqueueBooking hands one usage report to the worker. It never blocks the
// relay: if the queue is full the sink is already stalled for a long time,
// and losing one report is better than stalling audio for every session on
// the pod. The drop is logged with the session id so it can be reconciled.
func (s *realtimeSession) enqueueBooking(booking realtimeUsageBooking) {
	s.bookingMu.Lock()
	if s.bookingCh == nil || s.bookingClosed {
		// No worker (a session built by a test or a refused session): book
		// inline so the accounting still happens.
		s.bookingMu.Unlock()
		s.processBooking(booking)
		return
	}
	select {
	case s.bookingCh <- booking:
		s.bookingMu.Unlock()
	default:
		s.bookingMu.Unlock()
		if s.proxy != nil {
			s.proxy.logger.Error("Realtime usage booking queue full; dropping one usage report",
				"session_id", s.sessionID,
				"model", s.log.ModelID,
				"tokens", booking.tokens)
			s.proxy.metrics.RecordRealtimeBookingDropped(s.log.ModelID)
		}
	}
}

// processBooking writes one usage report and charges its tokens to the key's
// TPM counters. Both are I/O (the spend sinks and Redis) and therefore run on
// the worker, not in the relay.
func (s *realtimeSession) processBooking(booking realtimeUsageBooking) {
	if s.proxy == nil {
		return
	}
	s.consumeRealtimeTokens(booking.tokens)
	if booking.delta == nil {
		return
	}
	if err := s.proxy.logSpendToLiteLLMDB(booking.delta); err != nil {
		s.proxy.logger.WarnContext(s.request.Context(), "Failed to log realtime usage",
			"error", err, "session_id", s.sessionID)
	}
}
