package proxy

// commitRequestBody freezes the prompt estimate and frees every unheld body buffer of the request.
func (p *Proxy) commitRequestBody(logCtx *RequestLogContext) {
	if logCtx == nil {
		return
	}
	logCtx.promptEstimate.Freeze()
	logCtx.reqBody.Commit()
}

// releaseBody freezes the prompt estimate and frees every body buffer of the request.
func (l *RequestLogContext) releaseBody() {
	if l == nil {
		return
	}
	l.promptEstimate.Freeze()
	l.reqBody.Release()
}
