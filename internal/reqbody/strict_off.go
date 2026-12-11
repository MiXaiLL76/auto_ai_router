//go:build !reqbody_strict

package reqbody

// strictApply makes Apply panic on an output name outside the declared names.
const strictApply = false
