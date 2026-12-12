//go:build !reqbodydebug

package reqbody

// debugRelease makes an access after release panic with the stack of the release.
const debugRelease = false
