package utils

import "strings"

// NormalizeModelName returns the lowercase model name without a provider prefix.
func NormalizeModelName(name string) string {
	name = strings.TrimSpace(name)
	return strings.ToLower(name[strings.LastIndexByte(name, '/')+1:])
}
