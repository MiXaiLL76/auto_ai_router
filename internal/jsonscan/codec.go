package jsonscan

import "encoding/json"

// MarshalJSON encodes this object, validating newly supplied raw values. The
// scanner already validated the values retained from the original input.
func (o *Object) MarshalJSON() ([]byte, error) {
	if o == nil || o.top == nil || o.Fields == nil {
		if o == nil {
			return json.Marshal(nil)
		}
		return json.Marshal(o.Fields)
	}
	edits := o.Edits()
	for _, edit := range edits {
		if edit.Raw != nil && !json.Valid(edit.Raw) {
			// Use encoding/json's error for invalid values.
			return json.Marshal(o.Fields)
		}
	}
	return o.encode(edits), nil
}
