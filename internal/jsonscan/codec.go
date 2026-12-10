package jsonscan

import (
	"bytes"
	"encoding/json"
)

// ObjectView represents a request-scoped object. When decoded by this
// package's Unmarshal, its fields refer to the input buffer. Keep the input
// unchanged while using the view and replace field values instead of editing
// their bytes.
type ObjectView struct {
	Object
}

// Unmarshal decodes JSON. ObjectView has a direct path that validates and
// indexes the input in the same pass without copying it.
func Unmarshal(data []byte, dst any) error {
	if view, ok := dst.(*ObjectView); ok && view != nil {
		if obj, ok := ParseObject(data); ok {
			view.Object = *obj
			return nil
		}
	}
	return json.Unmarshal(data, dst)
}

// Marshal encodes JSON. For ObjectView the original layout of untouched fields
// is preserved, including whitespace and string escapes.
func Marshal(value any) ([]byte, error) {
	if view, ok := value.(*ObjectView); ok && view != nil {
		return view.MarshalJSON()
	}
	return json.Marshal(value)
}

// UnmarshalJSON replaces the object and owns a copy of the input. Raw field
// values remain valid after the caller reuses its input buffer.
func (o *Object) UnmarshalJSON(data []byte) error {
	top, ok := ScanTop(data)
	if !ok {
		var fields map[string]json.RawMessage
		if err := json.Unmarshal(data, &fields); err != nil {
			return err
		}
		*o = Object{Fields: fields}
		return nil
	}
	top.body = bytes.Clone(data)
	*o = *objectFromTop(top)
	return nil
}

// MarshalJSON encodes this object, validating newly supplied raw values. The
// scanner already validated the values retained from the original input.
func (o *Object) MarshalJSON() ([]byte, error) {
	if o == nil || o.top == nil || o.Fields == nil {
		if o == nil {
			return json.Marshal(nil)
		}
		return json.Marshal(o.Fields)
	}
	edits := o.edits()
	for _, edit := range edits {
		if raw, present := o.Fields[edit.Name]; present && !json.Valid(raw) {
			// encoding/json handles nil RawMessages and reports invalid values.
			return json.Marshal(o.Fields)
		}
	}
	return o.encode(edits), nil
}
