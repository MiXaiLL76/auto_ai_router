// Package reqbody holds a request body together with everything already learned
// about it, so the rules that read or change the body on its way to a provider
// scan it once between them.
//
// Every rule on a request body takes a *Body. The body is put in one form where
// it enters the router (Parse), so a rule has one implementation: a word that
// does not occur in the bytes does not occur in the body.
package reqbody

import (
	"bytes"
	"encoding/json/jsontext"
	"slices"
	"strings"

	"github.com/mixaill76/auto_ai_router/internal/jsonscan"
)

// Body is one version of a request body. The bytes are scanned once, on the
// first question that needs it; every later question is answered from memory.
//
// An edit returns a new Body that already carries its scan, so a run of rules
// does not scan again. The original is left as it was: other destinations of
// the same request are prepared from it.
//
// A Body is not safe for concurrent use, and its bytes must not be modified.
// A nil *Body is an empty body.
type Body struct {
	raw      []byte
	top      *jsonscan.Top // nil: not scanned yet, or not a JSON object
	scanned  bool
	items    map[string][]jsonscan.Item
	contains map[string]bool
}

// Parse returns the body raw, which came from outside the router, in the form
// the rules rely on (see jsonscan.Normalize). Anything but a JSON object is
// kept as it is.
func Parse(raw []byte) *Body {
	if top, ok := jsonscan.Normalize(raw); ok {
		return FromTop(top)
	}
	return &Body{raw: raw, scanned: true}
}

// New returns a body the router wrote itself. Nothing is read until the first
// question.
func New(raw []byte) *Body {
	return &Body{raw: raw}
}

// FromTop returns the body top is a scan of.
func FromTop(top *jsonscan.Top) *Body {
	return &Body{raw: top.Bytes(), top: top, scanned: true}
}

// Bytes returns the body as it is sent. Use it to send, log or convert the
// whole body; to look something up, ask the Body.
func (b *Body) Bytes() []byte {
	if b == nil {
		return nil
	}
	return b.raw
}

// Top returns the layout of the top-level members, nil for a body that is not a
// JSON object.
func (b *Body) Top() *jsonscan.Top {
	if b == nil {
		return nil
	}
	if !b.scanned {
		b.top, _ = jsonscan.ScanTop(b.raw)
		b.scanned = true
	}
	return b.top
}

// Raw returns the value of the top-level member name, nil when there is none.
func (b *Body) Raw(name string) []byte {
	raw, _ := b.Top().Raw(name)
	return raw
}

// Has reports whether the body has the top-level member name.
func (b *Body) Has(name string) bool {
	return b.Top().Has(name)
}

// Object opens the body for editing its top-level members, nil for a body that
// is not a JSON object. Encode turns the result back into a Body.
func (b *Body) Object() *jsonscan.Object {
	return b.Top().Object()
}

// Items returns the elements of the top-level array name; ok is false when the
// member is absent or not an array. The slice is shared: clone it to change it.
func (b *Body) Items(name string) (items []jsonscan.Item, ok bool) {
	raw, ok := b.Top().Raw(name)
	if !ok {
		return nil, false
	}
	if items, known := b.items[name]; known {
		return items, items != nil
	}
	items, _ = jsonscan.ScanItems(raw)
	if b.items == nil {
		b.items = make(map[string][]jsonscan.Item, 1)
	}
	b.items[name] = items
	return items, items != nil
}

// EditItems returns the body with each element of the top-level array name
// replaced by what edit returns for it; nil removes the element. It returns b
// itself when there is no such array or edit returned every element as it was.
func (b *Body) EditItems(name string, edit func(item jsonscan.Item) []byte) *Body {
	items, _ := b.Items(name)
	elements := make([][]byte, 0, len(items))
	var edits []jsonscan.Edit
	for _, item := range items {
		element := edit(item)
		if element != nil {
			elements = append(elements, element)
		}
		if len(element) != len(item.Raw) || &element[0] != &item.Raw[0] {
			edits = append(edits, jsonscan.Edit{Name: name, Raw: element})
		}
	}
	if len(edits) == 0 {
		return b
	}
	next := b.SetItems(name, elements)
	b.passOn(next, edits)
	return next
}

// EditObjects returns the body with the edits visit makes to the members of its
// objects at any depth (see jsonscan.EditObjects), b itself when there are none.
func (b *Body) EditObjects(opaque func(name []byte) bool, visit func(parent []byte, members []jsonscan.Member)) *Body {
	edited, ok := jsonscan.EditObjects(b.Bytes(), opaque, visit)
	if !ok {
		return b
	}
	return b.With(edited)
}

// SetItems returns the body with the array of elements for the top-level member
// name.
func (b *Body) SetItems(name string, elements [][]byte) *Body {
	top, ok := b.Top().ReplaceArray(name, elements)
	if !ok {
		return b.Edit(jsonscan.Edit{Name: name, Raw: jsonscan.JoinArray(elements)})
	}
	return FromTop(top)
}

// Contains reports whether text occurs anywhere in the bytes of the body.
func (b *Body) Contains(text string) bool {
	if b == nil {
		return false
	}
	found, known := b.contains[text]
	if !known {
		found = bytes.Contains(b.raw, []byte(text))
		b.learn(text, found)
	}
	return found
}

func (b *Body) learn(text string, found bool) {
	if b.contains == nil {
		b.contains = make(map[string]bool, 4)
	}
	b.contains[text] = found
}

// With returns the body raw: b itself when raw is its own bytes, otherwise a new
// Body that is scanned again.
func (b *Body) With(raw []byte) *Body {
	if own := b.Bytes(); len(raw) == len(own) && (len(raw) == 0 || &raw[0] == &own[0]) {
		return b
	}
	return New(raw)
}

// Edit returns the body with edits applied, b itself when it is not a JSON object.
func (b *Body) Edit(edits ...jsonscan.Edit) *Body {
	if len(edits) == 0 || b.Top() == nil {
		return b
	}
	next := FromTop(b.top.RewriteTop(edits...))
	b.passOn(next, edits)
	return next
}

// Set returns the body with the top-level member name set to raw. A member that
// is already there is replaced in place, every other byte kept.
func (b *Body) Set(name string, raw []byte) *Body {
	top, ok := b.Top().ReplaceValue(name, raw)
	if !ok {
		return b.Edit(jsonscan.Edit{Name: name, Raw: raw})
	}
	next := FromTop(top)
	b.passOn(next, []jsonscan.Edit{{Name: name, Raw: raw}})
	return next
}

// Without returns the body without the named top-level members, b itself when it
// has none of them.
func (b *Body) Without(names ...string) *Body {
	var edits []jsonscan.Edit
	for _, name := range names {
		if b.Has(name) {
			edits = append(edits, jsonscan.Edit{Name: name})
		}
	}
	return b.Edit(edits...)
}

// Encode returns the body with the changes made to obj, which came from
// b.Object; b itself when there are none.
func (b *Body) Encode(obj *jsonscan.Object) *Body {
	if obj == nil {
		return b
	}
	return b.Edit(obj.Edits()...)
}

// passOn gives next, which is b with edits applied, the answers the edits cannot
// have changed: an absent text stays absent.
func (b *Body) passOn(next *Body, edits []jsonscan.Edit) {
	for text, found := range b.contains {
		brings := func(e jsonscan.Edit) bool {
			quoted, _ := jsontext.AppendQuote(nil, e.Name)
			return bytes.Contains(e.Raw, []byte(text)) || bytes.Contains(quoted, []byte(text))
		}
		// A text with punctuation may span a value and what surrounds it.
		if !found && !strings.ContainsAny(text, ",:{}[]") && !slices.ContainsFunc(edits, brings) {
			next.learn(text, false)
		}
	}
}

// Keep returns the same body for a holder that outlives Release. What was
// worked out about the elements is not kept with it.
func (b *Body) Keep() *Body {
	if b == nil {
		return nil
	}
	return &Body{raw: b.raw, top: b.top, scanned: b.scanned}
}

// Release drops the bytes and everything that refers to them. Whoever still
// holds the Body sees an empty one.
func (b *Body) Release() {
	if b != nil {
		*b = Body{scanned: true}
	}
}
