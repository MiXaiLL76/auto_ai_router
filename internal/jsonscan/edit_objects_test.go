package jsonscan

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// opaqueK makes the members named "k" opaque.
func opaqueK(name []byte) bool { return string(name) == "k" }

// dropAndMark removes the members named "x" and replaces those named "y" by 0.
func dropAndMark(_ []byte, members []Member) {
	for i := range members {
		switch string(members[i].Name) {
		case "x":
			members[i].Remove()
		case "y":
			members[i].Replace([]byte("0"))
		}
	}
}

func dropAndMarkDecoded(value any) any {
	switch v := value.(type) {
	case map[string]any:
		delete(v, "x")
		for name, member := range v {
			switch name {
			case "y":
				v[name] = 0.0
			case "k":
			default:
				v[name] = dropAndMarkDecoded(member)
			}
		}
	case []any:
		for i := range v {
			v[i] = dropAndMarkDecoded(v[i])
		}
	}
	return value
}

func TestEditObjects(t *testing.T) {
	for body, want := range map[string]string{
		`{"x":1}`:                             `{}`,
		`{"x":1,"a":2}`:                       `{"a":2}`,
		`{"a":2 , "x":1 }`:                    `{"a":2 }`,
		`{"a":1,"x":1,"x":2,"b":3}`:           `{"a":1,"b":3}`,
		`{"x":1,"a":1,"x":2,"x":3}`:           `{"a":1}`,
		`{"y":{"x":1,"y":2},"x":{"y":1}}`:     `{"y":0}`,
		`[{"a":[{"y":[1]},{"\u0078":1}]}, 7]`: `[{"a":[{"y":0},{}]}, 7]`,
	} {
		got, ok := EditObjects([]byte(body), opaqueK, dropAndMark)
		require.True(t, ok, body)
		assert.Equal(t, want, string(got), body)
	}
	body := []byte(` {"a":[{}],"k":{"x":1}} `)
	got, ok := EditObjects(body, opaqueK, dropAndMark)
	require.True(t, ok)
	assert.Same(t, &body[0], &got[0])
}

func TestEditObjectsParent(t *testing.T) {
	var parents []string
	_, ok := EditObjects([]byte(`{"a":[[{"b":{}}]],"c":{"d":1}}`), opaqueK, func(parent []byte, members []Member) {
		parents = append(parents, string(parent)+":"+string(members[0].Name))
	})
	require.True(t, ok)
	assert.Equal(t, []string{"a:b", "c:d", ":a"}, parents)
}

func FuzzEditObjects(f *testing.F) {
	f.Add([]byte(`{"a":1,"x":[{"y":1}],"y":{"x":2},"k":{"x":1},"b":[{"x":1,"x":2},{"y":1,"x":3}]}`))
	f.Add([]byte(` [ {"x":1 , "a" : 2 , "x" : 3 } , {} ] `))
	f.Fuzz(func(t *testing.T, body []byte) {
		got, ok := EditObjects(body, opaqueK, dropAndMark)
		require.Equal(t, json.Valid(body), ok)
		var want, have any
		if json.Unmarshal(body, &want) != nil {
			return
		}
		require.NoError(t, json.Unmarshal(got, &have), "%s", got)
		require.Equal(t, dropAndMarkDecoded(want), have, "%s", body)
	})
}
