package openai

import (
	"bytes"
	"encoding/json"
	"errors"
	"mime/multipart"
	"net/textproto"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
)

const (
	pngDataURL  = "data:image/png;base64,iVBORw0KGgoA"
	jpegDataURL = "data:image/jpeg;base64,/9j/4AA="
	jsonType    = "application/json"
)

type editPart struct{ name, filename, contentType, value string }

func editForm(t *testing.T, parts ...editPart) (body []byte, contentType string) {
	t.Helper()
	var buf bytes.Buffer
	form := multipart.NewWriter(&buf)
	for _, p := range parts {
		header := textproto.MIMEHeader{}
		disposition := `form-data; name="` + p.name + `"`
		if p.filename != "" {
			disposition += `; filename="` + p.filename + `"`
		}
		header.Set("Content-Disposition", disposition)
		if p.contentType != "" {
			header.Set("Content-Type", p.contentType)
		}
		part, err := form.CreatePart(header)
		require.NoError(t, err)
		_, err = part.Write([]byte(p.value))
		require.NoError(t, err)
	}
	require.NoError(t, form.Close())
	return buf.Bytes(), form.FormDataContentType()
}

func TestImageEditToGeneration_Multipart(t *testing.T) {
	png, jpeg := string(makePNG()), string(makeJPEG())
	tests := []struct {
		name  string
		parts []editPart
		want  string
	}{
		{"one file is a string", []editPart{{"image", "a.png", "image/png", png}}, `{"image":"` + pngDataURL + `"}`},
		{"several files keep their order", []editPart{{"image[]", "a.jpg", "image/jpeg", jpeg}, {"image[]", "b.png", "image/png", png}},
			`{"image":["` + jpegDataURL + `","` + pngDataURL + `"]}`},
		{"the content decides the type", []editPart{{"image", "a.png", "application/octet-stream", jpeg}}, `{"image":"` + jpegDataURL + `"}`},
		{"TIFF without a type", []editPart{{"image", "a", "", "II*\x00"}}, `{"image":"data:image/tiff;base64,SUkqAA=="}`},
		{"a wrong declared type", []editPart{{"image", "a.png", "image/png", "II*\x00"}}, `{"image":"data:image/tiff;base64,SUkqAA=="}`},
		{"an unknown format keeps its type", []editPart{{"image", "a.heic", "image/heic", "heic"}}, `{"image":"data:image/heic;base64,aGVpYw=="}`},
		{"empty mask is dropped", []editPart{{"image", "a.png", "", png}, {"mask", "", "", ""}}, `{"image":"` + pngDataURL + `"}`},
		{"form values get their JSON type", []editPart{
			{"image", "a.png", "", png}, {"n", "", "", "2"}, {"watermark", "", "", "false"}, {"scale", "", "", "5.5"},
			{"prompt_extend", "", "", "True"}, {"logo", "", "", "FALSE"},
			{"options", "", "", `{"max_images":3}`}, {"size", "", "", "1024x1024"}, {"response_format", "", "", "b64_json"},
		}, `{"image":"` + pngDataURL + `","n":2,"watermark":false,"scale":5.5,"prompt_extend":true,"logo":false,"options":{"max_images":3},"size":"1024x1024","response_format":"b64_json"}`},
		{"free text stays text", []editPart{{"image", "a.png", "", png}, {"prompt", "", "", "7"}, {"user", "", "", "12345"}, {"negative_prompt", "", "", "true"}},
			`{"image":"` + pngDataURL + `","prompt":"7","user":"12345","negative_prompt":"true"}`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			body, contentType := editForm(t, append([]editPart{{"model", "", "", "public-name"}}, tt.parts...)...)
			got, err := ImageEditToGeneration(body, contentType, "provider-name")
			require.NoError(t, err)
			var fields map[string]any
			require.NoError(t, json.Unmarshal(got, &fields))
			assert.Equal(t, "provider-name", fields["model"])
			delete(fields, "model")
			rest, err := json.Marshal(fields)
			require.NoError(t, err)
			assert.JSONEq(t, tt.want, string(rest))
		})
	}
}

func TestImageEditToGeneration_JSON(t *testing.T) {
	tests := []struct{ name, body, want string }{
		{"images with image_url", `{"model":"public-name","prompt":"p","images":[{"image_url":"https://img.example/a.png"},{"image_url":"` + pngDataURL + `"}],"n":2}`,
			`{"model":"provider-name","prompt":"p","image":["https://img.example/a.png","` + pngDataURL + `"],"n":2}`},
		{"image as a string", `{"model":"public-name","image":"https://img.example/a.png"}`, `{"model":"provider-name","image":"https://img.example/a.png"}`},
		{"empty mask is dropped", `{"model":"public-name","image":"https://img.example/a.png","mask":null}`, `{"model":"provider-name","image":"https://img.example/a.png"}`},
		{"escapes are kept", `{"model":"public-name","images":[{"image_url":"https:\/\/img.example\/\u0430.png"}]}`, `{"model":"provider-name","image":"https://img.example/а.png"}`},
		{"one entry becomes a string", `{"model":"public-name","images":[{"url":"https://img.example/a.png"}]}`, `{"model":"provider-name","image":"https://img.example/a.png"}`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := ImageEditToGeneration([]byte(tt.body), jsonType, "provider-name")
			require.NoError(t, err)
			assert.JSONEq(t, tt.want, string(got))
		})
	}
}

// Without a source image the provider would draw and charge for a new picture.
func TestImageEditToGeneration_Rejects(t *testing.T) {
	noImage, noImageType := editForm(t, editPart{"prompt", "", "", "p"})
	image := editPart{"image[]", "a.png", "image/png", string(makePNG())}
	empty, emptyType := editForm(t, image, editPart{"image[]", "b.png", "image/png", ""})
	masked, maskedType := editForm(t, image, editPart{"mask", "m.png", "", string(makePNG())})
	tests := []struct {
		name, contentType string
		body              []byte
		param             string
	}{
		{"form without an image", noImageType, noImage, "image"},
		{"truncated form", noImageType, noImage[:len(noImage)-20], "image"},
		{"empty file", emptyType, empty, "image"},
		{"empty data URL", jsonType, []byte(`{"image":"data:image/png;base64,\r\n"}`), "image"},
		{"mask", maskedType, masked, "mask"},
		{"JSON without an image", jsonType, []byte(`{"prompt":"p"}`), "image"},
		{"empty list", jsonType, []byte(`{"images":[]}`), "image"},
		{"data URL of line breaks", jsonType, []byte(`{"image":"data:image/png;base64,` + strings.Repeat(`\r\n`, 1000) + `"}`), "image"},
		{"blank link", jsonType, []byte(`{"images":[{"image_url":" "}]}`), "image"},
		{"empty link", jsonType, []byte(`{"images":[{"image_url":""}]}`), "image"},
		{"link as an object", jsonType, []byte(`{"images":[{"image_url":{"url":"https://img.example/a.png"}}]}`), "image"},
		{"not an image", jsonType, []byte(`{"image":5}`), "image"},
		{"broken JSON", jsonType, []byte(`{"image":`), ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := ImageEditToGeneration(tt.body, tt.contentType, "provider-name")
			var invalid *converterutil.RequestValidationError
			require.True(t, errors.As(err, &invalid), "got %v", err)
			assert.Equal(t, tt.param, invalid.Param)
		})
	}
}

func TestImageEditNeedsNativeEndpoint(t *testing.T) {
	image := editPart{"image", "a.png", "", string(makePNG())}
	forms := []struct {
		name string
		part editPart
		want string
	}{
		{"mask", editPart{"mask", "m.png", "", string(makePNG())}, "mask"},
		{"empty mask", editPart{"mask", "", "", ""}, ""},
		{"stream", editPart{"stream", "", "", "true"}, "stream"},
		{"stream with spaces", editPart{"stream", "", "", strings.Repeat(" ", 20) + "true"}, "stream"},
		{"stream from Python", editPart{"stream", "", "", "True"}, "stream"},
		{"long name with brackets", editPart{strings.Repeat("x", 1000) + "[]", "", "", "1"}, strings.Repeat("x", 64)},
		{"unnamed file", editPart{"", "x.png", "", string(makePNG())}, "an unnamed field"},
		{"another file", editPart{"style_image", "s.png", "", string(makePNG())}, "style_image"},
		{"stream off", editPart{"stream", "", "", "false"}, ""},
		{"repeated field", editPart{"prompt", "", "", "q"}, "repeated prompt"},
		{"nested option", editPart{"options[max_images]", "", "", "3"}, "options[max_images]"},
		{"list option", editPart{"tags[]", "", "", "a"}, "tags[]"},
		{"option as a JSON string", editPart{"options", "", "", `{"max_images":3}`}, ""},
		{"another image", editPart{"image[]", "b.png", "", string(makePNG())}, ""},
		{"indexed image", editPart{"image[1]", "b.png", "", string(makePNG())}, "image[1]"},
		{"image link", editPart{"image[]", "", "", "https://img.example/b.png"}, "an image link in a form"},
	}
	for _, tt := range forms {
		t.Run("form: "+tt.name, func(t *testing.T) {
			body, contentType := editForm(t, image, editPart{"prompt", "", "", "p"}, tt.part)
			_, problem := ImageEditNeedsNativeEndpoint(body, contentType)
			assert.Equal(t, tt.want, problem)
		})
	}
	for body, want := range map[string]string{
		`{"image":"https://img.example/a.png"}`:                                                  "",
		`{"image":"https://img.example/a.png","mask":null,"stream":false}`:                       "",
		`{"image":"https://img.example/a.png","mask":""}`:                                        "",
		`{"image":"https://img.example/a.png","mask":{"image_url":"https://img.example/m.png"}}`: "mask",
		`{"image":"https://img.example/a.png","stream":true}`:                                    "stream",
		`{"images":[{"image_url":"https://img.example/a.png"},{"file_id":"file-1"}]}`:            "file_id",
		`{"prompt":"p","previous_request_id":"req-1"}`:                                           "no source image",
	} {
		t.Run("JSON: "+body, func(t *testing.T) {
			_, problem := ImageEditNeedsNativeEndpoint([]byte(body), jsonType)
			assert.Equal(t, want, problem)
		})
	}
}
