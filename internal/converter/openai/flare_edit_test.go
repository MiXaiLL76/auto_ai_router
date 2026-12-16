package openai

import (
	"bytes"
	"image"
	"image/jpeg"
	"image/png"
	"io"
	"mime"
	"mime/multipart"
	"testing"
)

func TestFlareEditPartMetadata(t *testing.T) {
	const flare = "gpt-image-2.5-flare"
	const generic = "application/octet-stream; charset=binary"
	const parameterized = "image/png; name=sample.png"
	var pic, photo bytes.Buffer
	img := image.NewRGBA(image.Rect(0, 0, 8, 8))
	if err := png.Encode(&pic, img); err != nil {
		t.Fatal(err)
	}
	if err := jpeg.Encode(&photo, img, nil); err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		name, model, field, mime, filename string
		data                               []byte
		wantMIME, wantName                 string
	}{
		{"missing type", flare, "image", "", "a.png", pic.Bytes(), "image/png", "a.png"},
		{"generic with parameters", "openai/" + flare, "image[]", generic, "b.jpg", photo.Bytes(), "image/jpeg", "b.jpg"},
		{"dated snapshot suffix", flare + "-2026-01-15", "image", "", "a.png", pic.Bytes(), "image/png", "a.png"},
		{"preview suffix with provider prefix", "openai/" + flare + "-preview", "image", "image/jpeg", "a.png", pic.Bytes(), "image/png", "a.png"},
		{"missing filename", flare, "mask", "image/png", "", pic.Bytes(), "image/png", "image.png"},
		{"wrong image type", flare, "image[0]", "image/jpeg", "a.png", pic.Bytes(), "image/png", "a.png"},
		{"preserve provided filename", flare, "image", "image/jpeg", "a.jpg", pic.Bytes(), "image/png", "a.jpg"},
		{"correct metadata", flare, "image", "image/jpeg", "b.jpeg", photo.Bytes(), "image/jpeg", "b.jpeg"},
		{"type with params", flare, "image", parameterized, "a.png", pic.Bytes(), parameterized, "a.png"},
		{"params without filename", flare, "image", parameterized, "", pic.Bytes(), parameterized, "image.png"},
		{"truncated PNG", flare, "image", "image/jpeg", "a.jpg", makePNG(), "image/jpeg", "a.jpg"},
		{"truncated JPEG", flare, "image", "", "", makeJPEG(), "", ""},
		{"generic webp", flare, "image", "application/octet-stream", "a.webp", makeWEBP(), "image/webp", "a.webp"},
		{"PNG mask labeled WebP", flare, "mask", "image/webp", "", pic.Bytes(), "image/png", "image.png"},
		{"JPEG labeled WebP", flare, "image[]", "image/webp", "a.webp", photo.Bytes(), "image/jpeg", "a.webp"},
		{"truncated PNG labeled WebP", flare, "image", "image/webp", "", makePNG(), "image/webp", ""},
		{"WebP label on another model", "gpt-image-2", "image", "image/webp", "", pic.Bytes(), "image/webp", ""},
		{"WebP content intentionally keeps its declared PNG type", flare, "image", "image/png", "a.png", makeWEBP(), "image/png", "a.png"},
		{"malformed MIME", flare, "image", "image/jpeg; broken", "a.png", pic.Bytes(), "image/jpeg; broken", "a.png"},
		{"wrong JPEG type", flare, "image", "image/png", "a.jpg", photo.Bytes(), "image/jpeg", "a.jpg"},
		{"control generic", flare, "image", "application/octet-stream", "", pic.Bytes(), "image/png", "image.png"},
		{"unrelated mask", "gpt-image-1", "mask", "image/jpeg", "m.png", pic.Bytes(), "image/jpeg", "m.png"},
		{"not an image", flare, "image", "", "a.png", []byte("not an image"), "", "a.png"},
		{"explicit other type", flare, "image", "application/pdf", "a.pdf", pic.Bytes(), "application/pdf", "a.pdf"},
		{"unrelated field", flare, "extra", "", "a.png", pic.Bytes(), "", "a.png"},
		{"different model", "gpt-image-2", "image", "", "a.png", pic.Bytes(), "", "a.png"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			body, ct := buildMultipart(t, []struct {
				name, contentType, filename string
				data                        []byte
			}{{tt.field, tt.mime, tt.filename, tt.data}})
			revised, typ := RewriteImageEditMultipart(body, ct, tt.model, false)
			got := parseResult(t, revised, typ)[tt.field]
			if got.contentType != tt.wantMIME || got.filename != tt.wantName || !bytes.Equal(got.data, tt.data) {
				t.Fatalf("got type %q, name %q, bytes unchanged %v", got.contentType, got.filename, bytes.Equal(got.data, tt.data))
			}
		})
	}
	t.Run("multiple files", func(t *testing.T) {
		body, ct := buildMultipart(t, []struct {
			name, contentType, filename string
			data                        []byte
		}{
			{"image[]", "", "a.png", pic.Bytes()},
			{"image[]", generic, "b.jpg", photo.Bytes()},
		})
		revised, typ := RewriteImageEditMultipart(body, ct, flare, false)
		_, params, err := mime.ParseMediaType(typ)
		if err != nil {
			t.Fatal(err)
		}
		reader := multipart.NewReader(bytes.NewReader(revised), params["boundary"])
		for i, want := range []struct {
			name, mime string
			data       []byte
		}{{"a.png", "image/png", pic.Bytes()}, {"b.jpg", "image/jpeg", photo.Bytes()}} {
			part, err := reader.NextPart()
			if err != nil {
				t.Fatal(err)
			}
			data, err := io.ReadAll(part)
			if err != nil {
				t.Fatal(err)
			}
			if part.FormName() != "image[]" || part.FileName() != want.name ||
				part.Header.Get("Content-Type") != want.mime || !bytes.Equal(data, want.data) {
				t.Fatalf("unexpected file at index %d", i)
			}
		}
		if _, err := reader.NextPart(); err != io.EOF {
			t.Fatalf("unexpected trailing part: %v", err)
		}
	})
}
