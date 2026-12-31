package webui

import (
	"bytes"
	"crypto/sha256"
	"embed"
	"encoding/hex"
	"io/fs"
	"net/http"
	"sort"
	"time"
)

// Everything the UI needs ships inside the binary: pages make no request to
// any other host, and the Content-Security-Policy in webui.go enforces that.
//
//go:embed static css templates
var embedded embed.FS

const assetsPrefix = "/webui/assets/"

// asset is one static file served under assetsPrefix.
type asset struct {
	body        []byte
	contentType string
	// version is a hash of the body. It is part of the URL a page links to,
	// so a new build is picked up at once while an unchanged file stays
	// cached forever.
	version string
}

// assets are the files pages link to, by name.
//
//   - app.css is every file in css/ joined in name order. Keeping the source
//     in several small files costs nothing at runtime and needs no build
//     step: add a file and it is part of the stylesheet.
//   - static/ is served as is.
var assets = mustLoadAssets()

func mustLoadAssets() map[string]asset {
	out := map[string]asset{}

	sheets, err := fs.Glob(embedded, "css/*.css")
	if err != nil {
		panic(err)
	}
	sort.Strings(sheets)
	var css bytes.Buffer
	for _, name := range sheets {
		body, err := embedded.ReadFile(name)
		if err != nil {
			panic(err)
		}
		css.Write(body)
		css.WriteByte('\n')
	}
	out["app.css"] = newAsset(css.Bytes(), "text/css; charset=utf-8")

	static, err := fs.ReadDir(embedded, "static")
	if err != nil {
		panic(err)
	}
	for _, entry := range static {
		body, err := embedded.ReadFile("static/" + entry.Name())
		if err != nil {
			panic(err)
		}
		out[entry.Name()] = newAsset(body, "text/javascript; charset=utf-8")
	}
	return out
}

func newAsset(body []byte, contentType string) asset {
	sum := sha256.Sum256(body)
	return asset{body: body, contentType: contentType, version: hex.EncodeToString(sum[:6])}
}

// assetURL is the versioned address of an asset, for use in templates.
func assetURL(name string) string {
	a, ok := assets[name]
	if !ok {
		panic("webui: unknown asset " + name)
	}
	return assetsPrefix + name + "?v=" + a.version
}

func serveAsset(w http.ResponseWriter, r *http.Request) {
	name := r.PathValue("name")
	a, ok := assets[name]
	if !ok {
		http.NotFound(w, r)
		return
	}
	w.Header().Set("Content-Type", a.contentType)
	w.Header().Set("ETag", `"`+a.version+`"`)
	if r.URL.Query().Get("v") == a.version {
		w.Header().Set("Cache-Control", "public, max-age=31536000, immutable")
	} else {
		w.Header().Set("Cache-Control", "no-cache")
	}
	http.ServeContent(w, r, name, time.Time{}, bytes.NewReader(a.body))
}
