package webui

import (
	"bytes"
	"fmt"
	"html/template"
	"io/fs"
	"net/http"
	"path"
	"strconv"
	"strings"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/security"
)

// Template layout:
//
//	templates/layout.html       the frame every page shares
//	templates/components.html   small pieces used by several pages
//	templates/pages/<name>.html one page
//
// A page file defines "content", the part of the page inside the frame. A
// live page also defines "view", the fragment that holds its data: the frame
// is sent at once with an empty view, and htmx then loads and refreshes the
// view on its own.
const (
	templateLayout  = "layout"
	templateContent = "content"
	templateView    = "view"
)

// pageTemplates holds one template set per page, keyed by page name.
var pageTemplates = mustParseTemplates()

func mustParseTemplates() map[string]*template.Template {
	base := template.Must(template.New("base").Funcs(templateFuncs).ParseFS(
		embedded, "templates/layout.html", "templates/components.html",
	))
	files, err := fs.Glob(embedded, "templates/pages/*.html")
	if err != nil {
		panic(err)
	}
	out := make(map[string]*template.Template, len(files))
	for _, file := range files {
		name := strings.TrimSuffix(path.Base(file), ".html")
		set := template.Must(template.Must(base.Clone()).ParseFS(embedded, file))
		if set.Lookup(templateContent) == nil {
			panic("webui: " + file + ` does not define "content"`)
		}
		out[name] = set
	}
	return out
}

var templateFuncs = template.FuncMap{
	"asset": assetURL,
	"count": formatCount,
	"badge": func(class, text string) Badge { return Badge{Class: class, Text: text} },
	"pad2": func(n int) string {
		if n < 10 {
			return "0" + strconv.Itoa(n)
		}
		return strconv.Itoa(n)
	},
	"rfc3339":  func(t time.Time) string { return t.UTC().Format(time.RFC3339) },
	"utcClock": func(t time.Time) string { return t.UTC().Format("15:04:05 UTC") },
	"utcStamp": func(t time.Time) string { return t.UTC().Format("Jan 2 15:04 UTC") },
	// The config page passes a config.ProviderType, the live pages a string.
	"credentialClass": func(t any) string { return credentialTypeClass(fmt.Sprint(t)) },
	"yesNo": func(b bool) string {
		if b {
			return "yes"
		}
		return "no"
	},
	"limit": func(n int) string {
		if n <= 0 {
			return "unlimited"
		}
		return strconv.Itoa(n)
	},
	"duration": func(d time.Duration) string {
		if d == 0 {
			return "—"
		}
		return d.String()
	},
	"join": func(ss []string) string { return strings.Join(ss, ", ") },
	"joinInts": func(ns []int) string {
		parts := make([]string, len(ns))
		for i, n := range ns {
			parts[i] = strconv.Itoa(n)
		}
		return strings.Join(parts, ", ")
	},
	"maskKey": func(s string) string {
		if s == "" {
			return "not set"
		}
		return security.MaskAPIKey(s)
	},
}

// render executes one named template of a page into w. The output is built
// in memory first so a template error becomes a clean 500 instead of half a
// page.
func render(w http.ResponseWriter, page, name string, data any) error {
	set, ok := pageTemplates[page]
	if !ok {
		http.Error(w, "page not found", http.StatusInternalServerError)
		return errUnknownPage(page)
	}
	var buf bytes.Buffer
	if err := set.ExecuteTemplate(&buf, name, data); err != nil {
		http.Error(w, "failed to render page", http.StatusInternalServerError)
		return err
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	_, err := w.Write(buf.Bytes())
	return err
}

type errUnknownPage string

func (e errUnknownPage) Error() string { return "webui: unknown page " + string(e) }
