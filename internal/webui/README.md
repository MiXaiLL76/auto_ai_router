# Web console

The router's built-in pages: `/ui/health`, `/ui/trace`, `/ui/config`. They are on by
default; `monitoring.webui_enabled: false` in the config turns them off.

`/ui` and `/ui/` redirect to `/ui/health`. The legacy addresses
`/vhealth`, `/vtrace`, `/vconfig` and links to assets under `/webui/assets/`
redirect to their counterparts under `/ui` with HTTP 308 and preserve query
parameters.

Pages are rendered on the server with `html/template` and made live with
[htmx](https://htmx.org): a page arrives at once as a frame, then loads its data
as an HTML fragment and refreshes it every 30 seconds. There is no build step
and no Node toolchain — `go build` embeds everything.

## Layout

| Path                          | What it holds                                                         |
| ----------------------------- | --------------------------------------------------------------------- |
| `webui.go`                    | The handler, the list of pages, the security headers                  |
| `render.go`                   | Template loading and the functions templates can call                 |
| `assets.go`                   | Embedded static files and the joined stylesheet                       |
| `health.go`, `trace.go`       | View models: turn `/health` and `/trace` data into what a page shows  |
| `format.go`                   | Number, time and text formatting shared by the view models            |
| `templates/layout.html`       | The frame every page shares: sidebar, navigation, API key, theme      |
| `templates/components.html`   | Pieces used by several pages: badge, meter, usage, …                  |
| `templates/pages/<name>.html` | One page                                                              |
| `css/NN-*.css`                | Styles, joined in name order into `/ui/assets/app.css`                |
| `static/app.js`               | The console's own script: theme, API key, `R` to refresh, local times |
| `static/htmx.min.js`          | htmx, vendored (see below)                                            |

## How a live page works

1. The browser asks for `/ui/health`. The server sends the frame with the filter
   form and an empty `<div id="view">`. Nothing slow happens here.
2. The form carries `hx-get="/ui/health"` and `hx-trigger="load, submit, input delay:250ms, every 30s"`. htmx requests the same address with the header
   `HX-Request: true`, and the server answers with the page's `view` template
   only.
3. htmx merges the fragment into `#view` (`innerMorph`): the page does not
   flicker, and scroll position, text selection and opened `<details>` survive.
4. The server answers with `HX-Replace-Url`, so the address always matches what
   is on screen and can be reloaded, bookmarked or shared.

All filter state travels as query parameters and all logic that decides what is
shown lives in Go, where it is unit-tested. State that the view itself changes
(the router in focus, the provider filter on the trace page) is echoed back as
hidden inputs inside the view; a tab or chip is a plain submit button of the
same form, and the last value of a repeated parameter wins.

## Adding a page

1. Write `templates/pages/<name>.html`. Define `content` (the page inside the
   frame). For a live page also define `view` and give the form the attributes
   described at the bottom of `templates/components.html`.
2. Add an entry to `h.pages` in `webui.go`. `frame` returns the data for the
   frame and must be cheap; `view` returns the data for the fragment.
3. If the page needs new data, add a method to `Backend` and implement it in
   `internal/router/router_webui.go`. Pass the request through so the data is
   limited to what the caller's API key may see.
4. Page-specific styles go into a new `css/4x-<name>.css`. Reach for the
   existing components and variables first.

The navigation entry appears on its own.

## Rules

- **Nothing from outside.** Every script, style and font is embedded. The
  `Content-Security-Policy` header (`default-src 'self'`) makes the browser
  enforce it, and `TestSourcesAreSelfContained` fails if a template
  or stylesheet points at another host.
- **No inline scripts or styles.** The policy blocks `<script>…</script>`,
  `style="…"`, `onclick="…"` and htmx's `hx-on:` / trigger filters. Behaviour
  goes into `static/app.js`, looks into `css/`. A bar is a `<progress>` element,
  so its fill needs no inline style.
- **Colours and sizes come from `css/00-tokens.css`.** Status is always one of
  `ok`, `warn`, `bad`, `info`, `quiet`.
- **The view model decides, the template prints.** No conditions on raw data
  in templates beyond "is it there".

## Auth

The pages themselves are public, as before. Data is scoped: `app.js` sends the
API key from the sidebar as `Authorization: Bearer …` with every htmx request,
and the backend builds the view through the same visibility scope as the
`/health` and `/trace` JSON endpoints. Without a key the public view is shown.

A console that changes things (bans, keys, budgets) will need more than this:
a session cookie and CSRF protection on every non-GET request.

## htmx

`static/htmx.min.js` is htmx 4.0.2, copied unchanged from
`dist/htmx.min.js` of the `v4.0.2` tag of
[bigskysoftware/htmx](https://github.com/bigskysoftware/htmx)
(SHA-256 `fd25ba3fe5e44768756f23862a6daa4f928192199a121e825e882e719bc8aabd`).
To update, replace the file and run the tests.

htmx 4 differs from htmx 2 in ways that matter here: attributes are not
inherited by child elements unless marked `:inherited`, events are named
`htmx:config:request` / `htmx:after:swap`, and every response is swapped
whatever its status.
