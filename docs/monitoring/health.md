# Health Endpoints

## JSON Health — `/health`

Returns detailed status in JSON format:

```bash
curl http://localhost:8080/health
```

When credential scopes are configured, pass the same API key you use for model requests
to see that key's credential view:

```bash
curl -H "Authorization: Bearer sk-your-key" http://localhost:8080/health
```

Response includes:

- Status of visible credentials (RPM/TPM usage, ban status)
- Exact chained scope rules in `scope_expression`. Alternatives are OR branches; every
  requirement group inside one alternative must have at least one matching request scope.
  `scopes` and `denied_scopes` remain for legacy readers. Exact chained enforcement
  requires `scope_expression` support on every router in the chain.
- Status of visible configured models
- Aggregated statistics from connected proxy instances

Example:

```bash
curl http://localhost:8080/health | jq '.credentials'
```

## HTML Dashboard — `/ui/health`

An interactive HTML dashboard showing the same information in a visual format:

```
http://localhost:8080/ui/health
```

![vhealth dashboard](vhealth.png)

The page appears at once and then loads its data, refreshing it every 30 seconds. It shows the same scoped view as `/health`: enter an API key in the sidebar to see what that key may see (the key stays in the browser tab and is sent to this router only).

The model filter and the sort order are part of the address, so a view can be bookmarked or shared:

```
http://localhost:8080/ui/health?q=claude&sort=traffic
```

The console is served entirely from the router binary — pages, styles and scripts — and makes no request to any other host, so it works on a network with no internet access.

To turn the console off, set `webui_enabled: false`. `/ui/health`, `/ui/trace` and `/ui/config` then return 404, while the JSON endpoints `/health` and `/trace` keep working:

```yaml
monitoring:
  webui_enabled: false
```

## Notes

- Health endpoints do not require authentication. Missing, invalid, or temporarily unverifiable API keys use the public view, which only includes credentials without `scopes`
- The `/health` path is hardcoded and cannot be reconfigured
- Proxy credential statistics, model metadata, and provider scopes are synced from remote `/health` endpoints every 30 seconds
