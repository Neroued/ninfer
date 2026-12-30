# NInfer Web Dashboard

Monitor one or more NInfer services from a standalone Node.js server. It collects
metrics, requests, and events over HTTP and serves the built UI from the same port.
No CMake build is required.

Switch targets in the top bar. The dashboard detects the service and adapts its tabs.

- **Direct `ninfer-serve`** shows execution, latency, throughput, and memory pressure.
- **Cluster `ninfer-router`** shows routing and topology. In **Live → Topology**,
  select a connected worker to fetch its details through the router on demand.
  Worker drill-down is live only.
- **History** groups data by target and service session. SQLite uses write-ahead
  logging (WAL) and stores individual samples plus minute and hourly aggregates.

## Local quick start

Use Node.js 22.12 or newer. Run these commands from the repository root.

```sh
cd dashboard
npm ci && npm run build
cp config.example.json config.local.json
# Edit targets and remove "host" for a localhost-only listener.
npm start
```

Open <http://localhost:8899>. The [example](config.example.json) explicitly binds
all interfaces. Keep only the targets you use and check their ports. For a single
local server on port 8000 you can skip the copy and run with the built-in defaults.

For development, stop `npm start` and run `npm run dev:server` and `npm run dev`
in separate terminals in `dashboard/`. Open the URL printed by Vite. Its `/api`
proxy expects the dashboard server at `http://localhost:8899`.

## Docker and Compose

Run the following from `dashboard/`. The [image](Dockerfile) runs as the non-root
`node` user and defaults to a host service at `http://host.docker.internal:8000`.

```sh
docker build -t ninfer-dashboard .
docker run --rm -p 127.0.0.1:8899:8899 \
  --add-host host.docker.internal:host-gateway \
  -v dashboard-data:/data ninfer-dashboard
```

For [Compose](compose.yaml), save this configuration as `config.local.json`
before startup to monitor the same host service.

```json
{
  "host": "0.0.0.0",
  "port": 8899,
  "database": "/data/monitor.sqlite",
  "target_url": "http://host.docker.internal:8000"
}
```

```sh
DASHBOARD_PORT=127.0.0.1:8899 docker compose up -d --build
docker compose ps
```

Open <http://localhost:8899>. Run `docker compose down` to stop the service.
Compose sets `NINFER_DASHBOARD_CONFIG` to the read-only mount `/config/config.json`
and persists `/data` in a named volume. **Relative database paths resolve beside
the config file.**
Use `/data/monitor.sqlite` so SQLite and its WAL stay on the volume. Make the
config readable by `node`. Inside the container, `localhost` refers to the container.
Compose maps `host.docker.internal` to the host gateway on Linux. The host service
must listen on an address reachable from that gateway.

Keep the container listening on `0.0.0.0:8899`. `DASHBOARD_PORT` controls the
published address and port. If omitted, Compose publishes 8899 on all interfaces.
The example above restricts access to the local machine.

## Configuration

The server reads JSON at startup. `npm start -- --config <path>` takes precedence
over `NINFER_DASHBOARD_CONFIG`, then `config.local.json` in the working directory.
If no path is specified and that file is absent, the local server uses
`{"target_url":"http://localhost:8000"}`. Restart after editing the file.

| Key | Default | Meaning |
|---|---|---|
| `host` | `localhost` | HTTP bind address. |
| `port` | `8899` | HTTP port, 1–65535. |
| `database` | `./data/monitor.sqlite` | SQLite file relative to the config directory, or `:memory:` for temporary history. |
| `targets` | Required unless using shorthand | Nonempty array of objects with `id`, `url` and optional `name` (defaults to `id`). |
| `target_url` | Unset | Single target with ID `local` and name `Local Engine`. `engine_url` is an alias. Use exactly one of these keys or `targets`. |
| `sampling_interval_ms` | `1000` | Snapshot and metrics interval, minimum 500 ms. |
| `request_poll_interval_ms` | Effective sampling interval | Request ledger interval, minimum 500 ms. An explicit global value applies unless overridden per target. |
| `request_history_mode` | `all` | Select `all`, `errors_and_slow`, or `off` for storage of terminal requests. |
| `slow_request_ms` | `2000` | In `errors_and_slow`, retain requests whose time to first token or end-to-end latency meets or exceeds this nonnegative threshold. |
| `fine_history_hours` | `24` | Hours of individual samples, limited by total retention. |
| `history_days` | `30` | Retention in days for metrics, requests, and events. |
| `default_theme` | `paper` | Theme ID used when the browser has no valid saved selection. Unknown IDs fall back to `paper`. |
| `themes_dir` | Unset | Directory of JSON theme files relative to the config directory. |
| `themes` | `[]` | Inline array of theme definitions. |

Use unique target IDs containing only letters `A–Z` or `a–z`, digits, `.`, `_`,
and `-`. The IDs `.` and `..` are reserved. Supply HTTP(S) base URLs without
credentials, query strings, or fragments. Each target can override the four
sampling and request settings. All numeric settings are integers. Millisecond
values are capped at 2,147,483,647. Retention values must be positive.

**High-QPS clusters.** Monitor the router and drill into workers as needed.
Set `request_history_mode` to `"errors_and_slow"` to keep slow requests,
failures, rejections, cancellations, and HTTP errors. Use `"off"` to skip
request storage. Live polling continues in both modes. Increase `request_poll_interval_ms`
(for example, to `5000`) to reduce polling traffic. Longer intervals can miss
requests as the upstream ledger rotates. Periodic pruning keeps up to 100,000
terminal requests and 500,000 events per target.

## Access and diagnostics

The dashboard has no built-in authentication or TLS. Use a VPN or an
authenticated HTTPS reverse proxy for off-host access. Protect both the UI
and `/api`. `GET /api/health` checks the dashboard and SQLite connection.
Check `GET /api/targets` for upstream connectivity.

Monitoring is read-only except for the **Step Timing** switch in **Live → Execution**
on a direct server or a selected worker. It calls the diagnostic `step-timing`
endpoint without interrupting inference. Each change resets the timing window.
Turn it off after diagnosis to avoid profiling overhead.

## Themes

Choose **Paper** (light) or **Ember** (dark) in the top bar. The browser remembers
your choice. To add a theme, set `"themes_dir": "./themes"` and save a file such
as `themes/slate.json` alongside the config, or put the same object in `themes`.
Use a theme ID with letters, digits, `.`, `_`, or `-`, a display name, a `light`
or `dark` scheme, and all 18 color tokens.

```json
{
  "id": "slate",
  "name": "Slate",
  "scheme": "dark",
  "colors": {
    "bg": "#121923", "surface": "#1b2532", "plot": "#16202c",
    "ink": "#f0f6fc", "secondary": "#c8d5e2", "muted": "#a2b1c2",
    "faint": "#8193a7", "rule": "#39495d", "grid": "#2b394a",
    "decode": "#69d6c0", "decode-fill": "#69d6c026",
    "prefill": "#ffb572", "prefill-fill": "#ffb57226",
    "transfer": "#adabff", "transfer-fill": "#adabff26",
    "ok": "#91d488", "alert": "#ff8b83", "hover": "#28394d"
  }
}
```

The server loads [built-ins](shared/default_themes.ts), then `.json` files in
filename order, then inline themes. Later definitions replace matching IDs.
Invalid themes produce warnings and are skipped.

## Frontend guide

| To change | Edit |
|---|---|
| Fonts, spacing, and layout | [web/styles/tokens.css](web/styles/tokens.css) and [web/styles/layout.css](web/styles/layout.css) |
| Chart labels, units, colors, and ranges | [web/charts/series.ts](web/charts/series.ts) |
| Tabs per service | [web/tabs.ts](web/tabs.ts) |
| Metric labels, values, and worker summaries | [web/metrics.ts](web/metrics.ts) |
| Shared controls, panels, and charts | [web/components/](web/components/) |
| Page layout and panel composition | [web/views/](web/views/) |

The locally bundled [Instrument Sans](public/fonts/Instrument-Sans-OFL.txt)
and [IBM Plex Mono](public/fonts/IBM-Plex-Mono-OFL.txt) fonts are licensed
under the SIL Open Font License 1.1.
