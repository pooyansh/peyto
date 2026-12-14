# Console

A small read-only web console for watching the platform work. It never writes: it connects as
`console_role` (migration `050_console.sql`), which has `SELECT` on `core.chains`, `core.jobs`,
`core.runs`, `core.promotions`, `forecast.published`, `forecast.forecasts` and the tables and
views of the `monitoring` schema (migration `080_monitoring.sql`), and nothing else.
Each request also opens its connection with `default_transaction_read_only=on` and a 5 s
statement timeout.

## Pages

| Path | Shows |
| --- | --- |
| `/` | Queue depth per queue and state, oldest pending age, deferred jobs, live leases, latest chains |
| `/chains`, `/chains/{id}` | Chains (filter with `?spec=`) and one chain's steps and attempts |
| `/runs` | Per-attempt runs with `as_of`, outcome and duration (`?job=<id>` to filter) |
| `/publishing`, `/publishing/{spec}/{origin}` | Publishing ledger and a few forecast rows for one spec and origin |
| `/models` | Champion and previous champion per model, plus promotion history |
| `/accuracy` | Scored accuracy per spec, by horizon and for the newest origins (`?spec=`, `?limit=`) with cells scored, WAPE, MAE and bias per model version |
| `/time` | Time-grid preview: origin, targets and run times. Works without a database |
| `/healthz` | JSON: `{"status": "ok", "database": "up" \| "unconfigured"}`, or 503 when the database is down |

Live pages reload every 5 s; add `?refresh=0` (or use the pause link) to stop. Champions are
replayed from completed promotion rows, which are the source of truth: the champion is the latest
DONE row of `core.promotions`, and MLflow's `@champion` alias only mirrors it.
The accuracy page reads the same query as the API's `GET /v1/monitoring/{spec}/accuracy`
(`peyto.monitor.queries.accuracy_rows`), so the two always agree. Where a cell was scored more
than once, its latest score counts, and bias is the mean of forecast minus actual, so a positive
value means over-forecasting. The page is empty until the monitor has scored forecasts.
A lease is shown as expiring 120 s after its last heartbeat (`DEFAULT_LEASE_SECONDS` in the
queue client); a negative value means the next claim will reap it.

When no DSN is given, or Postgres is unreachable, pages show a banner instead of failing.

## Ways in

The console has no login of its own. Choose one of three setups, depending on who can reach the
machine.

| Setup | Address | Who can reach it | Sign-in |
| --- | --- | --- | --- |
| Direct run | `http://127.0.0.1:8002` | This machine | None |
| Local compose (`docker compose up`) | `http://127.0.0.1:8002` | This machine | None |
| Cloud overlay (`compose.cloud.yaml`) | `https://peyto.localhost:8443` through Caddy | Whoever can reach Caddy's port | SSO through Dex and oauth2-proxy |

Whenever the console is exposed beyond one machine, put it behind Caddy with SSO as the overlay
does. Binding it to another interface without a proxy gives every reader the database contents
the console shows.

### Direct run

```
uv sync --extra console
PEYTO_CONSOLE_AUTH=none uv run peyto-console --dsn postgresql://console_role@localhost:5432/forecast_app
```

Defaults: `127.0.0.1:8002`. Options: `--host`, `--port`, `--dsn`; environment: `PEYTO_CONSOLE_AUTH`
(required: `none`, `proxy` or `alb`; `none` is for local development only), `PEYTO_CONSOLE_DSN`,
`PEYTO_CONSOLE_HOST`, `PEYTO_CONSOLE_PORT`.

### Local compose

`docker compose up` publishes the console as `127.0.0.1:8002:8002`, like every other published
port in `compose.yaml`, so it is not reachable from the network. Change the mapping on purpose
if you need otherwise. The `console` service listens on port 8002 and connects as `console_role`.

### Cloud overlay with SSO

In the overlay the console publishes nothing. Caddy asks oauth2-proxy about every request, sends
unauthenticated browsers to the Dex login (`https://peyto.localhost:8443/dex`) and forwards the
signed-in user to the console in headers. The login steps, demo users and how to add a user are
in [deploy.md](deploy.md#single-sign-on-dex-and-oauth2-proxy).

## Roles from SSO groups

`PEYTO_CONSOLE_AUTH` decides whether the console trusts those headers. It has no default: with the variable unset or empty the console refuses to start (`peyto-console` exits 2), so a deployment that forgets it is not silently open.

| Value | Behaviour |
| --- | --- |
| `none` | The headers are ignored and no one is signed in, and every page is served to anyone who can reach the port. For local development only; the console logs a warning at startup. Set it explicitly (the local compose file does). |
| `proxy` | The console reads `X-Auth-Request-User`, `X-Auth-Request-Email` and `X-Auth-Request-Groups`. A request without a user gets 401, and a user whose groups grant no role gets 403. `/healthz` stays open for container probes. |

Groups map to roles, and the highest matching role wins.

| Role | Environment variable | Default group |
| --- | --- | --- |
| viewer | `PEYTO_CONSOLE_VIEWER_GROUPS` | `peyto-viewer` |
| approver | `PEYTO_CONSOLE_APPROVER_GROUPS` | `peyto-approver` |
| admin | `PEYTO_CONSOLE_ADMIN_GROUPS` | `peyto-admin` |

Each variable takes a comma-separated list, so one role can come from several groups of your
identity provider. The header comes from oauth2-proxy, which reads the `groups` claim of the ID
token. The signed-in user and role are shown in the page header.

The console is read-only, so every role sees the same pages. The approver and admin roles exist
for the actions that will need them later; the mapping and the 401 and 403 answers are already in
place.

### Behind an AWS load balancer

`PEYTO_CONSOLE_AUTH=alb` is the fourth way in, for the AWS deployment, where the application load
balancer signs the user in with `authenticate-cognito`. The ALB puts the user's claims into the
`x-amzn-oidc-data` header as an ES256 JWT. The console accepts it only when its `signer` is our
load balancer, its signature checks out against the region's public key, and it has not expired.
A request without the header gets 401, and `/healthz` stays open. The keys and the pool's JWKS
are fetched in worker threads, and a key that failed to load is not fetched again for a minute.

| Variable | Meaning |
| --- | --- |
| `PEYTO_CONSOLE_ALB_ARN` | ARN of the load balancer. Required: the console exits with status 2 without it. |
| `PEYTO_CONSOLE_ALB_REGION` | Region that serves the ALB public keys. Required. |
| `PEYTO_CONSOLE_GROUPS_CLAIM` | Claim that holds the groups, `cognito:groups` by default. It counts only as a list of strings or one string; any other type means no groups. |
| `PEYTO_CONSOLE_DEFAULT_ROLE` | Role for a user none of whose groups maps to a console role, whether or not the token has a groups claim. `none` (default) refuses such a user with 403, as proxy mode does. `viewer` opts in to read-only access for them. `approver` and `admin` are refused at startup (exit 2). |

Cognito's userinfo, which the ALB signs into `x-amzn-oidc-data`, usually has no groups. To get
roles from the user's Cognito groups, set both of these and the console reads `cognito:groups`
from the `x-amzn-oidc-accesstoken` header instead:

| Variable | Meaning |
| --- | --- |
| `PEYTO_CONSOLE_COGNITO_ISSUER` | The user pool's issuer, `https://cognito-idp.<region>.amazonaws.com/<pool id>`. |
| `PEYTO_CONSOLE_COGNITO_CLIENT_ID` | The id of the ALB's app client. |

Setting only one of the two is a startup error. The console accepts the access token only when its
signature verifies against the pool's JWKS (fetched from the issuer and cached), `token_use` is
`access`, `client_id` is the ALB client, `iss` is the issuer, it has not expired, and its `sub`
equals the `sub` of the ALB-signed `x-amzn-oidc-data`. A missing or failing access token gives
`PEYTO_CONSOLE_DEFAULT_ROLE` (a 403 unless you opted in to `viewer`) and never more, and the
console logs which check failed without any token contents. With these variables set, groups in `x-amzn-oidc-data` itself are ignored, and
the console also requires that token's `iss` to equal the issuer and the `client` field of its
header to equal the client id (401 otherwise).

Never use `proxy` mode on AWS. The ALB forwards whatever headers the client sent, so a
proxy-style identity header could be forged. Only the ALB-signed `x-amzn-oidc-data` is
trustworthy there, and in `alb` mode the proxy headers are ignored.

### Trusted proxy

Header authentication is only safe when no client can set the headers itself. Network placement
does not give that: in the overlay the console publishes no port, but every container on its
networks can still send it a request with forged `X-Auth-Request-*` headers. So the console in
proxy mode requires a shared secret as well:

- `PEYTO_CONSOLE_PROXY_TOKEN` (or `PEYTO_CONSOLE_PROXY_TOKEN_FILE`, the usual `/run/secrets`
  convention) holds it. The console refuses to start in proxy mode without it.
- Every request except `/healthz` must carry it in `X-Peyto-Proxy-Secret`. It is compared with
  `hmac.compare_digest`, and a request without it, or with a wrong one, gets 403 before any
  identity header is read.
- Caddy adds the header when it forwards to the console (from `secrets/console_proxy_secret`,
  generated by `peyto-secrets`), and removes any `X-Peyto-Proxy-Secret` and `X-Auth-Request-*`
  header the client sent. Caddy also sets the identity headers from oauth2-proxy's answer.

If you run `PEYTO_CONSOLE_AUTH=proxy` elsewhere, keep all of this: the proxy must overwrite the
identity headers and add the secret, and the secret must be known to the proxy and the console
only, or anyone who can reach the console can claim the admin role.

The console is optional: `import peyto` never imports it, and the extra adds `fastapi`,
`uvicorn`, `jinja2` and `psycopg`.
