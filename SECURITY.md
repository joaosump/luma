# Security

## Deployment model

`luma-server` has no authentication, no API keys and no TLS. It is meant to run on localhost or on a trusted network.
It listens on `127.0.0.1:8090` by default; with `--host 0.0.0.0` (or any other non-loopback address) anyone who can
reach the port can:

- run generations on the model, using the GPUs, CPU and memory of the machine;
- read the dashboard and the metrics API (`/metrics/*`: timings, token counts and expert placement of recent
  requests, not their text), the server's properties (`/props`, `/slots`) and the chat playground.

To serve beyond a trusted network, put the server behind a reverse proxy or gateway that adds authentication and TLS,
and restrict the port with a firewall. `LUMA_WEB_UI=0` turns off the dashboard and playground pages; see
[docs/settings.md](docs/settings.md).

## Supported versions

Security fixes go into the latest release on `main`. Older releases are not patched; update with `git pull` and a
rebuild (see [CHANGELOG.md](CHANGELOG.md)).

## Reporting a vulnerability

Report vulnerabilities privately through GitHub's private vulnerability reporting: the **Security** tab of
[the repository](https://github.com/joaosump/luma/security), then **Report a vulnerability**. Do not open a public
issue or pull request for a vulnerability.

Include the Luma version (`luma-server --version`), the request or input that triggers the problem, what it leads to
(crash, memory disclosure, file access, code execution, ...) and the server log. Reports are acknowledged through the
advisory; once a fix is released, the advisory is published with credit to the reporter unless they ask otherwise.

The lack of authentication described above is by design and is not a vulnerability in itself; a way to bypass the
localhost default, read or write files outside the configured paths, crash the server or read another request's data
is.
