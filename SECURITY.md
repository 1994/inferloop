# Security policy

English | [简体中文](docs/zh/SECURITY.md)

## Supported versions

The project is under active development, and security fixes land only on the latest commit of the default branch. Older commits, experimental backends such as `test-cpu` and local development configurations are not covered.

## Reporting a vulnerability

Report privately through **Security → Report a vulnerability** in this repository. Do not open a public issue or disclose details in public. Please include:

- the affected version, commit or backend;
- steps to reproduce and the smallest input;
- the impact, such as denial of service, privilege escalation or data exposure;
- any mitigation you know of.

We will assess the report and reply with a plan as soon as we have confirmed it. After a fix is published we are glad to credit you, if you agree.

## Known boundaries

- The HTTP service has no authentication, TLS or rate limiting. Deploy it only inside a trusted network.
- Model packages and journal or checkpoint files are treated as trusted input. Their origin is not verified by signature before loading.
- `agent` offers control and experiments over stdin and stdout. Do not expose it to untrusted callers.
