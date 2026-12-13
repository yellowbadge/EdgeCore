# Security Policy

EdgeCore is research infrastructure (see `README.md`): no live trading,
no broker connectivity, no real financial or personal data in this
repository. The threat surface is small, but we still want to hear
about real issues.

## Reporting a vulnerability

Please report security issues privately through GitHub's
[private vulnerability reporting](https://github.com/yellowbadge/EdgeCore/security/advisories/new)
for this repository, rather than opening a public issue. Include:

- what you found and where (file/function or endpoint)
- how to reproduce it
- what you think the impact is

We'll acknowledge reports and follow up once triaged. There is currently
no bug-bounty program.

## Scope notes

- Dependency and secret scanning run via GitHub's secret scanning (with
  push protection) and Dependabot security updates, both enabled on
  this repository.
- `edgecore.api` (the read-only research API) has no deployment path
  in this repository today — nothing calls `uvicorn.run` or otherwise
  serves it outside of tests. It has no authentication of its own;
  do not expose it on a network before adding one.
