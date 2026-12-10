# Property tests

Scaffolded in Week 1 alongside `hypothesis` (a dev dependency) for
property-based tests of invariants such as the ledger's cash/share
non-negativity and the point-in-time `known_at <= session` rule. None
have been written yet -- `ci.yml` and `pyproject.toml`'s `testpaths`
already reference this directory, so it's kept here (via this file,
since git does not track empty directories) rather than removed.
