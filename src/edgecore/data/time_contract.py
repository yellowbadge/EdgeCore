"""Shared point-in-time constants (blueprint §02 "Data and time contract").

A single source of truth for "when is a session's decision cutoff" and
"when does the next session's execution happen" -- the fixture generator
and the simulator must agree on these, or "no future data can pass the
cutoff" stops being a meaningful invariant to test.
"""

from __future__ import annotations

from datetime import UTC, time

POST_CLOSE_CUTOFF_TIME = time(17, 30, tzinfo=UTC)
"""Latest wall-clock time on the session date at which a record counts as
"known then" for that session's decisions (~23:00 IST)."""

MARKET_OPEN_TIME_UTC = time(3, 45, tzinfo=UTC)
"""Representative NSE market-open timestamp (9:15 IST), used to timestamp
simulated next-session-open fills. Daily bars carry no real queue position
or intra-session timing, so this is a label, not a claim about microstructure."""
