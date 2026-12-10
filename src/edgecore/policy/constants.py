"""Default risk/cost constants for paper runs (blueprint §02 "Forecast,
controller and risk").

These are explicit, tagged *defaults for paper trials*, not founder-approved
production limits — see DECISIONS.md. Nothing reads these silently; every
decision trace records which constants were bound for that run.
"""

from __future__ import annotations

CASH_FLOOR = 0.05
"""Minimum fraction of NAV held as cash at all times."""

NAME_CAP = 0.10
"""Maximum portfolio weight for any single instrument."""

SECTOR_CAP = 0.25
"""Maximum combined portfolio weight for any single sector."""

MAX_ORDER_ADV_FRACTION = 0.05
"""Maximum single order size as a fraction of trailing average daily volume."""
