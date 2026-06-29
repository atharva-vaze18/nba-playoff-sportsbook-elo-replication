# Classification Reconciliation Memo

## Canonical Boolean rule

The intended rule is **(A OR B) AND C**. In the seven completed seasons before
season S, a franchise must have (A) at least two championships or (B) at least
three Finals appearances, and (C) at least one championship in the four
completed seasons before S. This interpretation is stated explicitly in
`sleeping_giant_extended/FINDINGS.md`, `CLAUDE_SUMMARY.md`, and the production
`build_dynasty_map(..., window_years=7, require_recent_chip=True,
recent_window=4)` call.

The preserved published map matches this strict mechanical rule in every
franchise-season from 2008 through 2025. It contains no manual exceptions.
It is therefore the canonical map, selected from the documented rule before
examining any regression effect.

## Source of the apparent eight-cell discrepancy

The prior interim extension used the legacy four-year-only classifier in
`nba_playoff_mispricing/scripts/generate_dynasty_map.py`. That code treats four
years as the achievement window. The final research pipeline instead treats
seven years as the achievement window and four years only as a recency gate.
Among observed team-seasons, this wrong-rule selection creates exactly
8 discrepant cells and affects 691
team-game observations. None is caused by relocation, season indexing,
current-season leakage, or a manual override.

The helper `teams_for_dynasty_definition()` also contained a separate asymmetric
Boolean implementation, `A OR (B AND C)`. It has been corrected to `(A OR B)
AND C`; the main published analysis was unaffected because it read the preserved
map directly.
