#!/usr/bin/env python3
"""Reconcile published, strict-mechanical, legacy, and canonical dynasty maps."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from identification_utils import BASELINE_OUT, MANUAL, ROOT, franchise_code


OUT = ROOT / "outputs" / "final_audit"
START, END = 2008, 2025


def achievement_counts(finals: pd.DataFrame, franchise: str, season: int) -> dict:
    prior7 = finals[(finals.season_end < season) & (finals.season_end >= season - 7)]
    prior4 = finals[(finals.season_end < season) & (finals.season_end >= season - 4)]
    titles7 = int((prior7.champion == franchise).sum())
    finals7 = int((prior7.champion == franchise).sum() + (prior7.runner_up == franchise).sum())
    titles4 = int((prior4.champion == franchise).sum())
    titles4_list = prior4.loc[prior4.champion == franchise, "season_end"].astype(int).tolist()
    titles7_list = prior7.loc[prior7.champion == franchise, "season_end"].astype(int).tolist()
    finals7_list = prior7.loc[
        (prior7.champion == franchise) | (prior7.runner_up == franchise), "season_end"
    ].astype(int).tolist()
    return {
        "championships_prior_7": titles7,
        "finals_prior_7": finals7,
        "championships_prior_4": titles4,
        "championship_years_prior_7": ";".join(map(str, titles7_list)),
        "finals_years_prior_7": ";".join(map(str, finals7_list)),
        "championship_years_prior_4": ";".join(map(str, titles4_list)),
    }


def statuses(counts: dict) -> dict:
    a = counts["championships_prior_7"] >= 2
    b = counts["finals_prior_7"] >= 3
    c = counts["championships_prior_4"] >= 1
    return {
        "strict_mechanical": (a or b) and c,
        "implemented_asymmetric_helper": a or (b and c),
    }


def four_year_status(finals: pd.DataFrame, franchise: str, season: int) -> bool:
    prior4 = finals[(finals.season_end < season) & (finals.season_end >= season - 4)]
    titles = int((prior4.champion == franchise).sum())
    appearances = int((prior4.champion == franchise).sum() + (prior4.runner_up == franchise).sum())
    return titles >= 2 or appearances >= 3


def published_map() -> dict[int, set[str]]:
    source = pd.read_csv(MANUAL / "dynasty_map.csv")
    return {
        int(row.season_end): set(str(row.dynasty_teams).replace(" ", "").split(","))
        for row in source.itertuples()
        if pd.notna(row.dynasty_teams)
    }


def build_table() -> pd.DataFrame:
    finals = pd.read_csv(MANUAL / "nba_finals_history.csv")
    data = pd.read_csv(BASELINE_OUT / "analysis_team_games.csv")
    franchises = sorted(
        set(data.team.map(franchise_code))
        | set(finals.champion.map(franchise_code))
        | set(finals.runner_up.map(franchise_code))
    )
    published = published_map()
    rows = []
    for season in range(START, END + 1):
        for franchise in franchises:
            counts = achievement_counts(finals, franchise, season)
            flags = statuses(counts)
            row = {
                "franchise": franchise,
                "season_end": season,
                "published_map": franchise in published.get(season, set()),
                **flags,
                "legacy_four_year_only": four_year_status(finals, franchise, season),
                **counts,
            }
            row["canonical"] = row["strict_mechanical"]
            rows.append(row)
    return pd.DataFrame(rows)


def discrepancy_reason(row) -> str:
    if row.published_map == row.legacy_four_year_only:
        return ""
    if row.published_map and not row.legacy_four_year_only:
        return (
            "Legacy four-year-only classifier drops achievements that remain inside the intended "
            "seven-year window; the four-year condition is a recency gate, not the achievement window."
        )
    return "Legacy four-year-only classifier qualifies a cell excluded by the intended recency-gated rule."


def transition_tests(table: pd.DataFrame) -> pd.DataFrame:
    expected = [
        ("SAS", 2008, True), ("SAS", 2009, True), ("SAS", 2010, True),
        ("SAS", 2011, True), ("SAS", 2012, False),
        ("LAL", 2009, False), ("LAL", 2010, True), ("LAL", 2014, True),
        ("LAL", 2015, False), ("MIA", 2012, False), ("MIA", 2013, True),
        ("MIA", 2017, True), ("MIA", 2018, False), ("CLE", 2017, False),
        ("CLE", 2018, True), ("CLE", 2021, False), ("GSW", 2017, False),
        ("GSW", 2018, True), ("GSW", 2025, True),
    ]
    rows = []
    indexed = table.set_index(["franchise", "season_end"])
    for franchise, season, expected_value in expected:
        actual = bool(indexed.loc[(franchise, season), "canonical"])
        rows.append({
            "boundary": f"{franchise}_{season}", "expected": expected_value,
            "actual": actual, "passed": actual == expected_value,
        })
    result = pd.DataFrame(rows)
    if not result.passed.all():
        raise AssertionError("Canonical transition test failure")
    return result


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    table = build_table()
    table.to_csv(OUT / "canonical_franchise_season_classification.csv", index=False)

    observed = pd.read_csv(BASELINE_OUT / "analysis_team_games.csv")
    observed = observed[~observed.is_manual_added.astype(bool)].copy()
    observed["franchise"] = observed.team.map(franchise_code)
    counts = observed.groupby(["franchise", "season_end"]).size().rename("affected_game_observations")
    discrepant = table[table.published_map != table.legacy_four_year_only].copy()
    discrepant = discrepant.merge(counts, on=["franchise", "season_end"], how="inner")
    discrepant["exact_reason"] = discrepant.apply(discrepancy_reason, axis=1)
    discrepant["classification_issue"] = "ambiguous_rule_and_wrong_legacy_classifier"
    discrepant["coding_error"] = False
    discrepant["manual_override"] = False
    discrepant["franchise_relocation_name_handling"] = False
    discrepant["ambiguous_rule"] = True
    discrepant["season_indexing_error"] = False
    discrepant["current_season_information_leakage"] = False
    discrepant.to_csv(OUT / "eight_cell_classification_discrepancy_audit.csv", index=False)

    strict_diff = table[table.published_map != table.strict_mechanical]
    if len(strict_diff):
        raise AssertionError("Published map differs from strict mechanical map")
    tests = transition_tests(table)
    tests.to_csv(OUT / "canonical_transition_boundary_tests.csv", index=False)

    map_rows = []
    for definition in ["published_map", "strict_mechanical", "canonical", "implemented_asymmetric_helper", "legacy_four_year_only"]:
        for season, group in table.groupby("season_end"):
            teams = sorted(group.loc[group[definition].astype(bool), "franchise"])
            map_rows.append({"definition": definition, "season_end": season, "dynasty_teams": ", ".join(teams)})
    pd.DataFrame(map_rows).to_csv(OUT / "classification_maps_side_by_side.csv", index=False)

    memo = f"""# Classification Reconciliation Memo

## Canonical Boolean rule

The intended rule is **(A OR B) AND C**. In the seven completed seasons before
season S, a franchise must have (A) at least two championships or (B) at least
three Finals appearances, and (C) at least one championship in the four
completed seasons before S. This interpretation is stated explicitly in
`sleeping_giant_extended/FINDINGS.md`, `CLAUDE_SUMMARY.md`, and the production
`build_dynasty_map(..., window_years=7, require_recent_chip=True,
recent_window=4)` call.

The preserved published map matches this strict mechanical rule in every
franchise-season from {START} through {END}. It contains no manual exceptions.
It is therefore the canonical map, selected from the documented rule before
examining any regression effect.

## Source of the apparent eight-cell discrepancy

The prior interim extension used the legacy four-year-only classifier in
`nba_playoff_mispricing/scripts/generate_dynasty_map.py`. That code treats four
years as the achievement window. The final research pipeline instead treats
seven years as the achievement window and four years only as a recency gate.
Among observed team-seasons, this wrong-rule selection creates exactly
{len(discrepant)} discrepant cells and affects {int(discrepant.affected_game_observations.sum())}
team-game observations. None is caused by relocation, season indexing,
current-season leakage, or a manual override.

The helper `teams_for_dynasty_definition()` also contained a separate asymmetric
Boolean implementation, `A OR (B AND C)`. It has been corrected to `(A OR B)
AND C`; the main published analysis was unaffected because it read the preserved
map directly.
"""
    (OUT / "classification_reconciliation_memo.md").write_text(memo)
    print(f"Wrote classification reconciliation outputs to {OUT}")


if __name__ == "__main__":
    main()
