#!/usr/bin/env python3
"""Generate study-era dynasty classifications from the prespecified rule."""

from __future__ import annotations

import pandas as pd

from identification_utils import BASELINE_OUT, MANUAL, OUT, franchise_code


WINDOW = 4
MIN_TITLES = 2
MIN_FINALS = 3
CLASSIFICATION_START = 2008
CLASSIFICATION_END = 2025


def qualifying_teams(finals: pd.DataFrame, season_end: int) -> tuple[set[str], dict[str, dict]]:
    prior = finals[
        (finals["season_end"] >= season_end - WINDOW)
        & (finals["season_end"] <= season_end - 1)
    ]
    teams = sorted(set(prior["champion"]).union(prior["runner_up"]))
    details = {}
    qualifying = set()
    for team in teams:
        titles = int((prior["champion"] == team).sum())
        appearances = int((prior["champion"] == team).sum() + (prior["runner_up"] == team).sum())
        details[team] = {
            "titles_in_prior_4": titles,
            "finals_in_prior_4": appearances,
        }
        if titles >= MIN_TITLES or appearances >= MIN_FINALS:
            qualifying.add(team)
    return qualifying, details


def build_mechanical_classification(finals: pd.DataFrame) -> pd.DataFrame:
    maps = {}
    detail_maps = {}
    for season in range(CLASSIFICATION_START, CLASSIFICATION_END + 1):
        maps[season], detail_maps[season] = qualifying_teams(finals, season)
    ever = sorted(set().union(*maps.values()))
    rows = []
    for team in ever:
        qualified_before = False
        first_qualification = min(season for season, teams in maps.items() if team in teams)
        for season in range(CLASSIFICATION_START, CLASSIFICATION_END + 1):
            qualifies = team in maps[season]
            prior_qualifies = team in maps.get(season - 1, set())
            if qualifies and not prior_qualifies:
                state = "regained" if qualified_before else "gained"
            elif qualifies:
                state = "retained"
            elif prior_qualifies:
                state = "lost"
            else:
                state = "nonqualifying"
            detail = detail_maps[season].get(team, {"titles_in_prior_4": 0, "finals_in_prior_4": 0})
            rows.append(
                {
                    "definition": "mechanical_4yr_2titles_or_3finals",
                    "franchise": team,
                    "season_end": season,
                    "qualifies": qualifies,
                    "transition_state": state,
                    "first_qualifying_season": first_qualification,
                    "event_time": season - first_qualification,
                    "lookback_start": season - WINDOW,
                    "lookback_end": season - 1,
                    **detail,
                    "uses_only_completed_prior_seasons": True,
                }
            )
            qualified_before = qualified_before or qualifies
    return pd.DataFrame(rows)


def build_published_classification() -> pd.DataFrame:
    source = pd.read_csv(MANUAL / "dynasty_map.csv")
    maps = {
        int(row.season_end): set(str(row.dynasty_teams).replace(" ", "").split(","))
        for row in source.itertuples()
        if pd.notna(row.dynasty_teams)
    }
    ever = sorted(set().union(*maps.values()))
    rows = []
    for team in ever:
        first = min(season for season, teams in maps.items() if team in teams)
        qualified_before = False
        for season in range(CLASSIFICATION_START, CLASSIFICATION_END + 1):
            qualifies = team in maps.get(season, set())
            prior = team in maps.get(season - 1, set())
            if qualifies and not prior:
                state = "regained" if qualified_before else "gained"
            elif qualifies:
                state = "retained"
            elif prior:
                state = "lost"
            else:
                state = "nonqualifying"
            rows.append(
                {
                    "definition": "published_manual_map_sensitivity",
                    "franchise": team,
                    "season_end": season,
                    "qualifies": qualifies,
                    "transition_state": state,
                    "first_qualifying_season": first,
                    "event_time": season - first,
                    "lookback_start": pd.NA,
                    "lookback_end": pd.NA,
                    "titles_in_prior_4": pd.NA,
                    "finals_in_prior_4": pd.NA,
                    "uses_only_completed_prior_seasons": pd.NA,
                }
            )
            qualified_before = qualified_before or qualifies
    return pd.DataFrame(rows)


def transition_tests(classification: pd.DataFrame) -> pd.DataFrame:
    expected = [
        ("SAS", 2009, True),
        ("SAS", 2010, False),
        ("LAL", 2010, False),
        ("LAL", 2011, True),
        ("MIA", 2013, False),
        ("MIA", 2014, True),
        ("CLE", 2017, False),
        ("CLE", 2018, True),
        ("GSW", 2017, False),
        ("GSW", 2018, True),
        ("GSW", 2021, True),
        ("GSW", 2022, False),
    ]
    rows = []
    for franchise, season, value in expected:
        found = classification[
            (classification["franchise"] == franchise)
            & (classification["season_end"] == season)
        ]
        actual = bool(found["qualifies"].iloc[0]) if len(found) else False
        rows.append(
            {
                "test": f"{franchise}_{season}",
                "expected": value,
                "actual": actual,
                "passed": actual == value,
            }
        )
    output = pd.DataFrame(rows)
    if not output["passed"].all():
        raise AssertionError("Dynasty transition boundary tests failed")
    return output


def attach_to_analysis(mechanical: pd.DataFrame, published: pd.DataFrame) -> pd.DataFrame:
    data = pd.read_csv(BASELINE_OUT / "analysis_team_games.csv", parse_dates=["date"])
    data = data[~data["is_manual_added"].astype(bool)].copy()
    data["franchise"] = data["team"].map(franchise_code)
    data["team_season_cluster"] = data["franchise"] + "_" + data["season_end"].astype(str)

    mechanical_map = mechanical.set_index(["franchise", "season_end"])["qualifies"].to_dict()
    published_map = published.set_index(["franchise", "season_end"])["qualifies"].to_dict()
    first_map = mechanical.groupby("franchise")["first_qualifying_season"].first().to_dict()
    data["dynasty_mechanical"] = data.apply(
        lambda row: bool(mechanical_map.get((row["franchise"], int(row["season_end"])), False)), axis=1
    )
    data["dynasty_published_map"] = data.apply(
        lambda row: bool(published_map.get((row["franchise"], int(row["season_end"])), False)), axis=1
    )
    data["ever_dynasty_mechanical"] = data["franchise"].isin(first_map)
    data["first_qualifying_season"] = data["franchise"].map(first_map)
    data["event_time"] = data["season_end"] - data["first_qualifying_season"]
    return data


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    finals = pd.read_csv(MANUAL / "nba_finals_history.csv")
    mechanical = build_mechanical_classification(finals)
    published = build_published_classification()
    combined = pd.concat([mechanical, published], ignore_index=True)
    combined.to_csv(OUT / "franchise_season_dynasty_classification.csv", index=False)
    tests = transition_tests(mechanical)
    tests.to_csv(OUT / "dynasty_transition_boundary_tests.csv", index=False)

    analysis = attach_to_analysis(mechanical, published)
    analysis.to_csv(OUT / "analysis_dataset_with_transitions.csv", index=False)

    comparison = (
        analysis.groupby(["season_end", "franchise"], as_index=False)
        .agg(
            published=("dynasty_published_map", "first"),
            mechanical=("dynasty_mechanical", "first"),
            observations=("gap", "size"),
        )
    )
    comparison = comparison[comparison["published"] != comparison["mechanical"]]
    comparison.to_csv(OUT / "published_vs_mechanical_classification_differences.csv", index=False)

    memo = f"""# Dynasty Transition Construction Memo

The prespecified mechanical rule classifies a franchise in season Y when, in
completed seasons Y-4 through Y-1, it won at least {MIN_TITLES} championships or
appeared in at least {MIN_FINALS} Finals. The current season and future seasons
are never used. The study-era classification starts in {CLASSIFICATION_START},
matching the scope of the repository's dynasty generator.

The current published analysis instead reads `data/manual/dynasty_map.csv`.
That map does not exactly reproduce the stated trailing-four-season rule. The
extension therefore uses the mechanical classification as its primary treatment
and reports the published map as a labeled sensitivity; it does not alter the
frozen published baseline.

All {len(tests)} programmed transition-boundary tests passed. The merged
extension dataset contains {len(analysis):,} automated team-game observations;
the fourteen rows arising from the seven manual 2023 games remain excluded.
"""
    (OUT / "dynasty_transition_memo.md").write_text(memo)
    print(f"Wrote dynasty transition outputs to {OUT}")


if __name__ == "__main__":
    main()
