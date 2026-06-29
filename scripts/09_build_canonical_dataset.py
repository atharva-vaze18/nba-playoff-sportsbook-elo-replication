#!/usr/bin/env python3
"""Build the canonical team-game dataset with predetermined prominence measures."""

from __future__ import annotations

import numpy as np
import pandas as pd

from identification_utils import BASELINE_OUT, MANUAL, ROOT


OUT = ROOT / "outputs" / "final_audit"
RAW = ROOT / "data" / "raw"

ALIASES = {
    "BRK": "BKN", "NJN": "BKN", "CHO": "CHA", "PHO": "PHX", "WAS": "WSH",
    "NOH": "NOP", "NOK": "NOP", "CHH": "NOP", "SEA": "OKC", "VAN": "MEM",
}

ROUND_DEPTH = {
    "p": 0.5,
    "q": 1.0,
    "t": 1.0,
    "True": 1.0,
    "true": 1.0,
    "s": 2.0,
    "c": 3.0,
    "f": 4.0,
}


def franchise(team: str) -> str:
    text = str(team).strip()
    return ALIASES.get(text, text)


def finals_metrics(finals: pd.DataFrame, team: str, season: int) -> dict:
    prior3 = finals[(finals.season_end < season) & (finals.season_end >= season - 3)]
    prior7 = finals[(finals.season_end < season) & (finals.season_end >= season - 7)]
    prior1 = finals[finals.season_end == season - 1]
    return {
        "championships_prior_3": int((prior3.champion == team).sum()),
        "championships_prior_7": int((prior7.champion == team).sum()),
        "finals_prior_3": int((prior3.champion == team).sum() + (prior3.runner_up == team).sum()),
        "finals_prior_7": int((prior7.champion == team).sum() + (prior7.runner_up == team).sum()),
        "runner_up_prior_7": int((prior7.runner_up == team).sum()),
        "defending_champion": int((prior1.champion == team).any()),
        "prior_year_finalist": int(((prior1.champion == team) | (prior1.runner_up == team)).any()),
    }


def historical_team_seasons() -> pd.DataFrame:
    elo = pd.read_csv(RAW / "nba_elo_neil.csv")
    elo["franchise"] = elo.team1.map(franchise)
    elo["won"] = (elo.score1.astype(float) > elo.score2.astype(float)).astype(float)
    regular = (
        elo[elo.playoff.isna()]
        .groupby(["franchise", "season"], as_index=False)
        .agg(regular_wins=("won", "sum"), regular_games=("won", "size"), regular_win_pct=("won", "mean"))
    )
    playoffs = elo[elo.playoff.notna()].copy()
    playoffs["round_depth"] = playoffs.playoff.astype(str).map(ROUND_DEPTH).fillna(1.0)
    playoff_seasons = (
        playoffs.groupby(["franchise", "season"], as_index=False)
        .agg(playoff_appearance=("won", "size"), playoff_depth=("round_depth", "max"))
    )
    playoff_seasons["playoff_appearance"] = 1
    panel = regular.merge(playoff_seasons, on=["franchise", "season"], how="left")
    panel["playoff_appearance"] = panel.playoff_appearance.fillna(0).astype(int)
    panel["playoff_depth"] = panel.playoff_depth.fillna(0.0)
    return panel


def lagged_performance_metrics(panel: pd.DataFrame, team: str, season: int) -> dict:
    history = panel[panel.franchise == team].set_index("season")

    def weighted_win_pct(start: int, end: int):
        rows = history.loc[(history.index >= start) & (history.index <= end)]
        games = rows.regular_games.sum()
        return float(rows.regular_wins.sum() / games) if games > 0 else np.nan

    prior = history.loc[season - 1] if season - 1 in history.index else None
    consecutive = 0
    for prior_season in range(season - 1, int(history.index.min()) - 1, -1):
        if prior_season in history.index and int(history.loc[prior_season, "playoff_appearance"]) == 1:
            consecutive += 1
        else:
            break
    return {
        "prior_season_win_pct": float(prior.regular_win_pct) if prior is not None else np.nan,
        "rolling_3_regular_win_pct": weighted_win_pct(season - 3, season - 1),
        "rolling_7_regular_win_pct": weighted_win_pct(season - 7, season - 1),
        "prior_season_playoff_depth": float(prior.playoff_depth) if prior is not None else 0.0,
        "consecutive_playoff_appearances": consecutive,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(BASELINE_OUT / "analysis_team_games.csv", parse_dates=["date"])
    data = data[~data.is_manual_added.astype(bool)].copy()
    data["franchise"] = data.team.map(franchise)
    data["opponent_franchise"] = data.opponent.map(franchise)
    data["team_season_cluster"] = data.franchise + "_" + data.season_end.astype(int).astype(str)

    classifications = pd.read_csv(OUT / "canonical_franchise_season_classification.csv")
    lookup = classifications.set_index(["franchise", "season_end"])
    for column in [
        "published_map", "strict_mechanical", "canonical",
        "implemented_asymmetric_helper", "legacy_four_year_only",
    ]:
        values = lookup[column].to_dict()
        data[f"dynasty_{column}"] = data.apply(
            lambda row: bool(values.get((row.franchise, int(row.season_end)), False)), axis=1
        )

    finals = pd.read_csv(MANUAL / "nba_finals_history.csv")
    finals["champion"] = finals.champion.map(franchise)
    finals["runner_up"] = finals.runner_up.map(franchise)
    performance = historical_team_seasons()
    units = data[["franchise", "season_end"]].drop_duplicates().copy()
    final_rows, performance_rows = [], []
    for row in units.itertuples(index=False):
        final_rows.append({"franchise": row.franchise, "season_end": row.season_end, **finals_metrics(finals, row.franchise, int(row.season_end))})
        performance_rows.append({"franchise": row.franchise, "season_end": row.season_end, **lagged_performance_metrics(performance, row.franchise, int(row.season_end))})
    unit_metrics = pd.DataFrame(final_rows).merge(pd.DataFrame(performance_rows), on=["franchise", "season_end"])

    continuous = [
        "championships_prior_3", "championships_prior_7", "finals_prior_3", "finals_prior_7",
        "runner_up_prior_7", "prior_season_win_pct", "rolling_3_regular_win_pct",
        "rolling_7_regular_win_pct", "prior_season_playoff_depth", "consecutive_playoff_appearances",
    ]
    standardization = []
    for column in continuous:
        mean = float(unit_metrics[column].mean())
        sd = float(unit_metrics[column].std(ddof=0))
        unit_metrics[f"z_{column}"] = (unit_metrics[column] - mean) / sd
        standardization.append({"variable": column, "unit_mean": mean, "unit_sd": sd, "units": len(unit_metrics)})

    # Equal-weight index fixed before outcome estimation. Finals appearances and
    # titles are intentionally kept as documented candidates despite overlap.
    index_components = [
        "z_championships_prior_7", "z_finals_prior_7", "z_rolling_3_regular_win_pct",
        "z_prior_season_playoff_depth", "z_consecutive_playoff_appearances",
    ]
    unit_metrics["recent_success_index_raw"] = unit_metrics[index_components].mean(axis=1)
    index_mean = float(unit_metrics.recent_success_index_raw.mean())
    index_sd = float(unit_metrics.recent_success_index_raw.std(ddof=0))
    unit_metrics["recent_success_index"] = (unit_metrics.recent_success_index_raw - index_mean) / index_sd
    standardization.append({"variable": "recent_success_index_raw", "unit_mean": index_mean, "unit_sd": index_sd, "units": len(unit_metrics)})
    pd.DataFrame(standardization).to_csv(OUT / "prominence_standardization_parameters.csv", index=False)
    unit_metrics.to_csv(OUT / "franchise_season_prominence_measures.csv", index=False)

    data = data.merge(unit_metrics, on=["franchise", "season_end"], how="left", validate="many_to_one")
    required = ["canonical", "recent_success_index", "rolling_3_regular_win_pct", "prior_season_win_pct"]
    if data[[f"dynasty_{required[0]}"] + required[1:]].isna().any().any():
        raise AssertionError("Missing canonical or prominence values")
    data.to_csv(OUT / "canonical_analysis_team_games.csv", index=False)

    memo = """# Predetermined Prominence Data Memo

All prominence measures use seasons completed before the season being priced.
Championship and Finals counts come from `nba_finals_history.csv`. Regular-season
win percentages, playoff appearances, and prior playoff depth come from the
preserved `nba_elo_neil.csv`; no current-season outcomes enter a season-level
measure. Franchise aliases preserve relocation continuity for New Jersey/
Brooklyn, Seattle/Oklahoma City, Vancouver/Memphis, and the original Charlotte/
New Orleans franchise.

The primary continuous index is the equally weighted mean of standardized
seven-year championships, seven-year Finals appearances, rolling three-season
regular-season win percentage, prior-season playoff depth, and consecutive
playoff appearances, standardized again across franchise-season units. Its
components and weights were fixed before estimating gap regressions. It is a
descriptive prominence index, not a structural latent-variable estimate.

Conference Finals appearances and playoff-series wins were not added because
the preserved source does not provide a clean, uniform series identifier across
the full historical window. No superstar measure is constructed in this step.
"""
    (OUT / "prominence_data_memo.md").write_text(memo)
    print(f"Wrote canonical analysis dataset with {len(data):,} rows")


if __name__ == "__main__":
    main()
