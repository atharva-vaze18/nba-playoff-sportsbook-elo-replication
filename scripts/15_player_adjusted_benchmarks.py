#!/usr/bin/env python3
"""Audit archived player-adjusted forecast fields and estimate sensitivities."""

from __future__ import annotations

import numpy as np
import pandas as pd

from identification_utils import (
    ROOT,
    WILD_BOOTSTRAPS,
    coefficient_record,
    design_matrix,
    fit_ols,
    wild_cluster_pvalue,
)


OUT = ROOT / "outputs" / "final_audit"
RAW = ROOT / "data" / "raw"
ALIASES = {
    "BRK": "BKN", "NJN": "BKN", "CHO": "CHA", "PHO": "PHX",
    "WAS": "WSH", "NOH": "NOP", "NOK": "NOP", "SEA": "OKC",
    "VAN": "MEM",
}


def franchise(team):
    text = str(team).strip()
    return ALIASES.get(text, text)


def attach_archived_fields(canonical):
    raw = pd.read_csv(RAW / "brodkey_odds.csv", parse_dates=["game_date"])
    raw["franchise"] = raw.abbrev_name.map(franchise)
    raw["opponent_franchise"] = raw.opp_team.map(franchise)
    fields = raw[[
        "game_date", "franchise", "opponent_franchise", "self_carm.elo_prob",
        "self_raptor_prob",
    ]].rename(columns={
        "game_date": "date", "self_carm.elo_prob": "carmelo_probability",
        "self_raptor_prob": "raptor_probability",
    })
    if fields.duplicated(["date", "franchise", "opponent_franchise"]).any():
        raise AssertionError("Duplicate archived forecast key")
    return canonical.merge(
        fields, on=["date", "franchise", "opponent_franchise"],
        how="left", validate="one_to_one",
    )


def paired_audit(df, probability_col):
    sample = df[df[probability_col].notna()].copy()
    paired = sample.merge(
        sample[["date", "franchise", "opponent_franchise", probability_col]],
        left_on=["date", "franchise", "opponent_franchise"],
        right_on=["date", "opponent_franchise", "franchise"],
        suffixes=("", "_opponent"), validate="one_to_one",
    )
    deviation = (
        paired[probability_col] + paired[f"{probability_col}_opponent"] - 1
    ).abs()
    return {
        "nonmissing_team_rows": len(sample),
        "paired_team_rows": len(paired),
        "pair_match_rate": len(paired) / len(sample),
        "max_pair_sum_deviation": deviation.max() if len(deviation) else np.nan,
        "minimum_probability": sample[probability_col].min(),
        "maximum_probability": sample[probability_col].max(),
        "playoff_team_rows": int(sample.is_playoff.sum()),
        "dynasty_playoff_team_rows": int(
            (sample.is_playoff & sample.dynasty_canonical).sum()
        ),
    }


def prepare(df, probability_col):
    sample = df[df[probability_col].notna()].copy()
    sample["benchmark_prob"] = sample[probability_col].astype(float)
    sample["benchmark_prob_sq"] = sample.benchmark_prob ** 2
    sample["benchmark_bin"] = pd.cut(
        sample.benchmark_prob.clip(0, 1), np.linspace(0, 1, 11),
        include_lowest=True, labels=[f"{i:02d}" for i in range(1, 11)],
    ).astype(str)
    sample["benchmark_gap_pct"] = 100 * (
        sample.market_prob - sample.benchmark_prob
    )
    sample["dynasty"] = sample.dynasty_canonical.astype(float)
    sample["playoff"] = sample.is_playoff.astype(float)
    sample["dynasty_x_playoff"] = sample.dynasty * sample.playoff
    sample["prominence"] = sample.recent_success_index.astype(float)
    sample["prominence_x_playoff"] = sample.prominence * sample.playoff
    sample["home"] = sample.is_home.astype(float)
    sample["unknown_home"] = sample.neutral_or_unknown_home.astype(float)
    return sample


def estimate(df, benchmark, probability_col):
    sample = prepare(df, probability_col)
    rows = []
    specs = [
        ("all_playoff_binary", sample[sample.is_playoff],
         ["dynasty", "benchmark_prob", "benchmark_prob_sq", "home", "unknown_home"],
         ["playoff_round", "season_end"], "dynasty", "series_cluster"),
        ("all_playoff_prominence", sample[sample.is_playoff],
         ["prominence", "benchmark_prob", "benchmark_prob_sq", "home", "unknown_home"],
         ["playoff_round", "season_end"], "prominence", "series_cluster"),
        ("all_games_binary_interaction", sample,
         ["dynasty", "playoff", "dynasty_x_playoff", "benchmark_prob", "benchmark_prob_sq", "home", "unknown_home"],
         ["season_end"], "dynasty_x_playoff", "team_season_cluster"),
        ("all_games_prominence_interaction", sample,
         ["prominence", "playoff", "prominence_x_playoff", "benchmark_prob", "benchmark_prob_sq", "home", "unknown_home"],
         ["season_end"], "prominence_x_playoff", "team_season_cluster"),
        ("franchise_fe_binary", sample,
         ["dynasty", "playoff", "dynasty_x_playoff", "home", "unknown_home"],
         ["franchise", "season_end", "benchmark_bin"],
         "dynasty_x_playoff", "team_season_cluster"),
    ]
    for model, frame, numeric, categorical, coefficient, cluster in specs:
        x, names = design_matrix(frame, numeric, categorical)
        result = fit_ols(frame.benchmark_gap_pct, x, names, frame[cluster])
        row = coefficient_record(
            result, coefficient, benchmark=benchmark, model=model,
            years=f"{int(frame.season_end.min())}-{int(frame.season_end.max())}",
            cluster=cluster,
        )
        row["p_value_wild_cluster"] = wild_cluster_pvalue(
            result, frame[cluster], coefficient, WILD_BOOTSTRAPS,
            seed_offset=sum(map(ord, benchmark + model)),
        )
        rows.append(row)

    y = sample.won.astype(float).to_numpy()
    p = np.clip(sample.benchmark_prob.to_numpy(float), 1e-12, 1 - 1e-12)
    market = np.clip(sample.market_prob.to_numpy(float), 1e-12, 1 - 1e-12)
    playoff = sample.is_playoff.to_numpy(bool)
    score = {
        "benchmark": benchmark,
        "years": f"{int(sample.season_end.min())}-{int(sample.season_end.max())}",
        "N": len(sample), "playoff_N": int(playoff.sum()),
        "benchmark_brier": np.mean((p - y) ** 2),
        "sportsbook_brier": np.mean((market - y) ** 2),
        "benchmark_log_loss": np.mean(-(y*np.log(p) + (1-y)*np.log(1-p))),
        "sportsbook_log_loss": np.mean(-(y*np.log(market) + (1-y)*np.log(1-market))),
        "playoff_benchmark_brier": np.mean((p[playoff] - y[playoff]) ** 2),
        "playoff_sportsbook_brier": np.mean((market[playoff] - y[playoff]) ** 2),
        "playoff_benchmark_log_loss": np.mean(-(y[playoff]*np.log(p[playoff]) + (1-y[playoff])*np.log(1-p[playoff]))),
        "playoff_sportsbook_log_loss": np.mean(-(y[playoff]*np.log(market[playoff]) + (1-y[playoff])*np.log(1-market[playoff]))),
    }
    return rows, score


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    canonical = pd.read_csv(
        OUT / "canonical_analysis_team_games.csv", parse_dates=["date"]
    )
    data = attach_archived_fields(canonical)
    data.to_csv(OUT / "player_adjusted_benchmark_analysis_dataset.csv", index=False)

    audit_rows = []
    model_rows = []
    score_rows = []
    definitions = [
        ("Archived CARMELO-linked forecast field", "carmelo_probability"),
        ("Archived RAPTOR-linked forecast field", "raptor_probability"),
    ]
    for label, column in definitions:
        audit = paired_audit(data, column)
        covered = data[data[column].notna()]
        audit_rows.append({
            "benchmark": label, "field": column,
            "years": f"{int(covered.season_end.min())}-{int(covered.season_end.max())}",
            **audit,
        })
        rows, score = estimate(data, label, column)
        model_rows.extend(rows)
        score_rows.append(score)

        paine_label = label.replace("Archived", "Paine Elo on") + " common sample"
        common = data[data[column].notna()].copy()
        rows, score = estimate(common, paine_label, "elo_prob")
        model_rows.extend(rows)
        score_rows.append(score)

    pd.DataFrame(audit_rows).to_csv(
        OUT / "player_adjusted_benchmark_field_audit.csv", index=False
    )
    pd.DataFrame(model_rows).to_csv(
        OUT / "player_adjusted_benchmark_models.csv", index=False
    )
    pd.DataFrame(score_rows).to_csv(
        OUT / "player_adjusted_benchmark_scores.csv", index=False
    )

    memo = """# Player Data and Player-Adjusted Forecast Provenance Memo

The preserved `brodkey_odds.csv` contains paired game-level fields named
`self_carm.elo_prob` for 2016-2019 and `self_raptor_prob` for 2019-2020. Both
fields are bounded probabilities, match both sides of nearly every covered game,
and sum to one within paired games. Their exact download URL, archive timestamp,
and model-version metadata were not preserved. They are therefore labeled
**archived CARMELO-linked** and **archived RAPTOR-linked forecast fields**, not
newly authenticated snapshots of a specific FiveThirtyEight release.

FiveThirtyEight's published methodology describes its player-based forecasts as
using projected lineups and player ratings and as adjusting for many injuries,
trades, and other player movement. That supports using these fields as a narrow
player-informed benchmark sensitivity. It does not show which information was
available for each historical game, and it does not turn the exercise into a
direct injury-control design.

No separate star-absence exclusion was estimated. The repository does not
contain timestamped pregame injury reports, projected lineups, or a frozen
pregame availability panel. Postgame participation would be an imperfect proxy
and would require discretionary star definitions; constructing it at this stage
would not satisfy the audit's low-discretion requirement. The mechanism remains
only partially tested through the archived player-informed forecast fields.

Methodology source:
https://fivethirtyeight.com/methodology/how-our-nba-predictions-work/
"""
    (OUT / "player_data_provenance_memo.md").write_text(memo)
    print("Wrote player-adjusted benchmark audit and estimates")


if __name__ == "__main__":
    main()
