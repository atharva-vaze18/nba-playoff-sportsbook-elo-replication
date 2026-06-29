#!/usr/bin/env python3
"""Verify benchmark comparisons on an exact common team-game sample."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from identification_utils import (
    ROOT,
    SEED,
    WILD_BOOTSTRAPS,
    coefficient_record,
    design_matrix,
    fit_ols,
    holm_adjust,
    wild_cluster_pvalue,
)


OUT = ROOT / "outputs"
AUDIT = ROOT / "outputs" / "final_audit"
RAW = ROOT / "data" / "raw"
FTE_DIR = ROOT / "data" / "external" / "fivethirtyeight"

TEAM_NAME_MAP = {
    "Hawks": "ATL", "Celtics": "BOS", "Nets": "BKN", "Hornets": "CHA",
    "Bulls": "CHI", "Cavaliers": "CLE", "Mavericks": "DAL", "Nuggets": "DEN",
    "Pistons": "DET", "Warriors": "GSW", "Rockets": "HOU", "Pacers": "IND",
    "Clippers": "LAC", "Lakers": "LAL", "Grizzlies": "MEM", "Heat": "MIA",
    "Bucks": "MIL", "Timberwolves": "MIN", "Pelicans": "NOP", "Knicks": "NYK",
    "Thunder": "OKC", "Magic": "ORL", "76ers": "PHI", "Suns": "PHX",
    "Trail Blazers": "POR", "Kings": "SAC", "Spurs": "SAS", "Raptors": "TOR",
    "Jazz": "UTA", "Wizards": "WSH",
}
ALIASES = {
    "BRK": "BKN", "NJN": "BKN", "CHO": "CHA", "PHO": "PHX",
    "WAS": "WSH", "NOH": "NOP", "NOK": "NOP", "SEA": "OKC", "VAN": "MEM",
}
REQUIRED = [
    "date", "season_end", "franchise", "opponent_franchise", "game_key", "won",
    "is_playoff", "playoff_round", "is_home", "neutral_or_unknown_home",
    "home_status_source", "dynasty_canonical", "series_cluster", "team_season_cluster", "market_prob",
    "ml", "opp_ml",
]
PROBABILITY_COLUMNS = ["market_prob", "paine_probability", "fte_probability", "rolling_probability"]
PAINE_ALIGNMENT_TOLERANCE = 5e-7
MODEL_COLUMNS = {
    "Paine Elo": "paine_probability",
    "Archived FiveThirtyEight": "fte_probability",
    "Prespecified rolling logit": "rolling_probability",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def franchise(value) -> str:
    text = str(value).strip()
    return ALIASES.get(text, text)


def verify_freeze() -> dict[str, str]:
    frozen_path = OUT / "frozen_benchmark_results.json"
    frozen = json.loads(frozen_path.read_text())
    for relative, expected in frozen["input_sha256"].items():
        actual = sha256(ROOT / relative)
        if actual != expected:
            raise AssertionError(f"Frozen input changed: {relative}: {actual} != {expected}")
    return frozen["input_sha256"]


def fte_team_rows() -> tuple[pd.DataFrame, pd.DataFrame]:
    source = pd.read_csv(FTE_DIR / "checking_our_work_nba_games.csv", parse_dates=["date"])
    source = source.reset_index(names="fte_source_row")
    source["team1_code"] = source.team1.map(TEAM_NAME_MAP)
    source["team2_code"] = source.team2.map(TEAM_NAME_MAP)
    if source[["team1_code", "team2_code"]].isna().any().any():
        raise AssertionError("Unmapped FiveThirtyEight team name")
    side1 = pd.DataFrame({
        "date": source.date,
        "franchise": source.team1_code,
        "opponent_franchise": source.team2_code,
        "fte_probability": source.prob1.astype(float),
        "fte_outcome": source.prob1_outcome.astype(int),
        "fte_season": source.season.astype(int),
        "fte_source_row": source.fte_source_row,
        "fte_side": "team1",
    })
    side2 = pd.DataFrame({
        "date": source.date,
        "franchise": source.team2_code,
        "opponent_franchise": source.team1_code,
        "fte_probability": source.prob2.astype(float),
        "fte_outcome": source.prob2_outcome.astype(int),
        "fte_season": source.season.astype(int),
        "fte_source_row": source.fte_source_row,
        "fte_side": "team2",
    })
    return source, pd.concat([side1, side2], ignore_index=True)


def paine_team_rows() -> tuple[pd.DataFrame, pd.DataFrame]:
    source = pd.read_csv(RAW / "nba_elo_neil.csv", parse_dates=["date"])
    source = source.reset_index(names="paine_source_row")
    rows = pd.DataFrame({
        "date": source.date,
        "franchise": source.team1.map(franchise),
        "opponent_franchise": source.team2.map(franchise),
        "paine_probability_file": source.elo_prob1.astype(float),
        "paine_outcome": (source.score1.astype(float) > source.score2.astype(float)).astype(int),
        "paine_is_home": source.is_home.astype(int),
        "paine_neutral": source.neutral.astype(int),
        "paine_season": source.season.astype(int),
        "paine_source_row": source.paine_source_row,
    })
    return source, rows


def rolling_team_rows() -> tuple[pd.DataFrame, pd.DataFrame]:
    source = pd.read_csv(AUDIT / "rolling_benchmark_game_predictions.csv", parse_dates=["date"])
    source = source.reset_index(names="rolling_source_row")
    side1 = pd.DataFrame({
        "date": source.date,
        "franchise": source.team1.map(franchise),
        "opponent_franchise": source.team2.map(franchise),
        "rolling_probability": source.rolling_probability_team1.astype(float),
        "rolling_outcome": source.won1.astype(int),
        "rolling_source_row": source.rolling_source_row,
        "rolling_side": "team1",
        "rolling_side_is_home": source.home.astype(int),
    })
    side2 = pd.DataFrame({
        "date": source.date,
        "franchise": source.team2.map(franchise),
        "opponent_franchise": source.team1.map(franchise),
        "rolling_probability": 1.0 - source.rolling_probability_team1.astype(float),
        "rolling_outcome": 1 - source.won1.astype(int),
        "rolling_source_row": source.rolling_source_row,
        "rolling_side": "team2",
        "rolling_side_is_home": 1 - source.home.astype(int),
    })
    return source, pd.concat([side1, side2], ignore_index=True)


def duplicate_count(frame: pd.DataFrame) -> int:
    keys = ["date", "franchise", "opponent_franchise"]
    return int(frame.duplicated(keys, keep=False).sum())


def add_exclusion_reasons(frame: pd.DataFrame, overlap_min: int, overlap_max: int) -> pd.DataFrame:
    reasons = []
    for row in frame.itertuples(index=False):
        row_reasons = []
        if not (overlap_min <= int(row.season_end) <= overlap_max):
            row_reasons.append("outside_common_coverage")
        else:
            if pd.isna(row.ml) or pd.isna(row.opp_ml):
                row_reasons.append("missing_paired_closing_moneyline")
            for column in PROBABILITY_COLUMNS:
                value = getattr(row, column)
                if pd.isna(value):
                    row_reasons.append(f"missing_{column}")
                elif not 0.0 <= float(value) <= 1.0:
                    row_reasons.append(f"invalid_{column}")
            for column in REQUIRED:
                if pd.isna(getattr(row, column)):
                    row_reasons.append(f"missing_{column}")
            if not pd.isna(row.paine_probability_file) and not math.isclose(
                float(row.paine_probability), float(row.paine_probability_file),
                abs_tol=PAINE_ALIGNMENT_TOLERANCE
            ):
                row_reasons.append("paine_probability_alignment_mismatch")
            if not pd.isna(row.paine_outcome) and int(row.won) != int(row.paine_outcome):
                row_reasons.append("paine_outcome_mismatch")
            if not pd.isna(row.fte_outcome) and int(row.won) != int(row.fte_outcome):
                row_reasons.append("fte_outcome_mismatch")
            if not pd.isna(row.rolling_outcome) and int(row.won) != int(row.rolling_outcome):
                row_reasons.append("rolling_outcome_mismatch")
        reasons.append(";".join(row_reasons))
    result = frame.copy()
    result["exclusion_reasons"] = reasons
    result["common_benchmark_sample"] = result.exclusion_reasons.eq("")
    return result


def paired_deviation(frame: pd.DataFrame, column: str) -> tuple[float, float]:
    sums = frame.groupby("game_key", sort=False)[column].sum()
    deviation = (sums - 1.0).abs()
    return float(deviation.max()), float(deviation.mean())


def audit_rows(
    merged: pd.DataFrame,
    common: pd.DataFrame,
    canonical: pd.DataFrame,
    paine_source: pd.DataFrame,
    paine_rows: pd.DataFrame,
    fte_source: pd.DataFrame,
    fte_rows: pd.DataFrame,
    rolling_source: pd.DataFrame,
    rolling_rows: pd.DataFrame,
    overlap_min: int,
    overlap_max: int,
) -> pd.DataFrame:
    rows: list[dict] = []

    def add(section: str, metric: str, value, details: str = "") -> None:
        rows.append({"section": section, "metric": metric, "value": value, "details": details})

    eligible = merged.season_end.between(overlap_min, overlap_max)
    playoff = common[common.is_playoff.astype(bool)]
    add("coverage", "overlap_min_season", overlap_min)
    add("coverage", "overlap_max_season", overlap_max)
    add("source_counts", "canonical_team_rows", len(canonical))
    add("source_counts", "canonical_overlap_team_rows", int(eligible.sum()))
    add("source_counts", "paine_source_rows", len(paine_source))
    add("source_counts", "paine_study_period_team_rows", len(paine_rows))
    add("source_counts", "fte_source_games", len(fte_source))
    add("source_counts", "fte_source_team_rows", len(fte_rows))
    add("source_counts", "rolling_source_games", len(rolling_source))
    add("source_counts", "rolling_source_team_rows", len(rolling_rows))
    for label, column in MODEL_COLUMNS.items():
        matched = int(merged.loc[eligible, column].notna().sum())
        add("matching", f"{label}_matched_overlap_rows", matched)
        add("matching", f"{label}_overlap_match_rate", matched / int(eligible.sum()))
    add("matching", "matching_keys", "date|franchise|opponent_franchise")
    add("duplicates", "canonical_duplicate_team_model_keys", duplicate_count(canonical))
    add("duplicates", "paine_duplicate_team_model_keys", duplicate_count(paine_rows))
    add("duplicates", "fte_duplicate_team_model_keys", duplicate_count(fte_rows))
    add("duplicates", "rolling_duplicate_team_model_keys", duplicate_count(rolling_rows))
    add("duplicates", "common_duplicate_team_model_keys", duplicate_count(common))
    for column in PROBABILITY_COLUMNS:
        add("missingness", f"overlap_missing_{column}", int(merged.loc[eligible, column].isna().sum()))
        invalid = merged.loc[eligible, column].notna() & ~merged.loc[eligible, column].between(0, 1)
        add("bounds", f"overlap_out_of_bounds_{column}", int(invalid.sum()))
    add("alignment", "paine_probability_max_abs_file_difference", float((common.paine_probability - common.paine_probability_file).abs().max()), f"Canonical values retain more precision; tolerance={PAINE_ALIGNMENT_TOLERANCE}")
    add("alignment", "paine_outcome_mismatches", int((common.won.astype(int) != common.paine_outcome.astype(int)).sum()))
    add("alignment", "fte_outcome_mismatches", int((common.won.astype(int) != common.fte_outcome.astype(int)).sum()))
    add("alignment", "rolling_outcome_mismatches", int((common.won.astype(int) != common.rolling_outcome.astype(int)).sum()))
    source_non_neutral = common.paine_neutral.eq(0)
    add("alignment", "canonical_home_control_shared_across_models", True, "The same canonical home and unknown-home controls enter all three equations")
    add("alignment", "paine_source_home_mismatches_all_rows", int((common.is_home.astype(int) != common.paine_is_home.astype(int)).sum()), "Source flag diagnostic; it does not orient the matched probability")
    add("alignment", "paine_source_neutral_team_rows", int((~source_non_neutral).sum()))
    add("alignment", "paine_source_home_mismatches_non_neutral_rows", int((common.loc[source_non_neutral, "is_home"].astype(int) != common.loc[source_non_neutral, "paine_is_home"].astype(int)).sum()), "Neutral-site rows are excluded from this orientation diagnostic")
    fte_side1 = common.fte_side.eq("team1")
    add("alignment", "fte_source_has_explicit_home_flag", False, "Probability orientation uses exact ordered team/opponent keys, not an assumed home position")
    add("alignment", "fte_team1_order_mismatches_canonical_home_non_neutral_rows", int((fte_side1[source_non_neutral] != common.loc[source_non_neutral, "is_home"].astype(bool)).sum()), "Diagnostic only; source does not define team1 as home in the preserved file")
    add("alignment", "rolling_order_mismatches_canonical_home_non_neutral_rows", int((common.loc[source_non_neutral, "rolling_side_is_home"].astype(int) != common.loc[source_non_neutral, "is_home"].astype(int)).sum()), "Probability orientation uses exact ordered team/opponent keys")
    for column in PROBABILITY_COLUMNS:
        maximum, mean = paired_deviation(common, column)
        add("complementarity", f"{column}_maximum_abs_pair_sum_minus_one", maximum)
        add("complementarity", f"{column}_mean_abs_pair_sum_minus_one", mean)
    pair_sizes = common.groupby("game_key").size()
    add("pair_structure", "games_not_exactly_two_rows", int((pair_sizes != 2).sum()))
    add("pair_structure", "games_without_two_distinct_franchises", int((common.groupby("game_key").franchise.nunique() != 2).sum()))
    add("common_sample", "team_perspective_rows", len(common))
    add("common_sample", "unique_games", common.game_key.nunique())
    add("common_sample", "playoff_team_perspective_rows", len(playoff))
    add("common_sample", "playoff_unique_games", playoff.game_key.nunique())
    add("common_sample", "binary_success_team_rows_all", int(common.dynasty_canonical.astype(bool).sum()))
    add("common_sample", "binary_success_team_rows_playoffs", int(playoff.dynasty_canonical.astype(bool).sum()))
    add("common_sample", "playoff_series", playoff.series_cluster.nunique())
    add("exclusions", "outside_common_coverage_rows", int((~eligible).sum()))
    add("exclusions", "within_overlap_excluded_rows", int((eligible & ~merged.common_benchmark_sample).sum()))
    add("timing", "paine_predictions_pre_game", True, "elo_prob1 is the preserved pre-game field")
    add("timing", "fte_predictions_pre_game", True, "checking-our-work archive identifies forecasts as pre-event")
    add("timing", "rolling_predictions_pre_game", True, "training seasons precede prediction season; within-season features update after each prediction")
    add("leakage", "rolling_uses_current_game_outcome_as_predictor", False)
    add("leakage", "rolling_uses_sportsbook_or_success_as_predictor", False)
    return pd.DataFrame(rows)


def prepare_model_sample(common: pd.DataFrame, probability_col: str) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    sample = common[common.is_playoff.astype(bool)].copy()
    sample["benchmark_prob"] = sample[probability_col].astype(float)
    sample["benchmark_prob_sq"] = sample.benchmark_prob ** 2
    sample["benchmark_gap_pct"] = 100.0 * (sample.market_prob - sample.benchmark_prob)
    sample["dynasty"] = sample.dynasty_canonical.astype(float)
    sample["home"] = sample.is_home.astype(float)
    sample["unknown_home"] = sample.neutral_or_unknown_home.astype(float)
    x, names = design_matrix(
        sample,
        ["dynasty", "benchmark_prob", "benchmark_prob_sq", "home", "unknown_home"],
        ["playoff_round", "season_end"],
    )
    return sample, x, names


def forecast_scores(sample: pd.DataFrame, probability_col: str) -> dict:
    y = sample.won.astype(float).to_numpy()
    book = np.clip(sample.market_prob.to_numpy(float), 1e-12, 1 - 1e-12)
    model = np.clip(sample[probability_col].to_numpy(float), 1e-12, 1 - 1e-12)
    return {
        "mean_sportsbook_probability": float(book.mean()),
        "mean_model_probability": float(model.mean()),
        "sportsbook_brier": float(np.mean((book - y) ** 2)),
        "model_brier": float(np.mean((model - y) ** 2)),
        "sportsbook_log_loss": float(np.mean(-(y * np.log(book) + (1 - y) * np.log(1 - book)))),
        "model_log_loss": float(np.mean(-(y * np.log(model) + (1 - y) * np.log(1 - model)))),
    }


def common_regressions(common: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict]]:
    rows = []
    fitted: dict[str, dict] = {}
    for label, probability_col in MODEL_COLUMNS.items():
        sample, x, names = prepare_model_sample(common, probability_col)
        result = fit_ols(sample.benchmark_gap_pct, x, names, sample.series_cluster)
        row = coefficient_record(
            result,
            "dynasty",
            benchmark=label,
            probability_column=probability_col,
            coverage=f"{int(sample.season_end.min())}-{int(sample.season_end.max())}",
            cluster="playoff_series",
        )
        row["p_value_wild_cluster"] = wild_cluster_pvalue(
            result, sample.series_cluster, "dynasty", WILD_BOOTSTRAPS, seed_offset=21000
        )
        row["wild_bootstrap_reps"] = WILD_BOOTSTRAPS
        row["random_seed_base"] = SEED
        row["unique_games"] = sample.game_key.nunique()
        row.update(forecast_scores(sample, probability_col))
        rows.append(row)
        fitted[label] = {"sample": sample, "x": x, "names": names, "result": result}
    return pd.DataFrame(rows), fitted


def stacked_difference(first: str, second: str, fitted: dict[str, dict]) -> dict:
    a = fitted[first]
    b = fitted[second]
    if a["names"] != b["names"]:
        raise AssertionError("Common-sample equation designs do not have identical columns")
    names = a["names"]
    dynasty_idx = names.index("dynasty")
    other_idx = [i for i in range(len(names)) if i != dynasty_idx]
    xa = a["x"]
    xb = b["x"]
    n = len(xa)
    zeros = np.zeros((n, len(other_idx)))
    dynasty_a = xa[:, dynasty_idx]
    dynasty_b = xb[:, dynasty_idx]
    top = np.column_stack([dynasty_a, dynasty_a, xa[:, other_idx], zeros])
    bottom = np.column_stack([dynasty_b, np.zeros(n), zeros, xb[:, other_idx]])
    x = np.vstack([top, bottom])
    stacked_names = (
        ["dynasty_common", "dynasty_difference"]
        + [f"first:{names[i]}" for i in other_idx]
        + [f"second:{names[i]}" for i in other_idx]
    )
    y = np.concatenate([a["result"].y, b["result"].y])
    clusters = np.concatenate([a["sample"].series_cluster, b["sample"].series_cluster])
    result = fit_ols(y, x, stacked_names, clusters)
    idx = result.names.index("dynasty_difference")
    difference = float(result.beta[idx])
    expected = float(a["result"].beta[dynasty_idx] - b["result"].beta[dynasty_idx])
    if not math.isclose(difference, expected, abs_tol=1e-9):
        raise AssertionError("Stacked coefficient difference does not equal separate-equation difference")
    se = float(result.se[idx])
    return {
        "first_benchmark": first,
        "second_benchmark": second,
        "contrast": f"{first} minus {second}",
        "difference_pct": difference,
        "SE_pct": se,
        "ci_low_pct": difference - 1.96 * se,
        "ci_high_pct": difference + 1.96 * se,
        "t_stat": float(result.t[idx]),
        "p_value_cluster_t": float(result.p[idx]),
        "p_value_stacked_wild_cluster": wild_cluster_pvalue(
            result, clusters, "dynasty_difference", WILD_BOOTSTRAPS, seed_offset=22000
        ),
        "base_team_rows_per_equation": n,
        "unique_games": a["sample"].game_key.nunique(),
        "series_clusters": a["sample"].series_cluster.nunique(),
        "wild_bootstrap_reps": WILD_BOOTSTRAPS,
        "random_seed_base": SEED,
        "method": "two-equation stack; series-cluster sandwich and restricted wild-cluster bootstrap-t",
    }


def pairwise_tests(fitted: dict[str, dict]) -> pd.DataFrame:
    pairs = [
        ("Paine Elo", "Archived FiveThirtyEight"),
        ("Paine Elo", "Prespecified rolling logit"),
        ("Archived FiveThirtyEight", "Prespecified rolling logit"),
    ]
    return pd.DataFrame([stacked_difference(first, second, fitted) for first, second in pairs])


def decomposition(common_results: pd.DataFrame) -> pd.DataFrame:
    prior = pd.read_csv(AUDIT / "alternative_benchmark_models.csv")
    prior = prior[prior.model.eq("all_playoff_binary")]
    source_labels = {
        "Paine Elo": "Paine Elo, full sample",
        "Archived FiveThirtyEight": "Archived FiveThirtyEight game forecast",
        "Prespecified rolling logit": "Prespecified rolling logistic",
    }
    rows = []
    for benchmark, source_label in source_labels.items():
        old = prior[prior.benchmark.eq(source_label)].iloc[0]
        rows.append({
            "sample_type": "full_available",
            "benchmark": benchmark,
            "coverage": old.coverage,
            "N": int(old.N),
            "unique_games": int(old.N // 2),
            "series_clusters": int(old.cluster_count_1),
            "estimate_pct": old.estimate_pct,
            "SE_pct": old.SE_pct,
            "ci_low_pct": old.ci_low_pct,
            "ci_high_pct": old.ci_high_pct,
            "p_value_wild_cluster": old.p_value_wild_cluster,
            "change_from_full_pct": 0.0,
            "selection_note": "All valid games available for this benchmark",
        })
        current = common_results[common_results.benchmark.eq(benchmark)].iloc[0]
        rows.append({
            "sample_type": "exact_common_sample",
            "benchmark": benchmark,
            "coverage": current.coverage,
            "N": int(current.N),
            "unique_games": int(current.unique_games),
            "series_clusters": int(current.cluster_count_1),
            "estimate_pct": current.estimate_pct,
            "SE_pct": current.SE_pct,
            "ci_low_pct": current.ci_low_pct,
            "ci_high_pct": current.ci_high_pct,
            "p_value_wild_cluster": current.p_value_wild_cluster,
            "change_from_full_pct": current.estimate_pct - old.estimate_pct,
            "selection_note": "Same 2016-2022 team-game rows for all three benchmarks",
        })
        if benchmark in {"Paine Elo", "Prespecified rolling logit"}:
            rows.append({
                "sample_type": "period_only_2016_2022",
                "benchmark": benchmark,
                "coverage": current.coverage,
                "N": int(current.N),
                "unique_games": int(current.unique_games),
                "series_clusters": int(current.cluster_count_1),
                "estimate_pct": current.estimate_pct,
                "SE_pct": current.SE_pct,
                "ci_low_pct": current.ci_low_pct,
                "ci_high_pct": current.ci_high_pct,
                "p_value_wild_cluster": current.p_value_wild_cluster,
                "change_from_full_pct": current.estimate_pct - old.estimate_pct,
                "selection_note": "All period-valid rows; identical to common sample because match rate is 100%",
            })
    return pd.DataFrame(rows)


def placebo_inference() -> pd.DataFrame:
    one_way = pd.read_csv(AUDIT / "canonical_future_dynasty_placebos.csv")
    family = one_way[one_way.specification.eq("cumulative_horizon")].sort_values("horizon").copy()
    if family.horizon.astype(int).tolist() != [1, 2, 3]:
        raise AssertionError("Expected cumulative one-, two-, and three-season placebo family")
    recalculated = holm_adjust(family.p_value_wild_cluster.tolist())
    if not np.allclose(recalculated, family.p_value_wild_holm, atol=1e-12):
        raise AssertionError("Stored Holm adjustment does not reproduce")
    rank_by_index = {
        index: rank for rank, index in enumerate(family.p_value_wild_cluster.sort_values().index, start=1)
    }
    two_way = pd.read_csv(AUDIT / "dependence_cluster_comparison.csv")
    two_way = two_way[
        two_way.model.eq("future_qualification_within_3_years")
        & two_way.inference.eq("two_way_team_season_game")
    ].iloc[0]
    rows = []
    for index, row in family.iterrows():
        horizon = int(row.horizon)
        rank = rank_by_index[index]
        record = {
            "horizon_seasons": horizon,
            "coefficient": row.coefficient,
            "estimate_pct": row.estimate_pct,
            "one_way_team_season_SE_pct": row.SE_pct,
            "one_way_clustered_p": row.p_value_cluster_t,
            "raw_wild_bootstrap_p": row.p_value_wild_cluster,
            "raw_wild_p_sorted_rank": rank,
            "holm_multiplier": 4 - rank,
            "holm_adjusted_wild_p": row.p_value_wild_holm,
            "wild_bootstrap_reps": int(row.wild_bootstrap_reps),
            "wild_cluster_unit": "team-season",
            "random_seed_base": SEED,
            "seed_offset": 7000 + horizon,
            "holm_family": "cumulative future qualification within 1, 2, and 3 seasons",
            "two_way_team_season_game_SE_pct": np.nan,
            "two_way_team_season_game_p": np.nan,
            "two_way_team_season_clusters": np.nan,
            "two_way_game_clusters": np.nan,
        }
        if horizon == 3:
            if not math.isclose(row.estimate_pct, two_way.estimate_pct, abs_tol=1e-10):
                raise AssertionError("One-way and two-way placebo coefficients differ")
            record.update({
                "two_way_team_season_game_SE_pct": two_way.SE_pct,
                "two_way_team_season_game_p": two_way.p_value_cluster_t,
                "two_way_team_season_clusters": int(two_way.cluster_count_1),
                "two_way_game_clusters": int(two_way.cluster_count_2),
            })
        rows.append(record)
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    verify_freeze()
    canonical = pd.read_csv(AUDIT / "canonical_analysis_team_games.csv", parse_dates=["date"])
    canonical["paine_probability"] = canonical.elo_prob.astype(float)
    fte_source, fte_rows = fte_team_rows()
    paine_source, paine_rows_full = paine_team_rows()
    paine_rows = paine_rows_full[
        paine_rows_full.paine_season.between(int(canonical.season_end.min()), int(canonical.season_end.max()))
    ].copy()
    rolling_source, rolling_rows = rolling_team_rows()
    for label, frame in [
        ("canonical", canonical), ("Paine", paine_rows),
        ("FiveThirtyEight", fte_rows), ("rolling", rolling_rows),
    ]:
        if duplicate_count(frame):
            raise AssertionError(f"Duplicate prediction keys in {label}")
    keys = ["date", "franchise", "opponent_franchise"]
    merged = canonical.merge(paine_rows, on=keys, how="left", validate="one_to_one")
    merged = merged.merge(fte_rows, on=keys, how="left", validate="one_to_one")
    merged = merged.merge(rolling_rows, on=keys, how="left", validate="one_to_one")
    overlap_min = max(int(canonical.season_end.min()), int(fte_rows.fte_season.min()))
    overlap_max = min(int(canonical.season_end.max()), int(fte_rows.fte_season.max()))
    merged = add_exclusion_reasons(merged, overlap_min, overlap_max)
    common = merged[merged.common_benchmark_sample].copy()
    if not common.season_end.between(overlap_min, overlap_max).all():
        raise AssertionError("Common sample contains rows outside overlap")
    pair_sizes = common.groupby("game_key").size()
    if not (pair_sizes == 2).all():
        bad = pair_sizes[pair_sizes != 2]
        reason_counts = (
            merged.loc[merged.season_end.between(overlap_min, overlap_max) & ~merged.common_benchmark_sample, "exclusion_reasons"]
            .value_counts()
            .to_dict()
        )
        raise AssertionError(
            "Common sample does not contain exactly two team rows per game: "
            f"bad_size_counts={bad.value_counts().to_dict()}, examples={bad.head().to_dict()}, "
            f"overlap_exclusion_reasons={reason_counts}"
        )
    for column in PROBABILITY_COLUMNS:
        maximum, _ = paired_deviation(common, column)
        if maximum > 1e-10:
            raise AssertionError(f"Pair complementarity failed for {column}: {maximum}")
    if common[["paine_outcome", "fte_outcome", "rolling_outcome"]].isna().any().any():
        raise AssertionError("Missing benchmark outcome record in common sample")
    for column in ["paine_outcome", "fte_outcome", "rolling_outcome"]:
        if (common.won.astype(int) != common[column].astype(int)).any():
            raise AssertionError(f"Outcome disagreement in {column}")

    common_columns = REQUIRED + [
        "common_benchmark_sample", "paine_probability", "paine_probability_file",
        "fte_probability", "rolling_probability", "paine_outcome", "fte_outcome",
        "rolling_outcome", "paine_is_home", "fte_side", "rolling_side",
        "paine_neutral", "rolling_side_is_home", "fte_source_row", "paine_source_row", "rolling_source_row",
    ]
    common.loc[:, common_columns].to_csv(OUT / "common_benchmark_sample.csv", index=False)
    exclusions = merged[~merged.common_benchmark_sample][
        ["date", "season_end", "franchise", "opponent_franchise", "game_key", "exclusion_reasons"]
    ]
    exclusions.to_csv(OUT / "common_benchmark_exclusions.csv", index=False)
    audit_rows(
        merged, common, canonical, paine_source, paine_rows, fte_source, fte_rows,
        rolling_source, rolling_rows, overlap_min, overlap_max,
    ).to_csv(OUT / "common_benchmark_match_audit.csv", index=False)

    regression_rows, fitted = common_regressions(common)
    regression_rows.to_csv(OUT / "common_benchmark_regressions.csv", index=False)
    pairwise_tests(fitted).to_csv(OUT / "common_benchmark_pairwise_tests.csv", index=False)
    decomposition(regression_rows).to_csv(OUT / "benchmark_period_decomposition.csv", index=False)
    placebo_inference().to_csv(OUT / "future_qualification_placebo_inference.csv", index=False)
    print("Wrote exact common-sample benchmark and corrected placebo-inference outputs")


if __name__ == "__main__":
    main()
