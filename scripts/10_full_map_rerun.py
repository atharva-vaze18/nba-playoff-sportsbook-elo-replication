#!/usr/bin/env python3
"""Rerun core paper results under published, strict, and canonical maps."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from identification_utils import (
    OUT as INTERIM_OUT,
    ROOT,
    WILD_BOOTSTRAPS,
    coefficient_record,
    design_matrix,
    fit_ols,
    wild_cluster_pvalue,
)


OUT = ROOT / "outputs" / "final_audit"
MAPS = {
    "published": "dynasty_published_map",
    "strict_mechanical": "dynasty_strict_mechanical",
    "canonical": "dynasty_canonical",
}


def prepare(data: pd.DataFrame, status_col: str) -> pd.DataFrame:
    df = data.copy()
    df["gap_pct"] = 100.0 * df.gap.astype(float)
    df["dynasty"] = df[status_col].astype(float)
    df["playoff"] = df.is_playoff.astype(float)
    df["underdog"] = df.is_underdog.astype(float)
    df["dynasty_x_playoff"] = df.dynasty * df.playoff
    df["dynasty_x_underdog"] = df.dynasty * df.underdog
    df["home"] = df.is_home.astype(float)
    df["unknown_home"] = df.neutral_or_unknown_home.astype(float)
    df["elo_prob_sq"] = df.elo_prob.astype(float) ** 2
    df["elo_bin"] = pd.cut(
        df.elo_prob.clip(0, 1), np.linspace(0, 1, 11), include_lowest=True,
        labels=[f"{i:02d}" for i in range(1, 11)],
    ).astype(str)
    return df


def fit_and_rows(df, sample, model, numeric, categorical, coefficients, cluster_col, map_name):
    x, names = design_matrix(sample, numeric, categorical)
    result = fit_ols(sample.gap_pct, x, names, sample[cluster_col])
    rows = []
    for coefficient in coefficients:
        row = coefficient_record(
            result, coefficient, classification=map_name, model=model,
            cluster=cluster_col,
        )
        row["p_value_wild_cluster"] = wild_cluster_pvalue(
            result, sample[cluster_col], coefficient, WILD_BOOTSTRAPS,
            seed_offset=sum(map(ord, map_name + model + coefficient)),
        )
        row["wild_bootstrap_reps"] = WILD_BOOTSTRAPS
        rows.append(row)
    return result, rows


def playoff_total(result, map_name, model):
    i = result.names.index("dynasty")
    j = result.names.index("dynasty_x_playoff")
    estimate = result.beta[i] + result.beta[j]
    variance = result.vcov[i, i] + result.vcov[j, j] + 2 * result.vcov[i, j]
    se = float(np.sqrt(max(variance, 0)))
    p = float(2 * stats.t.sf(abs(estimate / se), result.cluster_counts[0] - 1))
    return {
        "classification": map_name, "model": model, "cluster": "team_season_cluster",
        "coefficient": "dynasty_playoff_total", "estimate_pct": estimate, "SE_pct": se,
        "ci_low_pct": estimate - 1.96 * se, "ci_high_pct": estimate + 1.96 * se,
        "t_stat": estimate / se, "p_value_cluster_t": p, "N": result.n,
        "parameters": result.k, "cluster_count_1": result.cluster_counts[0],
        "cluster_count_2": np.nan, "p_value_wild_cluster": np.nan,
        "wild_bootstrap_reps": 0,
    }


def calibration_rows(df, map_name):
    playoff = df[df.is_playoff].copy()
    groups = [
        ("dynasty_playoff", playoff[playoff.dynasty == 1]),
        ("non_dynasty_playoff", playoff[playoff.dynasty == 0]),
        ("all_playoff", playoff),
    ]
    rows = []
    for label, sample in groups:
        y = sample.won.astype(float).to_numpy()
        elo = np.clip(sample.elo_prob.to_numpy(float), 1e-12, 1 - 1e-12)
        market = np.clip(sample.market_prob.to_numpy(float), 1e-12, 1 - 1e-12)
        rows.append({
            "classification": map_name, "group": label, "N": len(sample),
            "series_clusters": sample.series_cluster.nunique(),
            "actual_win_rate": y.mean(), "mean_elo_probability": elo.mean(),
            "mean_sportsbook_probability": market.mean(),
            "elo_forecast_error": np.mean(elo - y),
            "sportsbook_forecast_error": np.mean(market - y),
            "elo_brier": np.mean((elo - y) ** 2),
            "sportsbook_brier": np.mean((market - y) ** 2),
            "brier_difference_sportsbook_minus_elo": np.mean((market - y) ** 2 - (elo - y) ** 2),
            "elo_log_loss": np.mean(-(y * np.log(elo) + (1 - y) * np.log(1 - elo))),
            "sportsbook_log_loss": np.mean(-(y * np.log(market) + (1 - y) * np.log(1 - market))),
            "log_loss_difference_sportsbook_minus_elo": np.mean(
                -(y * np.log(market) + (1 - y) * np.log(1 - market))
                + (y * np.log(elo) + (1 - y) * np.log(1 - elo))
            ),
        })
    return rows


def run_map(data, map_name, status_col):
    df = prepare(data, status_col)
    rows = []
    playoff = df[df.is_playoff].copy()
    _, model_rows = fit_and_rows(
        df, playoff, "all_playoff_unadjusted", ["dynasty"], [], ["dynasty"],
        "series_cluster", map_name,
    )
    rows += model_rows
    _, model_rows = fit_and_rows(
        df, playoff, "all_playoff_quadratic", ["dynasty", "elo_prob", "elo_prob_sq", "home", "unknown_home"],
        ["playoff_round", "season_end"], ["dynasty"], "series_cluster", map_name,
    )
    rows += model_rows
    _, model_rows = fit_and_rows(
        df, playoff, "all_playoff_elo_bins", ["dynasty", "home", "unknown_home"],
        ["elo_bin", "playoff_round", "season_end"], ["dynasty"], "series_cluster", map_name,
    )
    rows += model_rows
    all_result, model_rows = fit_and_rows(
        df, df, "all_games_dynasty_by_playoff",
        ["dynasty", "playoff", "dynasty_x_playoff", "elo_prob", "elo_prob_sq", "home", "unknown_home"],
        ["season_end"], ["dynasty", "dynasty_x_playoff"], "team_season_cluster", map_name,
    )
    rows += model_rows
    total = playoff_total(all_result, map_name, "all_games_dynasty_by_playoff")
    # Reparameterize for a direct wild-bootstrap test of the playoff total.
    df["dynasty_x_regular"] = df.dynasty * (1 - df.playoff)
    x, names = design_matrix(
        df, ["dynasty", "dynasty_x_regular", "playoff", "elo_prob", "elo_prob_sq", "home", "unknown_home"],
        ["season_end"],
    )
    rep = fit_ols(df.gap_pct, x, names, df.team_season_cluster)
    total["p_value_wild_cluster"] = wild_cluster_pvalue(
        rep, df.team_season_cluster, "dynasty", WILD_BOOTSTRAPS,
        seed_offset=sum(map(ord, map_name + "playoff_total")),
    )
    total["wild_bootstrap_reps"] = WILD_BOOTSTRAPS
    rows.append(total)

    _, model_rows = fit_and_rows(
        df, playoff, "all_playoff_dynasty_by_underdog",
        ["dynasty", "underdog", "dynasty_x_underdog", "elo_prob", "elo_prob_sq", "home", "unknown_home"],
        ["playoff_round", "season_end"], ["dynasty", "dynasty_x_underdog"], "series_cluster", map_name,
    )
    rows += model_rows

    # Franchise fixed effects, quadratic and bins.
    for model, numeric, categorical in [
        ("franchise_fe_quadratic", ["dynasty", "playoff", "dynasty_x_playoff", "elo_prob", "elo_prob_sq", "home", "unknown_home"], ["franchise", "season_end"]),
        ("franchise_fe_elo_bins", ["dynasty", "playoff", "dynasty_x_playoff", "home", "unknown_home"], ["franchise", "season_end", "elo_bin"]),
    ]:
        result, model_rows = fit_and_rows(
            df, df, model, numeric, categorical, ["dynasty", "dynasty_x_playoff"],
            "team_season_cluster", map_name,
        )
        rows += model_rows
        total = playoff_total(result, map_name, model)
        rep_numeric = ["dynasty", "dynasty_x_regular", "playoff", "home", "unknown_home"]
        if model == "franchise_fe_quadratic":
            rep_numeric += ["elo_prob", "elo_prob_sq"]
        rep_x, rep_names = design_matrix(df, rep_numeric, categorical)
        rep_result = fit_ols(df.gap_pct, rep_x, rep_names, df.team_season_cluster)
        total["p_value_wild_cluster"] = wild_cluster_pvalue(
            rep_result, df.team_season_cluster, "dynasty", WILD_BOOTSTRAPS,
            seed_offset=sum(map(ord, map_name + model + "playoff_total")),
        )
        total["wild_bootstrap_reps"] = WILD_BOOTSTRAPS
        rows.append(total)

    # Leave one treated franchise era out from the headline all-playoff model.
    loo = []
    treated_franchises = sorted(playoff.loc[playoff.dynasty == 1, "franchise"].unique())
    for omitted in treated_franchises:
        sample = playoff[~((playoff.dynasty == 1) & (playoff.franchise == omitted))].copy()
        x, names = design_matrix(
            sample, ["dynasty", "elo_prob", "elo_prob_sq", "home", "unknown_home"],
            ["playoff_round", "season_end"],
        )
        result = fit_ols(sample.gap_pct, x, names, sample.series_cluster)
        row = coefficient_record(
            result, "dynasty", classification=map_name,
            model="all_playoff_quadratic_leave_one_era", omitted_franchise=omitted,
            cluster="series_cluster",
        )
        loo.append(row)
    return rows, calibration_rows(df, map_name), loo


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(OUT / "canonical_analysis_team_games.csv", parse_dates=["date"])
    model_rows, calibration, leave_one = [], [], []
    for map_name, status_col in MAPS.items():
        rows, cal, loo = run_map(data, map_name, status_col)
        model_rows.extend(rows)
        calibration.extend(cal)
        leave_one.extend(loo)
    models = pd.DataFrame(model_rows)
    models.to_csv(OUT / "classification_sensitivity_models.csv", index=False)
    pd.DataFrame(calibration).to_csv(OUT / "classification_sensitivity_calibration.csv", index=False)
    pd.DataFrame(leave_one).to_csv(OUT / "classification_sensitivity_leave_one_era.csv", index=False)

    selected = models[models.model.isin([
        "all_playoff_unadjusted", "all_playoff_quadratic", "all_playoff_elo_bins",
        "all_games_dynasty_by_playoff", "all_playoff_dynasty_by_underdog",
        "franchise_fe_elo_bins",
    ])].copy()
    selected.to_csv(OUT / "classification_sensitivity_summary.csv", index=False)
    vectors = data[[MAPS[name] for name in MAPS]].astype(int)
    if not (vectors.nunique(axis=1) == 1).all():
        raise AssertionError("Published, strict, and canonical status vectors differ")
    print("Wrote full classification-map rerun")


if __name__ == "__main__":
    main()
