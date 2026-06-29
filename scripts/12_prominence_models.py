#!/usr/bin/env python3
"""Compare binary dynasty status with predetermined continuous prominence."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from identification_utils import (
    ROOT,
    WILD_BOOTSTRAPS,
    coefficient_record,
    design_matrix,
    fit_ols,
    holm_adjust,
    joint_wald,
    wild_cluster_pvalue,
)


OUT = ROOT / "outputs" / "final_audit"
INDEX = "recent_success_index"
COMPONENTS = [
    "z_championships_prior_7", "z_finals_prior_7", "z_rolling_3_regular_win_pct",
    "z_prior_season_playoff_depth", "z_consecutive_playoff_appearances",
]


def prepare(data):
    df = data.copy()
    df["gap_pct"] = 100 * df.gap.astype(float)
    df["dynasty"] = df.dynasty_canonical.astype(float)
    df["playoff"] = df.is_playoff.astype(float)
    df["home"] = df.is_home.astype(float)
    df["unknown_home"] = df.neutral_or_unknown_home.astype(float)
    df["dynasty_x_playoff"] = df.dynasty * df.playoff
    df[f"{INDEX}_x_playoff"] = df[INDEX] * df.playoff
    df["defending_champion_x_playoff"] = df.defending_champion * df.playoff
    df["prior_year_finalist_x_playoff"] = df.prior_year_finalist * df.playoff
    df["z_prior_season_win_pct_x_playoff"] = df.z_prior_season_win_pct * df.playoff
    for component in COMPONENTS:
        df[f"{component}_x_playoff"] = df[component] * df.playoff
    df["elo_bin"] = pd.cut(
        df.elo_prob.clip(0, 1), np.linspace(0, 1, 11), include_lowest=True,
        labels=[f"{i:02d}" for i in range(1, 11)],
    ).astype(str)
    return df


def fit_spec(df, model, numeric, tested):
    categorical = ["franchise", "season_end", "elo_bin"]
    x, names = design_matrix(df, numeric + ["playoff", "home", "unknown_home"], categorical)
    result = fit_ols(df.gap_pct, x, names, df.team_season_cluster)
    rows = []
    for coefficient in tested:
        row = coefficient_record(result, coefficient, model=model, inference="team_season_cluster")
        row["p_value_wild_cluster"] = wild_cluster_pvalue(
            result, df.team_season_cluster, coefficient, WILD_BOOTSTRAPS,
            seed_offset=sum(map(ord, model + coefficient)),
        )
        row["wild_bootstrap_reps"] = WILD_BOOTSTRAPS
        rows.append(row)
    residual_sse = float(np.sum(result.residuals ** 2))
    n, k = result.n, result.k
    r2 = 1 - residual_sse / float(np.sum((result.y - result.y.mean()) ** 2))
    adjusted_r2 = 1 - (1 - r2) * (n - 1) / (n - k)
    sigma2 = residual_sse / n
    log_likelihood = -0.5 * n * (math.log(2 * math.pi * sigma2) + 1)
    fit = {
        "model": model, "N": n, "parameters": k, "r_squared": r2,
        "adjusted_r_squared": adjusted_r2,
        "AIC": 2 * k - 2 * log_likelihood,
        "BIC": math.log(n) * k - 2 * log_likelihood,
        "RMSE_in_sample": math.sqrt(residual_sse / n),
    }
    return result, rows, fit


def cv_by_season(df, model_specs):
    rows = []
    # Held-out season effects cannot be estimated from training data. The CV
    # comparison therefore uses the same franchise and Elo-bin controls for all
    # models and omits season dummies uniformly.
    for model, numeric in model_specs.items():
        x, names = design_matrix(df, numeric + ["playoff", "home", "unknown_home"], ["franchise", "elo_bin"])
        y = df.gap_pct.to_numpy(float)
        for season in sorted(df.season_end.unique()):
            test = df.season_end.to_numpy() == season
            train = ~test
            beta = np.linalg.pinv(x[train].T @ x[train]) @ x[train].T @ y[train]
            errors = y[test] - x[test] @ beta
            rows.append({
                "model": model, "held_out_season": int(season), "N_test": int(test.sum()),
                "MSE": float(np.mean(errors ** 2)), "RMSE": float(np.sqrt(np.mean(errors ** 2))),
                "MAE": float(np.mean(np.abs(errors))),
            })
    return pd.DataFrame(rows)


def main():
    data = pd.read_csv(OUT / "canonical_analysis_team_games.csv")
    df = prepare(data)
    specs = {
        "binary_dynasty": (["dynasty", "dynasty_x_playoff"], ["dynasty", "dynasty_x_playoff"]),
        "continuous_index": ([INDEX, f"{INDEX}_x_playoff"], [INDEX, f"{INDEX}_x_playoff"]),
        "binary_plus_index": (["dynasty", "dynasty_x_playoff", INDEX, f"{INDEX}_x_playoff"], ["dynasty", "dynasty_x_playoff", INDEX, f"{INDEX}_x_playoff"]),
        "binary_index_prior_year": (
            ["dynasty", "dynasty_x_playoff", INDEX, f"{INDEX}_x_playoff", "defending_champion",
             "defending_champion_x_playoff", "prior_year_finalist", "prior_year_finalist_x_playoff",
             "z_prior_season_win_pct", "z_prior_season_win_pct_x_playoff"],
            ["dynasty", "dynasty_x_playoff", INDEX, f"{INDEX}_x_playoff", "defending_champion_x_playoff",
             "prior_year_finalist_x_playoff", "z_prior_season_win_pct_x_playoff"],
        ),
    }
    rows, fit_rows, results = [], [], {}
    for model, (numeric, tested) in specs.items():
        result, model_rows, fit = fit_spec(df, model, numeric, tested)
        results[model] = result; rows += model_rows; fit_rows.append(fit)

    component_numeric = COMPONENTS + [f"{item}_x_playoff" for item in COMPONENTS]
    component_result, component_rows, component_fit = fit_spec(
        df, "exploratory_disaggregated_prominence", component_numeric, component_numeric
    )
    component_p = [row["p_value_wild_cluster"] for row in component_rows]
    for row, adjusted in zip(component_rows, holm_adjust(component_p)):
        row["p_value_wild_holm"] = adjusted
    rows += component_rows; fit_rows.append(component_fit)

    tests = [
        joint_wald(results["binary_plus_index"], ["dynasty", "dynasty_x_playoff"], "binary dynasty terms jointly zero after continuous index"),
        joint_wald(results["binary_plus_index"], [INDEX, f"{INDEX}_x_playoff"], "continuous index terms jointly zero after binary dynasty"),
        joint_wald(results["binary_index_prior_year"], ["dynasty", "dynasty_x_playoff"], "binary dynasty terms jointly zero after index and prior-year success"),
    ]

    # Two-way franchise and season clustering for the central combined model.
    numeric = specs["binary_plus_index"][0]
    x, names = design_matrix(df, numeric + ["playoff", "home", "unknown_home"], ["franchise", "season_end", "elo_bin"])
    two_way = fit_ols(df.gap_pct, x, names, df.franchise, df.season_end.astype(str))
    two_way_rows = [coefficient_record(
        two_way, coefficient, model="binary_plus_index", inference="two_way_franchise_season"
    ) for coefficient in specs["binary_plus_index"][1]]

    # Stability across holdouts of transition franchises.
    holdout_rows = []
    identifying = sorted(df.loc[df.dynasty == 1, "franchise"].unique())
    for omitted in identifying:
        sample = df[df.franchise != omitted]
        x, names = design_matrix(
            sample, numeric + ["playoff", "home", "unknown_home"], ["franchise", "season_end", "elo_bin"]
        )
        result = fit_ols(sample.gap_pct, x, names, sample.team_season_cluster)
        for coefficient in ["dynasty_x_playoff", f"{INDEX}_x_playoff"]:
            holdout_rows.append(coefficient_record(
                result, coefficient, model="binary_plus_index",
                inference="team_season_cluster", omitted_franchise=omitted,
            ))

    cv_specs = {name: values[0] for name, values in specs.items() if name in ["binary_dynasty", "continuous_index", "binary_plus_index"]}
    cv = cv_by_season(df, cv_specs)
    cv.to_csv(OUT / "prominence_cross_validation_by_season.csv", index=False)
    cv.groupby("model", as_index=False).agg(
        seasons=("held_out_season", "size"), total_test_N=("N_test", "sum"),
        mean_MSE=("MSE", "mean"), mean_RMSE=("RMSE", "mean"), mean_MAE=("MAE", "mean"),
    ).to_csv(OUT / "prominence_cross_validation_summary.csv", index=False)

    pd.DataFrame(rows).to_csv(OUT / "prominence_model_coefficients.csv", index=False)
    pd.DataFrame(fit_rows).to_csv(OUT / "prominence_model_fit.csv", index=False)
    pd.DataFrame(tests).to_csv(OUT / "prominence_nested_tests.csv", index=False)
    pd.DataFrame(two_way_rows).to_csv(OUT / "prominence_two_way_cluster.csv", index=False)
    pd.DataFrame(holdout_rows).to_csv(OUT / "prominence_franchise_holdouts.csv", index=False)

    playoff = df[df.is_playoff].copy()
    playoff["prominence_quintile"] = pd.qcut(playoff[INDEX], 5, labels=False, duplicates="drop") + 1
    playoff.groupby("prominence_quintile", as_index=False).agg(
        N=("gap_pct", "size"), mean_gap_pct=("gap_pct", "mean"),
        mean_prominence_index=(INDEX, "mean"), dynasty_share=("dynasty", "mean"),
    ).to_csv(OUT / "prominence_playoff_quintiles.csv", index=False)
    print("Wrote continuous-prominence model comparison")


if __name__ == "__main__":
    main()
