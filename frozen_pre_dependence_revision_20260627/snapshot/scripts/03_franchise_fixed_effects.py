#!/usr/bin/env python3
"""Estimate prespecified all-game franchise fixed-effects models."""

from __future__ import annotations

import numpy as np
import pandas as pd

from identification_utils import (
    OUT,
    WILD_BOOTSTRAPS,
    add_model_fields,
    coefficient_record,
    design_matrix,
    fit_ols,
    load_extension_dataset,
    model_spec,
    wild_cluster_pvalue,
)


DEFINITIONS = {
    "mechanical_primary": "dynasty_mechanical",
    "published_map_sensitivity": "dynasty_published_map",
}
MODELS = ["A_quadratic", "B_elo_bins", "C_bins_interaction"]


def playoff_total_record(result, model: str, definition: str, inference: str) -> dict:
    dynasty_idx = result.names.index("dynasty")
    interaction_idx = result.names.index("dynasty_x_playoff")
    estimate = result.beta[dynasty_idx] + result.beta[interaction_idx]
    variance = (
        result.vcov[dynasty_idx, dynasty_idx]
        + result.vcov[interaction_idx, interaction_idx]
        + 2.0 * result.vcov[dynasty_idx, interaction_idx]
    )
    se = float(np.sqrt(max(variance, 0.0)))
    dof = max(min(result.cluster_counts) - 1, 1)
    from scipy import stats

    p_value = float(2.0 * stats.t.sf(abs(estimate / se), dof)) if se > 0 else np.nan
    return {
        "definition": definition,
        "model": model,
        "inference": inference,
        "coefficient": "dynasty_playoff_total",
        "estimate_pct": float(estimate),
        "SE_pct": se,
        "ci_low_pct": float(estimate - 1.96 * se),
        "ci_high_pct": float(estimate + 1.96 * se),
        "t_stat": float(estimate / se) if se > 0 else np.nan,
        "p_value_cluster_t": p_value,
        "N": result.n,
        "parameters": result.k,
        "cluster_count_1": result.cluster_counts[0],
        "cluster_count_2": result.cluster_counts[1] if len(result.cluster_counts) > 1 else np.nan,
    }


def run_one(data: pd.DataFrame, definition: str, dynasty_col: str, model: str):
    df = add_model_fields(data, dynasty_col)
    numeric, categorical = model_spec(model)
    x, names = design_matrix(df, numeric, categorical)
    main = fit_ols(df["gap_pct"], x, names, df["team_season_cluster"])
    rows = []
    tested = ["dynasty"] + (["dynasty_x_playoff"] if model == "C_bins_interaction" else [])
    for coefficient in tested:
        record = coefficient_record(
            main,
            coefficient,
            definition=definition,
            model=model,
            inference="team_season_cluster_main",
        )
        record["p_value_wild_cluster"] = wild_cluster_pvalue(
            main,
            df["team_season_cluster"],
            coefficient,
            WILD_BOOTSTRAPS,
            seed_offset=sum(map(ord, definition + model + coefficient)),
        )
        record["wild_bootstrap_reps"] = WILD_BOOTSTRAPS
        rows.append(record)
    if model == "C_bins_interaction":
        total = playoff_total_record(main, model, definition, "team_season_cluster_main")
        # Reparameterize so the dynasty coefficient is the playoff total for wild inference.
        df["dynasty_x_regular"] = df["dynasty"] * (1.0 - df["playoff"])
        rep_numeric = ["dynasty", "dynasty_x_regular", "home", "unknown_home", "playoff"]
        rep_x, rep_names = design_matrix(df, rep_numeric, categorical)
        rep_result = fit_ols(df["gap_pct"], rep_x, rep_names, df["team_season_cluster"])
        total["p_value_wild_cluster"] = wild_cluster_pvalue(
            rep_result,
            df["team_season_cluster"],
            "dynasty",
            WILD_BOOTSTRAPS,
            seed_offset=sum(map(ord, definition + model + "playoff_total")),
        )
        total["wild_bootstrap_reps"] = WILD_BOOTSTRAPS
        rows.append(total)

    sensitivity = []
    franchise_result = fit_ols(df["gap_pct"], x, names, df["franchise"])
    two_way_result = fit_ols(
        df["gap_pct"], x, names, df["franchise"], df["season_end"].astype(str)
    )
    for inference, result in [
        ("franchise_cluster_small_G_sensitivity", franchise_result),
        ("two_way_franchise_and_season_sensitivity", two_way_result),
    ]:
        for coefficient in tested:
            sensitivity.append(
                coefficient_record(
                    result,
                    coefficient,
                    definition=definition,
                    model=model,
                    inference=inference,
                )
            )
        if model == "C_bins_interaction":
            sensitivity.append(playoff_total_record(result, model, definition, inference))
    return rows, sensitivity


def identifying_variation(data: pd.DataFrame, definition: str, dynasty_col: str) -> pd.DataFrame:
    units = (
        data.groupby(["franchise", "season_end"], as_index=False)
        .agg(status=(dynasty_col, "first"), observations=("gap", "size"), playoff_observations=("is_playoff", "sum"))
        .sort_values(["franchise", "season_end"])
    )
    rows = []
    for franchise, group in units.groupby("franchise"):
        statuses = group["status"].astype(bool)
        if statuses.nunique() < 2:
            continue
        transition_seasons = group.loc[statuses.ne(statuses.shift()), "season_end"].tolist()
        if transition_seasons and transition_seasons[0] == group["season_end"].min():
            transition_seasons = transition_seasons[1:]
        rows.append(
            {
                "definition": definition,
                "franchise": franchise,
                "first_observed_season": int(group["season_end"].min()),
                "last_observed_season": int(group["season_end"].max()),
                "treated_seasons": ";".join(map(str, group.loc[statuses, "season_end"].astype(int))),
                "untreated_seasons": ";".join(map(str, group.loc[~statuses, "season_end"].astype(int))),
                "status_change_seasons": ";".join(map(str, transition_seasons)),
                "observations": int(group["observations"].sum()),
                "playoff_observations": int(group["playoff_observations"].sum()),
            }
        )
    return pd.DataFrame(rows)


def influence_diagnostics(data: pd.DataFrame) -> pd.DataFrame:
    identifying = identifying_variation(data, "mechanical_primary", "dynasty_mechanical")
    rows = []
    for omitted in identifying["franchise"]:
        subset = data[data["franchise"] != omitted].copy()
        df = add_model_fields(subset, "dynasty_mechanical")
        numeric, categorical = model_spec("C_bins_interaction")
        x, names = design_matrix(df, numeric, categorical)
        result = fit_ols(df["gap_pct"], x, names, df["team_season_cluster"])
        interaction = coefficient_record(
            result,
            "dynasty_x_playoff",
            definition="mechanical_primary",
            model="C_bins_interaction",
            inference="team_season_cluster",
            omitted_franchise=omitted,
        )
        total = playoff_total_record(
            result, "C_bins_interaction", "mechanical_primary", "team_season_cluster"
        )
        total["omitted_franchise"] = omitted
        rows.extend([interaction, total])
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_extension_dataset()
    main_rows = []
    sensitivity_rows = []
    identifying_rows = []
    for definition, dynasty_col in DEFINITIONS.items():
        for model in MODELS:
            rows, sensitivity = run_one(data, definition, dynasty_col, model)
            main_rows.extend(rows)
            sensitivity_rows.extend(sensitivity)
        identifying_rows.append(identifying_variation(data, definition, dynasty_col))
    pd.DataFrame(main_rows).to_csv(OUT / "franchise_fe_models.csv", index=False)
    pd.DataFrame(sensitivity_rows).to_csv(OUT / "franchise_fe_cluster_sensitivity.csv", index=False)
    pd.concat(identifying_rows, ignore_index=True).to_csv(
        OUT / "within_franchise_identifying_variation.csv", index=False
    )
    influence_diagnostics(data).to_csv(OUT / "franchise_fe_leave_one_out.csv", index=False)
    print("Wrote franchise fixed-effects outputs")


if __name__ == "__main__":
    main()
