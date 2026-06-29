#!/usr/bin/env python3
"""Test whether the gap predates formal dynasty qualification."""

from __future__ import annotations

import pandas as pd

from identification_utils import (
    OUT,
    WILD_BOOTSTRAPS,
    add_model_fields,
    coefficient_record,
    design_matrix,
    fit_ols,
    holm_adjust,
    joint_wald,
    load_extension_dataset,
    wild_cluster_pvalue,
)


def add_definition_event_time(data: pd.DataFrame, definition: str) -> pd.DataFrame:
    df = data.copy()
    if definition == "mechanical_primary":
        df["event_time_active"] = df["event_time"]
        df["ever_active"] = df["ever_dynasty_mechanical"]
        return df
    classification = pd.read_csv(OUT / "franchise_season_dynasty_classification.csv")
    published = classification[classification["definition"] == "published_manual_map_sensitivity"]
    first = published.groupby("franchise")["first_qualifying_season"].first().to_dict()
    df["event_time_active"] = df["season_end"] - df["franchise"].map(first)
    df["ever_active"] = df["franchise"].isin(first)
    return df


def placebo_sample(data: pd.DataFrame) -> pd.DataFrame:
    # Exclude post-qualification observations so the placebo is not contaminated
    # by the treatment period it is intended to precede.
    return data[(~data["ever_active"]) | (data["event_time_active"] < 0)].copy()


def run_definition(data: pd.DataFrame, definition: str):
    active = add_definition_event_time(data, definition)
    active = add_model_fields(active, "dynasty_mechanical")
    sample = placebo_sample(active)
    rows = []
    categories = ["franchise", "season_end", "elo_bin"]
    controls = ["home", "unknown_home", "playoff"]
    for horizon in [1, 2, 3]:
        term = f"future_dynasty_within_{horizon}"
        sample[term] = (
            sample["ever_active"]
            & sample["event_time_active"].between(-horizon, -1, inclusive="both")
        ).astype(float)
        x, names = design_matrix(sample, [term] + controls, categories)
        result = fit_ols(sample["gap_pct"], x, names, sample["team_season_cluster"])
        row = coefficient_record(
            result,
            term,
            definition=definition,
            specification="cumulative_prequalification_horizon",
            horizon_seasons=horizon,
        )
        row["p_value_wild_cluster"] = wild_cluster_pvalue(
            result,
            sample["team_season_cluster"],
            term,
            WILD_BOOTSTRAPS,
            seed_offset=sum(map(ord, definition + term)),
        )
        row["wild_bootstrap_reps"] = WILD_BOOTSTRAPS
        row["treated_observations"] = int(sample[term].sum())
        row["treated_franchises"] = ";".join(sorted(sample.loc[sample[term] == 1, "franchise"].unique()))
        rows.append(row)
    adjusted = holm_adjust([row["p_value_wild_cluster"] for row in rows])
    for row, value in zip(rows, adjusted):
        row["p_value_wild_holm"] = value

    exact_terms = []
    for lead in [3, 2, 1]:
        term = f"future_exact_lead_{lead}"
        sample[term] = (sample["ever_active"] & (sample["event_time_active"] == -lead)).astype(float)
        exact_terms.append(term)
    x, names = design_matrix(sample, exact_terms + controls, categories)
    exact = fit_ols(sample["gap_pct"], x, names, sample["team_season_cluster"])
    exact_rows = [
        coefficient_record(
            exact,
            term,
            definition=definition,
            specification="mutually_exclusive_exact_leads",
            horizon_seasons=int(term.rsplit("_", 1)[1]),
        )
        for term in exact_terms
    ]
    joint = joint_wald(exact, exact_terms, f"{definition}: exact future-dynasty leads jointly zero")
    return pd.DataFrame(rows + exact_rows), pd.DataFrame([joint]), sample


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_extension_dataset()
    outputs, tests, datasets = [], [], []
    for definition in ["mechanical_primary", "published_map_sensitivity"]:
        rows, joint, sample = run_definition(data, definition)
        outputs.append(rows)
        tests.append(joint)
        sample = sample.copy()
        sample["placebo_definition"] = definition
        datasets.append(sample)
    pd.concat(outputs, ignore_index=True).to_csv(OUT / "future_dynasty_placebo_models.csv", index=False)
    pd.concat(tests, ignore_index=True).to_csv(OUT / "future_dynasty_placebo_joint_tests.csv", index=False)
    pd.concat(datasets, ignore_index=True).to_csv(OUT / "future_dynasty_placebo_analysis_dataset.csv", index=False)
    print("Wrote future-dynasty placebo outputs")


if __name__ == "__main__":
    main()
