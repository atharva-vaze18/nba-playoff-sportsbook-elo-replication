#!/usr/bin/env python3
"""Estimate descriptive within-franchise dynasty-transition event studies."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from identification_utils import (
    OUT,
    add_model_fields,
    coefficient_record,
    design_matrix,
    fit_ols,
    joint_wald,
    load_extension_dataset,
)


EVENT_TERMS = ["event_le_m4", "event_m3", "event_m2", "event_0", "event_p1", "event_p2", "event_ge_p3"]
EVENT_LABELS = {
    "event_le_m4": "<=-4",
    "event_m3": "-3",
    "event_m2": "-2",
    "omitted_m1": "-1 (omitted)",
    "event_0": "0",
    "event_p1": "+1",
    "event_p2": "+2",
    "event_ge_p3": ">=+3",
}


def event_category(value) -> str | None:
    if pd.isna(value):
        return None
    value = int(value)
    if value <= -4:
        return "event_le_m4"
    if value == -3:
        return "event_m3"
    if value == -2:
        return "event_m2"
    if value == -1:
        return "omitted_m1"
    if value == 0:
        return "event_0"
    if value == 1:
        return "event_p1"
    if value == 2:
        return "event_p2"
    return "event_ge_p3"


def definition_event_time(data: pd.DataFrame, definition: str) -> pd.DataFrame:
    df = data.copy()
    if definition == "mechanical_primary":
        df["event_time_active"] = df["event_time"]
        return df
    classification = pd.read_csv(OUT / "franchise_season_dynasty_classification.csv")
    published = classification[classification["definition"] == "published_manual_map_sensitivity"]
    first = published.groupby("franchise")["first_qualifying_season"].first().to_dict()
    df["event_time_active"] = df["season_end"] - df["franchise"].map(first)
    return df


def add_events(data: pd.DataFrame) -> pd.DataFrame:
    df = data.copy()
    df["event_category"] = df["event_time_active"].map(event_category)
    for term in EVENT_TERMS:
        df[term] = (df["event_category"] == term).astype(float)
        df[f"{term}_x_playoff"] = df[term] * df["playoff"]
    return df


def estimate(data: pd.DataFrame, definition: str):
    df = add_model_fields(data, "dynasty_mechanical")
    df = add_events(df)
    categories = ["franchise", "season_end", "elo_bin"]
    numeric = EVENT_TERMS + ["home", "unknown_home", "playoff"]
    x, names = design_matrix(df, numeric, categories)
    main = fit_ols(df["gap_pct"], x, names, df["team_season_cluster"])
    rows = [
        coefficient_record(
            main,
            term,
            definition=definition,
            specification="all_games_event_study",
            event_label=EVENT_LABELS[term],
        )
        for term in EVENT_TERMS
    ]
    tests = [
        joint_wald(main, EVENT_TERMS[:3], f"{definition}: joint pre-trend"),
        joint_wald(main, EVENT_TERMS[3:], f"{definition}: joint post-qualification"),
    ]

    interactions = [f"{term}_x_playoff" for term in EVENT_TERMS]
    int_numeric = EVENT_TERMS + interactions + ["home", "unknown_home", "playoff"]
    x_int, names_int = design_matrix(df, int_numeric, categories)
    focused = fit_ols(df["gap_pct"], x_int, names_int, df["team_season_cluster"])
    rows.extend(
        coefficient_record(
            focused,
            term,
            definition=definition,
            specification="playoff_interacted_event_study",
            event_label=EVENT_LABELS[term.replace("_x_playoff", "")],
        )
        for term in interactions
    )
    tests.extend(
        [
            joint_wald(focused, interactions[:3], f"{definition}: joint playoff-interacted pre-trend"),
            joint_wald(focused, interactions[3:], f"{definition}: joint playoff-interacted post"),
        ]
    )
    return pd.DataFrame(rows), pd.DataFrame(tests), df


def contributors(data: pd.DataFrame, definition: str) -> pd.DataFrame:
    treated = data[data["event_category"].notna()].copy()
    rows = []
    order = ["event_le_m4", "event_m3", "event_m2", "omitted_m1", "event_0", "event_p1", "event_p2", "event_ge_p3"]
    for category in order:
        subset = treated[treated["event_category"] == category]
        by_franchise = subset.groupby("franchise").agg(observations=("gap", "size"), playoff_observations=("is_playoff", "sum"))
        rows.append(
            {
                "definition": definition,
                "event_category": category,
                "event_label": EVENT_LABELS[category],
                "franchises": ";".join(by_franchise.index.tolist()),
                "franchise_count": len(by_franchise),
                "team_game_observations": int(by_franchise["observations"].sum()) if len(by_franchise) else 0,
                "playoff_observations": int(by_franchise["playoff_observations"].sum()) if len(by_franchise) else 0,
            }
        )
    return pd.DataFrame(rows)


def make_figure(coefficients: pd.DataFrame) -> None:
    primary = coefficients[coefficients["definition"] == "mechanical_primary"].copy()
    specs = [
        ("all_games_event_study", "All-game event coefficients"),
        ("playoff_interacted_event_study", "Additional playoff event coefficients"),
    ]
    x_labels = ["<=-4", "-3", "-2", "-1", "0", "+1", "+2", ">=+3"]
    x = np.arange(len(x_labels))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, (spec, title) in zip(axes, specs):
        subset = primary[primary["specification"] == spec].set_index("event_label")
        estimates, lows, highs = [], [], []
        for label in x_labels:
            if label == "-1":
                estimates.append(0.0)
                lows.append(0.0)
                highs.append(0.0)
            else:
                row = subset.loc[label]
                estimates.append(row["estimate_pct"])
                lows.append(row["ci_low_pct"])
                highs.append(row["ci_high_pct"])
        estimates = np.asarray(estimates, float)
        errors = np.vstack([estimates - np.asarray(lows), np.asarray(highs) - estimates])
        ax.errorbar(x, estimates, yerr=errors, fmt="o", color="#1f5a7a", ecolor="#6e8795", capsize=3)
        ax.axhline(0, color="#333333", linewidth=0.8)
        ax.axvline(3.5, color="#999999", linewidth=0.8, linestyle="--")
        ax.set_xticks(x, x_labels)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Seasons relative to first qualification")
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Sportsbook minus Elo probability (percentage points)")
    fig.suptitle("Within-franchise dynasty-transition event study", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "figure_event_study.png", dpi=220, bbox_inches="tight")
    fig.savefig(OUT / "figure_event_study.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_extension_dataset()
    coefficient_tables = []
    test_tables = []
    contributor_tables = []
    for definition in ["mechanical_primary", "published_map_sensitivity"]:
        active = definition_event_time(data, definition)
        coefficients, tests, modeled = estimate(active, definition)
        coefficient_tables.append(coefficients)
        test_tables.append(tests)
        contributor_tables.append(contributors(modeled, definition))
    coefficients = pd.concat(coefficient_tables, ignore_index=True)
    coefficients.to_csv(OUT / "event_study_coefficients.csv", index=False)
    pd.concat(test_tables, ignore_index=True).to_csv(OUT / "event_study_joint_tests.csv", index=False)
    pd.concat(contributor_tables, ignore_index=True).to_csv(OUT / "event_study_contributors.csv", index=False)
    make_figure(coefficients)
    print("Wrote event-study outputs")


if __name__ == "__main__":
    main()
