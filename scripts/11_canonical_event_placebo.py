#!/usr/bin/env python3
"""Canonical transition event study and future-dynasty placebo analyses."""

from __future__ import annotations

import matplotlib.pyplot as plt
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
EVENT_TERMS = ["event_le_m4", "event_m3", "event_m2", "event_0", "event_p1", "event_p2", "event_ge_p3"]
LABELS = {
    "event_le_m4": "<=-4", "event_m3": "-3", "event_m2": "-2",
    "omitted_m1": "-1 (omitted)", "event_0": "0", "event_p1": "+1",
    "event_p2": "+2", "event_ge_p3": ">=+3",
}


def category(value):
    if pd.isna(value): return None
    value = int(value)
    if value <= -4: return "event_le_m4"
    if value == -3: return "event_m3"
    if value == -2: return "event_m2"
    if value == -1: return "omitted_m1"
    if value == 0: return "event_0"
    if value == 1: return "event_p1"
    if value == 2: return "event_p2"
    return "event_ge_p3"


def prepare(data):
    df = data.copy()
    classification = pd.read_csv(OUT / "canonical_franchise_season_classification.csv")
    canonical = classification[classification.canonical.astype(bool)]
    first = canonical.groupby("franchise").season_end.min().to_dict()
    df["ever_canonical"] = df.franchise.isin(first)
    df["first_qualification"] = df.franchise.map(first)
    df["event_time"] = df.season_end - df.first_qualification
    df["event_category"] = df.event_time.map(category)
    df["gap_pct"] = 100 * df.gap.astype(float)
    df["playoff"] = df.is_playoff.astype(float)
    df["home"] = df.is_home.astype(float)
    df["unknown_home"] = df.neutral_or_unknown_home.astype(float)
    df["elo_bin"] = pd.cut(
        df.elo_prob.clip(0, 1), np.linspace(0, 1, 11), include_lowest=True,
        labels=[f"{i:02d}" for i in range(1, 11)],
    ).astype(str)
    for term in EVENT_TERMS:
        df[term] = (df.event_category == term).astype(float)
        df[f"{term}_x_playoff"] = df[term] * df.playoff
    return df


def event_fit(df, omitted_franchise="none"):
    sample = df if omitted_franchise == "none" else df[df.franchise != omitted_franchise]
    categories = ["franchise", "season_end", "elo_bin"]
    numeric = EVENT_TERMS + ["home", "unknown_home", "playoff"]
    x, names = design_matrix(sample, numeric, categories)
    main = fit_ols(sample.gap_pct, x, names, sample.team_season_cluster)
    rows = [coefficient_record(
        main, term, specification="all_games_event_study",
        omitted_franchise=omitted_franchise, event_label=LABELS[term],
    ) for term in EVENT_TERMS]
    tests = [
        joint_wald(main, EVENT_TERMS[:3], f"all-game pre; omitted={omitted_franchise}"),
        joint_wald(main, EVENT_TERMS[3:], f"all-game post; omitted={omitted_franchise}"),
    ]

    interactions = [f"{term}_x_playoff" for term in EVENT_TERMS]
    x, names = design_matrix(sample, EVENT_TERMS + interactions + ["home", "unknown_home", "playoff"], categories)
    focused = fit_ols(sample.gap_pct, x, names, sample.team_season_cluster)
    rows += [coefficient_record(
        focused, term, specification="playoff_interacted_event_study",
        omitted_franchise=omitted_franchise,
        event_label=LABELS[term.replace("_x_playoff", "")],
    ) for term in interactions]
    tests += [
        joint_wald(focused, interactions[:3], f"playoff-interacted pre; omitted={omitted_franchise}"),
        joint_wald(focused, interactions[3:], f"playoff-interacted post; omitted={omitted_franchise}"),
    ]
    return rows, tests


def placebo_fit(df):
    sample = df[(~df.ever_canonical) | (df.event_time < 0)].copy()
    controls = ["home", "unknown_home", "playoff"]
    categories = ["franchise", "season_end", "elo_bin"]
    rows = []
    for horizon in [1, 2, 3]:
        term = f"future_dynasty_within_{horizon}"
        sample[term] = (sample.ever_canonical & sample.event_time.between(-horizon, -1)).astype(float)
        x, names = design_matrix(sample, [term] + controls, categories)
        result = fit_ols(sample.gap_pct, x, names, sample.team_season_cluster)
        row = coefficient_record(result, term, specification="cumulative_horizon", horizon=horizon)
        row["p_value_wild_cluster"] = wild_cluster_pvalue(
            result, sample.team_season_cluster, term, WILD_BOOTSTRAPS,
            seed_offset=7000 + horizon,
        )
        row["wild_bootstrap_reps"] = WILD_BOOTSTRAPS
        row["treated_observations"] = int(sample[term].sum())
        row["treated_franchises"] = ";".join(sorted(sample.loc[sample[term] == 1, "franchise"].unique()))
        rows.append(row)
    adjusted = holm_adjust([row["p_value_wild_cluster"] for row in rows])
    for row, p in zip(rows, adjusted): row["p_value_wild_holm"] = p

    exact = []
    for lead in [3, 2, 1]:
        term = f"future_exact_lead_{lead}"
        sample[term] = (sample.ever_canonical & (sample.event_time == -lead)).astype(float)
        exact.append(term)
    x, names = design_matrix(sample, exact + controls, categories)
    result = fit_ols(sample.gap_pct, x, names, sample.team_season_cluster)
    rows += [coefficient_record(result, term, specification="exact_leads", horizon=int(term[-1])) for term in exact]
    test = joint_wald(result, exact, "exact future-dynasty leads jointly zero")
    return rows, [test], sample


def contributors(df):
    rows = []
    order = ["event_le_m4", "event_m3", "event_m2", "omitted_m1", "event_0", "event_p1", "event_p2", "event_ge_p3"]
    for item in order:
        sample = df[df.event_category == item]
        rows.append({
            "event_category": item, "event_label": LABELS[item],
            "franchises": ";".join(sorted(sample.franchise.unique())),
            "franchise_count": sample.franchise.nunique(), "team_game_observations": len(sample),
            "playoff_observations": int(sample.is_playoff.sum()),
        })
    return pd.DataFrame(rows)


def figure(coefficients):
    base = coefficients[coefficients.omitted_franchise == "none"]
    x_labels = ["<=-4", "-3", "-2", "-1", "0", "+1", "+2", ">=+3"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, spec, title in zip(
        axes,
        ["all_games_event_study", "playoff_interacted_event_study"],
        ["All-game event coefficients", "Additional playoff event coefficients"],
    ):
        subset = base[base.specification == spec].set_index("event_label")
        estimates, lows, highs = [], [], []
        for label in x_labels:
            if label == "-1": values = (0.0, 0.0, 0.0)
            else:
                row = subset.loc[label]
                values = (row.estimate_pct, row.ci_low_pct, row.ci_high_pct)
            estimates.append(values[0]); lows.append(values[1]); highs.append(values[2])
        estimates = np.asarray(estimates)
        error = np.vstack([estimates - lows, np.asarray(highs) - estimates])
        ax.errorbar(range(8), estimates, yerr=error, fmt="o", color="#1f5a7a", ecolor="#6e8795", capsize=3)
        ax.axhline(0, color="#333333", linewidth=0.8)
        ax.axvline(3.5, color="#999999", linewidth=0.8, linestyle="--")
        ax.set_xticks(range(8), x_labels); ax.set_title(title); ax.set_xlabel("Seasons relative to first qualification")
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Sportsbook minus Elo probability (percentage points)")
    fig.suptitle("Canonical dynasty-transition event study")
    fig.tight_layout()
    fig.savefig(OUT / "canonical_event_study.png", dpi=220, bbox_inches="tight")
    fig.savefig(OUT / "canonical_event_study.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    data = pd.read_csv(OUT / "canonical_analysis_team_games.csv", parse_dates=["date"])
    df = prepare(data)
    identifying = sorted(df.loc[df.ever_canonical, "franchise"].unique())
    coef_rows, test_rows = [], []
    for omitted in ["none"] + identifying:
        rows, tests = event_fit(df, omitted)
        coef_rows += rows; test_rows += tests
    coefficients = pd.DataFrame(coef_rows)
    coefficients.to_csv(OUT / "canonical_event_study_coefficients.csv", index=False)
    pd.DataFrame(test_rows).to_csv(OUT / "canonical_event_study_joint_tests.csv", index=False)
    contributors(df).to_csv(OUT / "canonical_event_study_contributors.csv", index=False)
    figure(coefficients)

    placebo_rows, placebo_tests, sample = placebo_fit(df)
    pd.DataFrame(placebo_rows).to_csv(OUT / "canonical_future_dynasty_placebos.csv", index=False)
    pd.DataFrame(placebo_tests).to_csv(OUT / "canonical_future_dynasty_joint_test.csv", index=False)
    sample.to_csv(OUT / "canonical_future_dynasty_analysis_dataset.csv", index=False)
    print("Wrote canonical event-study and placebo outputs")


if __name__ == "__main__":
    main()
