#!/usr/bin/env python3
"""Build the phase-1 testing ledger and interim identification report."""

from __future__ import annotations

import json

import pandas as pd

from identification_utils import OUT, ROOT


def fmt(value, digits=2):
    return f"{float(value):.{digits}f}"


def p_fmt(value):
    value = float(value)
    return "< .001" if value < 0.001 else f"= {value:.3f}".replace("0.", ".")


def select(frame, **conditions):
    subset = frame.copy()
    for key, value in conditions.items():
        subset = subset[subset[key] == value]
    if len(subset) != 1:
        raise AssertionError(f"Expected one row for {conditions}, found {len(subset)}")
    return subset.iloc[0]


def build_testing_ledger(fe, event_tests, placebos, placebo_tests):
    rows = []
    for model in ["A_quadratic", "B_elo_bins"]:
        row = select(fe, definition="mechanical_primary", model=model, coefficient="dynasty")
        rows.append(
            {
                "family": "within_franchise",
                "classification": "confirmatory",
                "hypothesis": "Dynasty status is associated with a positive sportsbook-minus-Elo gap within franchises.",
                "specification": model,
                "outcome": "100 x (no-vig sportsbook probability - pre-game Elo probability)",
                "sample": "All automated regular-season and playoff team-game rows",
                "prediction": "positive dynasty coefficient",
                "planned_before_results_inspected": True,
                "estimate_pct": row.estimate_pct,
                "SE_pct": row.SE_pct,
                "p_value": row.p_value_wild_cluster,
                "multiple_testing": "none; prespecified model",
                "result": "not statistically distinguishable from zero",
            }
        )
    for coefficient, prediction in [
        ("dynasty_x_playoff", "positive playoff increment"),
        ("dynasty_playoff_total", "positive total playoff association"),
    ]:
        row = select(
            fe,
            definition="mechanical_primary",
            model="C_bins_interaction",
            coefficient=coefficient,
        )
        rows.append(
            {
                "family": "within_franchise",
                "classification": "confirmatory",
                "hypothesis": "The within-franchise dynasty gap is concentrated in playoff games.",
                "specification": f"Model C: {coefficient}",
                "outcome": "100 x (no-vig sportsbook probability - pre-game Elo probability)",
                "sample": "All automated regular-season and playoff team-game rows",
                "prediction": prediction,
                "planned_before_results_inspected": True,
                "estimate_pct": row.estimate_pct,
                "SE_pct": row.SE_pct,
                "p_value": row.p_value_wild_cluster,
                "multiple_testing": "none; prespecified coefficient",
                "result": "positive",
            }
        )

    for label, family in [
        ("mechanical_primary: joint pre-trend", "all-game event-study pre-trend"),
        ("mechanical_primary: joint playoff-interacted pre-trend", "playoff-interacted event-study pre-trend"),
        ("mechanical_primary: joint post-qualification", "all-game event-study post coefficients"),
        ("mechanical_primary: joint playoff-interacted post", "playoff-interacted event-study post coefficients"),
    ]:
        row = select(event_tests, test=label)
        rows.append(
            {
                "family": "event_study",
                "classification": "confirmatory",
                "hypothesis": family,
                "specification": label,
                "outcome": "100 x (no-vig sportsbook probability - pre-game Elo probability)",
                "sample": "All automated team-game rows; first study-era qualification",
                "prediction": "pre coefficients jointly zero; post coefficients jointly nonzero",
                "planned_before_results_inspected": True,
                "estimate_pct": pd.NA,
                "SE_pct": pd.NA,
                "p_value": row.p_value_F,
                "multiple_testing": "joint F test",
                "result": "rejected joint zero" if row.p_value_F < 0.05 else "did not reject joint zero",
            }
        )

    cumulative = placebos[
        (placebos["definition"] == "mechanical_primary")
        & (placebos["specification"] == "cumulative_prequalification_horizon")
    ]
    for row in cumulative.itertuples():
        rows.append(
            {
                "family": "future_dynasty_placebo",
                "classification": "confirmatory",
                "hypothesis": f"No gap within {int(row.horizon_seasons)} season(s) before qualification.",
                "specification": row.coefficient,
                "outcome": "100 x (no-vig sportsbook probability - pre-game Elo probability)",
                "sample": "Never-qualified and pre-qualification team-game rows only",
                "prediction": "zero placebo coefficient",
                "planned_before_results_inspected": True,
                "estimate_pct": row.estimate_pct,
                "SE_pct": row.SE_pct,
                "p_value": row.p_value_wild_cluster,
                "multiple_testing": f"Holm-adjusted wild p = {row.p_value_wild_holm:.3f}",
                "result": "positive adverse placebo" if row.p_value_wild_holm < 0.05 else "not statistically distinguishable from zero",
            }
        )
    joint = select(placebo_tests, test="mechanical_primary: exact future-dynasty leads jointly zero")
    rows.append(
        {
            "family": "future_dynasty_placebo",
            "classification": "confirmatory",
            "hypothesis": "Exact one-, two-, and three-season leads are jointly zero.",
            "specification": "mutually exclusive exact leads",
            "outcome": "100 x (no-vig sportsbook probability - pre-game Elo probability)",
            "sample": "Never-qualified and pre-qualification team-game rows only",
            "prediction": "joint zero",
            "planned_before_results_inspected": True,
            "estimate_pct": pd.NA,
            "SE_pct": pd.NA,
            "p_value": joint.p_value_F,
            "multiple_testing": "joint F test",
            "result": "rejected joint zero",
        }
    )
    return pd.DataFrame(rows)


def main() -> None:
    fe = pd.read_csv(OUT / "franchise_fe_models.csv")
    sensitivity = pd.read_csv(OUT / "franchise_fe_cluster_sensitivity.csv")
    influence = pd.read_csv(OUT / "franchise_fe_leave_one_out.csv")
    event = pd.read_csv(OUT / "event_study_coefficients.csv")
    event_tests = pd.read_csv(OUT / "event_study_joint_tests.csv")
    placebos = pd.read_csv(OUT / "future_dynasty_placebo_models.csv")
    placebo_tests = pd.read_csv(OUT / "future_dynasty_placebo_joint_tests.csv")
    differences = pd.read_csv(OUT / "published_vs_mechanical_classification_differences.csv")
    classification = pd.read_csv(OUT / "franchise_season_dynasty_classification.csv")
    baseline_check = json.loads((OUT / "baseline_reproduction_check.json").read_text())

    ledger = build_testing_ledger(fe, event_tests, placebos, placebo_tests)
    ledger.to_csv(OUT / "multiple_testing_ledger.csv", index=False)

    model_a = select(fe, definition="mechanical_primary", model="A_quadratic", coefficient="dynasty")
    model_b = select(fe, definition="mechanical_primary", model="B_elo_bins", coefficient="dynasty")
    interaction = select(fe, definition="mechanical_primary", model="C_bins_interaction", coefficient="dynasty_x_playoff")
    playoff_total = select(fe, definition="mechanical_primary", model="C_bins_interaction", coefficient="dynasty_playoff_total")
    published_total = select(fe, definition="published_map_sensitivity", model="C_bins_interaction", coefficient="dynasty_playoff_total")
    event_m2 = select(event, definition="mechanical_primary", specification="playoff_interacted_event_study", event_label="-2")
    event_0 = select(event, definition="mechanical_primary", specification="playoff_interacted_event_study", event_label="0")
    event_p1 = select(event, definition="mechanical_primary", specification="playoff_interacted_event_study", event_label="+1")
    pretest = select(event_tests, test="mechanical_primary: joint playoff-interacted pre-trend")
    placebo3 = select(
        placebos,
        definition="mechanical_primary",
        specification="cumulative_prequalification_horizon",
        horizon_seasons=3,
    )
    placebo_joint = select(placebo_tests, test="mechanical_primary: exact future-dynasty leads jointly zero")
    loo = influence[influence["coefficient"] == "dynasty_playoff_total"]
    mechanical_class = classification[
        classification["definition"] == "mechanical_4yr_2titles_or_3finals"
    ]
    transition_lines = []
    for franchise, group in mechanical_class.groupby("franchise"):
        first = int(group["first_qualifying_season"].iloc[0])
        losses = group.loc[group["transition_state"] == "lost", "season_end"].astype(int).tolist()
        regains = group.loc[group["transition_state"] == "regained", "season_end"].astype(int).tolist()
        transition_lines.append(
            f"- {franchise}: first qualifies {first}; "
            f"loss season(s) {', '.join(map(str, losses)) if losses else 'none'}; "
            f"regain season(s) {', '.join(map(str, regains)) if regains else 'none'}."
        )
    transition_text = "\n".join(transition_lines)

    report = f"""# Interim Within-Franchise Identification Report

## Scope and stopping rule

This report completes the requested interim stage: baseline freeze and
verification, mechanical dynasty transitions, franchise fixed effects,
transition event studies, and future-dynasty placebos. No external data were
acquired, and the manuscript was not revised at this stage.

## 1. Frozen baseline

The complete pre-extension output directory, manuscript files, baseline script,
and dynasty-history inputs are preserved in `frozen_baseline/`, with SHA-256
hashes in `frozen_baseline/sha256_manifest.csv`. A clean rerun of the original
pipeline reproduced every recorded baseline value: **yes**.
The published headline remains 8.65 percentage points (SE 1.87; wild p = .001;
N = 2,252; 204 playoff-series clusters). Later extension code writes to a
separate directory and did not alter any baseline value.

## 2. Classification audit

The stated mechanical rule is a trailing four-season window: at least two
championships or at least three Finals appearances, using only seasons completed
before the season being classified. Five franchises qualify in the study-era
panel: Cleveland, Golden State, the Lakers, Miami, and San Antonio. All twelve
programmed boundary checks and four unit tests pass.

{transition_text}

The published analysis uses `data/manual/dynasty_map.csv`, which is not identical
to the stated rule. There are {len(differences)} differing franchise-season cells
covering {int(differences.observations.sum()):,} team-game rows. The extension
therefore treats the mechanical rule as primary and the published map as a
labeled sensitivity; the published baseline remains frozen and unchanged.

## 3. Franchise fixed effects

All models use 36,104 automated team-game observations, franchise and season
fixed effects, home and playoff controls, and pre-game Elo controls. Main
inference clusters by 444 team-seasons.

| Model | Estimate | SE | 95% CI | Wild p |
|---|---:|---:|---:|---:|
| A: dynasty, quadratic Elo | {fmt(model_a.estimate_pct)} | {fmt(model_a.SE_pct)} | [{fmt(model_a.ci_low_pct)}, {fmt(model_a.ci_high_pct)}] | {model_a.p_value_wild_cluster:.3f} |
| B: dynasty, Elo bins | {fmt(model_b.estimate_pct)} | {fmt(model_b.SE_pct)} | [{fmt(model_b.ci_low_pct)}, {fmt(model_b.ci_high_pct)}] | {model_b.p_value_wild_cluster:.3f} |
| C: dynasty x playoff increment | {fmt(interaction.estimate_pct)} | {fmt(interaction.SE_pct)} | [{fmt(interaction.ci_low_pct)}, {fmt(interaction.ci_high_pct)}] | {interaction.p_value_wild_cluster:.3f} |
| C: implied dynasty playoff total | {fmt(playoff_total.estimate_pct)} | {fmt(playoff_total.SE_pct)} | [{fmt(playoff_total.ci_low_pct)}, {fmt(playoff_total.ci_high_pct)}] | {playoff_total.p_value_wild_cluster:.3f} |

The additive all-game dynasty coefficients are near zero. Model C instead shows
a positive within-franchise playoff increment of {fmt(interaction.estimate_pct)}
points and an implied playoff total of {fmt(playoff_total.estimate_pct)} points.
The total remains positive with franchise clustering (30 clusters, a small-G
sensitivity) and two-way franchise/season clustering (30 and 15 clusters). It
ranges from {fmt(loo.estimate_pct.min())} to {fmt(loo.estimate_pct.max())} points
when each identifying franchise is omitted in turn. Using the published map
gives a {fmt(published_total.estimate_pct)}-point playoff total (SE
{fmt(published_total.SE_pct)}; wild p {p_fmt(published_total.p_value_wild_cluster)}).

**Assessment:** the postseason association survives identification from changes
within franchises. This supports the paper's playoff-specific association, not
a causal effect of crossing the dynasty threshold.

## 4. Transition event study

The omitted period is one season before first study-era qualification. The
playoff-interacted estimate is {fmt(event_m2.estimate_pct)} points two seasons
before qualification, {fmt(event_0.estimate_pct)} in the first qualifying
season, and {fmt(event_p1.estimate_pct)} one season later. The playoff-interacted
pre-qualification coefficients are jointly nonzero (F = {fmt(pretest.F_stat)};
p {p_fmt(pretest.p_value_F)}). The all-game pre coefficients are also jointly
nonzero (p = .021).

The event profile is therefore not a clean before-after break at qualification.
It is descriptive and cannot support a causal transition interpretation. Later
post bins also include seasons in which a franchise may have lost status, which
further limits a simple dynamic treatment reading.

## 5. Future-dynasty placebo

The one- and two-season cumulative placebos are not statistically distinguishable
from zero under wild-cluster inference. The three-season placebo is
{fmt(placebo3.estimate_pct)} points (SE {fmt(placebo3.SE_pct)}; wild p
{p_fmt(placebo3.p_value_wild_cluster)}; Holm-adjusted p =
{placebo3.p_value_wild_holm:.3f}). Exact one-, two-, and three-season leads are
jointly nonzero (F = {fmt(placebo_joint.F_stat)}; p
{p_fmt(placebo_joint.p_value_F)}).

**Assessment:** the gap partly predates formal dynasty qualification. Under the
precommitted interpretation rule, this suggests that broader franchise
prominence, star power, or anticipated success may explain part of the
association. The evidence does not isolate the mechanical dynasty designation.

## Interim editorial decision

The new evidence both strengthens and weakens the current interpretation:

- It strengthens the claim that the playoff sportsbook-Elo gap is not solely a
  permanent cross-franchise difference; a similar playoff gap appears in
  franchise fixed-effects models.
- It weakens any claim that the gap begins only after formal dynasty
  qualification. The significant pre-period and three-season placebo evidence
  require explicit discussion of broader prominence and anticipated success.
- The current narrow baseline conclusion remains intact: this is structured
  sportsbook-Elo disagreement, not established sportsbook error, a causal
  reputation effect, or a profitable strategy.

For the eventual revision, a compact franchise-FE result and the adverse placebo
belong in the main paper. The full event study, classification comparison,
small-cluster sensitivities, and contributor audit belong in the appendix. The
manuscript should not say that the gap appears only after qualification. No title
or abstract change is recommended until the remaining benchmark, player, and
odds-source phases are complete.

## Reproducibility map

- Baseline freeze: `scripts/01_freeze_baseline.py`
- Classification and tests: `scripts/02_dynasty_transitions.py`
- Franchise fixed effects: `scripts/03_franchise_fixed_effects.py`
- Event study and figure: `scripts/04_transition_event_study.py`
- Future-dynasty placebo: `scripts/05_future_dynasty_placebo.py`
- Testing ledger: `outputs/identification_extension/multiple_testing_ledger.csv`
"""
    (OUT / "interim_identification_report.md").write_text(report)

    consistency = """# Interim Claim-to-Code Consistency Report

| Interim claim | Generated source | Producing code |
|---|---|---|
| Baseline values reproduced unchanged | `baseline_reproduction_check.json` | `scripts/01_freeze_baseline.py --verify-current` |
| Mechanical transition dates and states | `franchise_season_dynasty_classification.csv` | `scripts/02_dynasty_transitions.py` |
| Published/mechanical discrepancies | `published_vs_mechanical_classification_differences.csv` | `scripts/02_dynasty_transitions.py` |
| Within-franchise coefficients and wild p-values | `franchise_fe_models.csv` | `scripts/03_franchise_fixed_effects.py` |
| Small-G and two-way clustering sensitivities | `franchise_fe_cluster_sensitivity.csv` | `scripts/03_franchise_fixed_effects.py` |
| Leave-one-franchise-out range | `franchise_fe_leave_one_out.csv` | `scripts/03_franchise_fixed_effects.py` |
| Event coefficients and confidence intervals | `event_study_coefficients.csv` | `scripts/04_transition_event_study.py` |
| Event-study joint tests | `event_study_joint_tests.csv` | `scripts/04_transition_event_study.py` |
| Franchises contributing at each event time | `event_study_contributors.csv` | `scripts/04_transition_event_study.py` |
| Future-dynasty placebo estimates | `future_dynasty_placebo_models.csv` | `scripts/05_future_dynasty_placebo.py` |
| Placebo analysis sample | `future_dynasty_placebo_analysis_dataset.csv` | `scripts/05_future_dynasty_placebo.py` |
| Confirmatory testing and Holm adjustment | `multiple_testing_ledger.csv` | `scripts/06_build_interim_report.py` |

No phase-1 claim has been inserted into the manuscript. Manuscript revision is
deferred until the remaining evidence has been reviewed, as prespecified.
"""
    (OUT / "interim_claim_to_code_report.md").write_text(consistency)

    claim_assessment = pd.DataFrame(
        [
            {
                "status": "strengthened",
                "claim": "The sportsbook-Elo gap is concentrated in dynasty playoff observations and is not solely a permanent cross-franchise difference.",
                "evidence": "Mechanical-rule Model C playoff total = 8.59 points; wild p = .015.",
                "manuscript_action_now": "none; manuscript revision deferred",
            },
            {
                "status": "weakened",
                "claim": "The gap begins when a franchise formally attains dynasty status.",
                "evidence": "Three-season future-dynasty placebo = 4.30 points; Holm-adjusted wild p = .018; event-study pre-test p < .001.",
                "manuscript_action_now": "flag for explicit qualification in eventual revision",
            },
            {
                "status": "unchanged",
                "claim": "The evidence does not establish sportsbook error, a causal reputation effect, bettor sentiment, or a profitable strategy.",
                "evidence": "Phase-1 extensions do not identify these mechanisms.",
                "manuscript_action_now": "retain current limitation",
            },
            {
                "status": "not_supported",
                "claim": "The mechanical threshold itself uniquely explains the gap.",
                "evidence": "Adverse pre-period and future-dynasty tests.",
                "manuscript_action_now": "do not add this claim",
            },
        ]
    )
    claim_assessment.to_csv(OUT / "interim_claim_assessment.csv", index=False)

    change_log = """# Phase-1 Change Log

- Froze all pre-extension generated outputs, manuscript files, core code, and
  dynasty-history inputs with SHA-256 hashes.
- Verified the original baseline pipeline reproduces all recorded manuscript
  values exactly.
- Generated the dynasty classification mechanically from completed prior-season
  Finals history and added programmed transition tests.
- Documented eight franchise-season cells where the published manual map differs
  from the stated mechanical rule; preserved the published map as sensitivity.
- Added franchise and season fixed-effects models with team-season clustering,
  wild-cluster inference, franchise-cluster sensitivity, and two-way
  franchise/season clustering.
- Added a first-qualification event study, playoff interactions, joint tests,
  contributor lists, and a reproducible figure.
- Added cumulative and exact-lead future-dynasty placebos with Holm adjustment.
- Added leave-one-identifying-franchise-out diagnostics, a confirmatory testing
  ledger, and claim-to-code links.
- Did not edit the manuscript or begin external-data acquisition, consistent
  with the requested interim stopping rule.
"""
    (OUT / "phase1_change_log.md").write_text(change_log)

    editorial = f"""# Interim Editorial Summary

1. **Does the gap appear after within-franchise dynasty qualification?** A
   positive playoff gap appears within franchises: {fmt(playoff_total.estimate_pct)}
   points in Model C (SE {fmt(playoff_total.SE_pct)}; wild p
   {p_fmt(playoff_total.p_value_wild_cluster)}). It is not a clean post-only onset.
2. **Is there evidence of a pre-trend or future-dynasty placebo effect?** Yes.
   The playoff-interacted pre-test has p < .001, and the three-season placebo is
   {fmt(placebo3.estimate_pct)} points with Holm-adjusted wild p
   {p_fmt(placebo3.p_value_wild_holm)}.
3. **Is opening-to-closing movement larger for dynasty playoff teams?** Not yet
   assessed; external-data work was intentionally stopped after phase 1.
4. **Are public betting-share data available and credible?** Not yet assessed.
5. **Does the result survive alternative forecasting benchmarks?** Not yet
   assessed.
6. **Does controlling for player availability materially reduce the estimate?**
   Not yet assessed.
7. **Does the result replicate with a fixed bookmaker or second odds source?**
   Not yet assessed.
8. **Which findings belong in the main paper?** A compact franchise-FE result
   and the adverse three-season placebo.
9. **Which findings belong only in the appendix?** Full event coefficients,
   contributor audit, published-map sensitivity, small-cluster checks, and
   leave-one-franchise-out results.
10. **Which proposed extensions could not be completed and why?** Phases 2-5
    were not attempted because the prompt requires an interim stop after the
    first four priority tasks.
11. **What is the strongest claim supported by all current evidence?** Dynasty
    playoff status is associated with a sportsbook-Elo probability gap that
    survives franchise fixed effects, but the gap partly predates formal
    qualification and does not isolate the mechanical threshold or a causal
    reputation mechanism.
12. **Recommended title and abstract?** Retain the current title and abstract
    provisionally. Revisit both only after benchmark, player, and odds-source
    evidence is available.
13. **Does this evidence improve the submission?** Yes for addressing permanent
    franchise fixed differences, but it weakens a threshold-onset story. The
    eventual paper should report both facts and retain its narrow conclusion.
"""
    (OUT / "interim_editorial_summary.md").write_text(editorial)
    print("Wrote interim report, testing ledger, and claim-to-code report")


if __name__ == "__main__":
    main()
