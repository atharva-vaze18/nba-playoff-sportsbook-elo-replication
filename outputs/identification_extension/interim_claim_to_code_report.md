# Interim Claim-to-Code Consistency Report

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
