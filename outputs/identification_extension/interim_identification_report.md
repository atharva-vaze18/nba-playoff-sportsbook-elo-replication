# Interim Within-Franchise Identification Report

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

- CLE: first qualifies 2018; loss season(s) 2021; regain season(s) none.
- GSW: first qualifies 2018; loss season(s) 2022; regain season(s) none.
- LAL: first qualifies 2011; loss season(s) 2014; regain season(s) none.
- MIA: first qualifies 2014; loss season(s) 2017; regain season(s) none.
- SAS: first qualifies 2008; loss season(s) 2010; regain season(s) none.

The published analysis uses `data/manual/dynasty_map.csv`, which is not identical
to the stated rule. There are 8 differing franchise-season cells
covering 691 team-game rows. The extension
therefore treats the mechanical rule as primary and the published map as a
labeled sensitivity; the published baseline remains frozen and unchanged.

## 3. Franchise fixed effects

All models use 36,104 automated team-game observations, franchise and season
fixed effects, home and playoff controls, and pre-game Elo controls. Main
inference clusters by 444 team-seasons.

| Model | Estimate | SE | 95% CI | Wild p |
|---|---:|---:|---:|---:|
| A: dynasty, quadratic Elo | 0.42 | 1.44 | [-2.39, 3.24] | 0.812 |
| B: dynasty, Elo bins | 0.43 | 1.43 | [-2.37, 3.23] | 0.788 |
| C: dynasty x playoff increment | 9.11 | 2.75 | [3.73, 14.49] | 0.021 |
| C: implied dynasty playoff total | 8.59 | 2.34 | [4.00, 13.17] | 0.015 |

The additive all-game dynasty coefficients are near zero. Model C instead shows
a positive within-franchise playoff increment of 9.11
points and an implied playoff total of 8.59 points.
The total remains positive with franchise clustering (30 clusters, a small-G
sensitivity) and two-way franchise/season clustering (30 and 15 clusters). It
ranges from 5.47 to 9.98 points
when each identifying franchise is omitted in turn. Using the published map
gives a 7.46-point playoff total (SE
1.75; wild p = .001).

**Assessment:** the postseason association survives identification from changes
within franchises. This supports the paper's playoff-specific association, not
a causal effect of crossing the dynasty threshold.

## 4. Transition event study

The omitted period is one season before first study-era qualification. The
playoff-interacted estimate is 6.92 points two seasons
before qualification, 11.48 in the first qualifying
season, and 11.03 one season later. The playoff-interacted
pre-qualification coefficients are jointly nonzero (F = 8.54;
p < .001). The all-game pre coefficients are also jointly
nonzero (p = .021).

The event profile is therefore not a clean before-after break at qualification.
It is descriptive and cannot support a causal transition interpretation. Later
post bins also include seasons in which a franchise may have lost status, which
further limits a simple dynamic treatment reading.

## 5. Future-dynasty placebo

The one- and two-season cumulative placebos are not statistically distinguishable
from zero under wild-cluster inference. The three-season placebo is
4.30 points (SE 1.41; wild p
= .006; Holm-adjusted p =
0.018). Exact one-, two-, and three-season leads are
jointly nonzero (F = 4.39; p
= .005).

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
