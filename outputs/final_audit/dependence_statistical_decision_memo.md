# Statistical Decision Memo

The preferred panel inference is analytic two-way clustering by team-season and game. It directly allows dependence within both dimensions; the covariance uses the standard inclusion-exclusion construction. The existing wild bootstrap is one-way only, so no multiway wild-bootstrap validity claim is made. One-way team-season and game wild results are retained as sensitivities.

- **Binary dynasty x playoff: Stable.** Estimate 9.03, two-way SE 2.02, 95% CI [5.06, 12.99], p < .001.
- **Dynasty effect in playoffs, franchise-FE model: Stable.** Estimate 7.46, two-way SE 1.76, 95% CI [4.01, 10.92], p < .001.
- **Success index x playoff: Stable.** Estimate 2.87, two-way SE 0.53, 95% CI [1.84, 3.91], p < .001.
- **Binary x playoff with success index: Moderately weakened.** Estimate 4.50, two-way SE 2.25, 95% CI [0.08, 8.91], p = .046. The same game-level binary term is less precise with 15 season clusters.
- **Future qualification within three years: Stable.** Estimate 4.07, two-way SE 1.54, 95% CI [1.05, 7.10], p = .009.

The one-row-per-game relative-dynasty interaction is 8.58 points and the relative-success interaction is 2.75 points. Season-clustered standard errors are 2.50 and 0.44, respectively; HC1 values are also reported as the minimum robust specification. These game-oriented coefficients are not expected to reproduce the team-row level exactly because they identify the gap associated with an oriented team's status relative to its opponent. Directional consistency is the relevant check.

The principal association survives corrected dependence handling: two-way confidence intervals remain economically informative and the game-level interactions retain the same direction. The continuous index was developed during the extension after transition and placebo results were inspected. Its equal weights were fixed before estimating the prominence regressions, but the exercise is exploratory rather than confirmatory.
