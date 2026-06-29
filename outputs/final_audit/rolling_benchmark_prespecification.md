# Frozen Rolling-Benchmark Specification

Created before estimating any sportsbook-minus-rolling-model dynasty or
prominence coefficient.

- **Outcome:** home-team game win indicator.
- **Source outcomes:** preserved `nba_elo_neil.csv`; Elo ratings and Elo
  probabilities are not used as predictors.
- **Training window:** expanding window beginning with the 2000 season and ending
  with the season immediately before the prediction season.
- **Update frequency:** coefficients are re-estimated once before each season;
  within-season state variables update after every completed game.
- **Estimator:** unpenalized logistic regression fit by IRLS, maximum 100
  iterations, tolerance `1e-8`.
- **Predictors:** home/neutral status, difference in prior-season regular-season
  win percentage, difference in smoothed current-season-to-date win percentage,
  difference in trailing-ten-game win percentage, and rest-day difference
  clipped to `[-7, 7]`.
- **Scaling:** non-intercept predictors are standardized using training-window
  means and standard deviations separately for each prediction season.
- **Missing-data rules:** a .500 win percentage is used before a team has an
  applicable prior record; current-season win percentage uses one prior win and
  one prior loss as fixed pseudocounts; default rest is three days for a team's
  first recorded game.
- **Season reset:** current-season wins, games, and trailing-ten-game history
  reset before each season; prior-season win percentage is retained.
- **Excluded predictors:** sportsbook odds, dynasty status, prominence measures,
  Elo ratings/probabilities, current-game outcomes, future outcomes, injuries,
  and player information.
- **Evaluation period:** sportsbook games in the canonical 2009–2023 analysis
  sample. Every saved prediction must be generated before its game outcome is
  added to state.
- **Model-selection rule:** no alternative rolling-model specifications will be
  searched and selected according to the resulting dynasty/prominence gap.
