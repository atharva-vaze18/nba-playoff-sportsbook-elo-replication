# Limitations Memo

- The source files do not establish one constant bookmaker, timestamp, or
  collection methodology across 2008--2023.
- The 2008--2020 file is team-row based and does not expose home/away directly;
  home status is inferred from pre-game Elo probabilities.
- Seed difference is unavailable. Rest days and series score are constructed
  from available dates and scores rather than sourced as official covariates.
- Seven manually paired 2023 Golden State games are treated-team observations,
  so they are excluded from the baseline and used for robustness.
- Forecast-loss results show that sportsbook probabilities can have lower
  individual-game Brier score and log loss than Elo even when the sportsbook-Elo
  level gap is positive.
- The paper identifies sportsbook-Elo disagreement, not sportsbook error,
  profitability, or a cause-and-effect reputation claim.
