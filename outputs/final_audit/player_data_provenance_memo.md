# Player Data and Player-Adjusted Forecast Provenance Memo

The preserved `brodkey_odds.csv` contains paired game-level fields named
`self_carm.elo_prob` for 2016-2019 and `self_raptor_prob` for 2019-2020. Both
fields are bounded probabilities, match both sides of nearly every covered game,
and sum to one within paired games. Their exact download URL, archive timestamp,
and model-version metadata were not preserved. They are therefore labeled
**archived CARMELO-linked** and **archived RAPTOR-linked forecast fields**, not
newly authenticated snapshots of a specific FiveThirtyEight release.

FiveThirtyEight's published methodology describes its player-based forecasts as
using projected lineups and player ratings and as adjusting for many injuries,
trades, and other player movement. That supports using these fields as a narrow
player-informed benchmark sensitivity. It does not show which information was
available for each historical game, and it does not turn the exercise into a
direct injury-control design.

No separate star-absence exclusion was estimated. The repository does not
contain timestamped pregame injury reports, projected lineups, or a frozen
pregame availability panel. Postgame participation would be an imperfect proxy
and would require discretionary star definitions; constructing it at this stage
would not satisfy the audit's low-discretion requirement. The mechanism remains
only partially tested through the archived player-informed forecast fields.

Methodology source:
https://fivethirtyeight.com/methodology/how-our-nba-predictions-work/
