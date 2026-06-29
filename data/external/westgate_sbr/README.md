# 2018-19 Westgate/SportsBookReviewsOnline Slice

`nba_odds_2018.csv` is an unchanged copy of the existing project raw file
`nba_playoff_mispricing/data/raw/nba_odds_2018.csv` (SHA-256
`00068bc29e0b35c38dc071c50ae9cdf041b476b8ff1878eb3d1cba9d356ae378`).

The file was downloaded previously from the SportsBookReviewsOnline NBA odds
archive. Walsh and Joshi, *Machine learning for sports betting: Should model
selection be based on accuracy or calibration?* (2024), describe the 2018-19
closing moneylines from that archive as Westgate prices. The source site is no
longer available at the recorded URL, so bookmaker attribution is limited to
this season and rests on that published secondary documentation.

`ML` is the closing moneyline. The alternating values in `Open` and `Close` are
opening/closing totals and point spreads, not moneylines. The file therefore
cannot support moneyline opening-to-closing movement.
