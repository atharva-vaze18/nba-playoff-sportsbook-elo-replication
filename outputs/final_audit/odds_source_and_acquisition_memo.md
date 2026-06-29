# Odds Source and Acquisition Memo

The current files contain paired closing moneylines but no timestamps and no
consistent bookmaker identifier across 2009-2023. The `Open` and `Close` columns
in the raw annual SBR files are totals and point spreads: within each visitor/
home pair one row carries a game total near 200 while the other carries a spread
near zero. They are not opening and closing moneylines. Public betting shares,
ticket counts, money percentages, and line-movement fields are absent.

The 2018-19 raw archive is usable as a narrowly defined Westgate closing-line
replication because published secondary documentation identifies that season's
SBR moneylines as Westgate prices. It is not an independent second source: its
prices match the Brodkey construction and it covers one season. A franchise-FE
main effect is not identified in a single season; only within-franchise
playoff interactions are estimated, with 30 franchise clusters and an explicit
small-cluster warning.

No free, inspectable, named-book historical moneyline source with meaningful
2009-2023 overlap was found. The credible alternatives identified in the source
evaluation table require paid or institutional access, and no purchase or
restricted-access claim was made. Consequently opening-to-closing moneyline and
public-betting-share mechanisms remain untested.
