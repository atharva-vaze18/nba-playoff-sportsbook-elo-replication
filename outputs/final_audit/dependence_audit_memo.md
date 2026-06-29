# Two-Team-Per-Game Dependence Audit

The canonical analysis contains 36,104 team-perspective rows and
18,052 unique games. Every game has exactly two rows, two distinct
franchises, no duplicate franchise perspective, complementary outcomes, and one shared
series identifier. All 18,052 games are complete; no exclusion
is required.

Maximum absolute deviations are 3.331e-16
for the no-vig sportsbook probability sum, 1.110e-15
for the Paine-Elo probability sum, and 1.208e-13
percentage points for the paired gap sum. The two observations from a game are therefore
exact complements to floating-point precision. Their dependence is handled below by
game clustering and by analytic two-way team-season/game clustering.
