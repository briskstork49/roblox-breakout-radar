# Undervisited Radar: Rank the Next Roblox Breakout

A forecaster that reads one snapshot of Roblox games and ranks the
under-25,000-visit games most likely to pass 100,000 visits within the
next 30 days. Pure Python 3 standard library, offline, deterministic.

## How it works

**Features (30 per game).** The 14-day visit history is summarized as
log levels (last 3 / 7 / all days, last day, previous day), an OLS slope
and a Theil–Sen robust slope of log daily visits over non-zero days,
a spike ratio, last-day vs last-7 level, recent-vs-first-half growth,
trailing rising-day run and rising-day share. Staying power comes from
the favorites rate, log favorites and session length; age, log total
visits, the level-to-required-daily ratio (how far the current pace is
from the pace needed to reach 100k in 30 days) and the projected log
growth complete the game-level picture. One snapshot-level feature,
the **platform drift** — the median OLS log-slope of the mature games
(visits ≥ 25,000) — tells what kind of week this is.

**Model.** A ridge logistic regression (λ = 0.3, fitted on the 12
public practice snapshots) turns the standardized features into a
breakout probability. A structural projection ranks the same games by
projected total visits 30 days out: Theil–Sen daily growth capped at
+20%/day, with a 0.97 daily decay on the level. The final order is the
80/20 average of the logistic rank and the projection rank.

**Week type and list length.** The platform drift classifies the week:
below −0.017 the week is one where nothing breaks out (empty list);
below −0.0015 it is quiet (list 2); below +0.012 it is normal (list 6);
at or above +0.012 it is viral (list 10). The thresholds sit in wide
gaps between the four week kinds on the practice snapshots.

**Safety.** Every log is log1p (zero counts are safe), every ratio
guards its denominator, short histories (the brief's example has 7
days) and all-zero games are handled, and the output is always at
most 10 eligible ids.

## Verification (official checker, all 13 public examples)

| case | week | score | bar 0.4 | result |
|------|------|-------|---------|--------|
| ex1  | —    | 1.000 | 1.0     | pass   |
| p01  | quiet| 0.000 | 0.4     | fail   |
| p02  | quiet| 1.000 | 0.4     | pass   |
| p03  | quiet| 0.765 | 0.4     | pass   |
| p04  | normal| 0.562| 0.4     | pass   |
| p05  | normal| 0.454| 0.4     | pass   |
| p06  | normal| 0.665| 0.4     | pass   |
| p07  | viral| 0.795 | 0.4     | pass   |
| p08  | viral| 0.936 | 0.4     | pass   |
| p09  | viral| 0.848 | 0.4     | pass   |
| p10  | none | 1.000 | 0.4     | pass   |
| p11  | none | 1.000 | 0.4     | pass   |
| p12  | none | 1.000 | 0.4     | pass   |

**12/13 cases, 92/100 points.** p01 fails: one of its two breakouts
is a 3-day-old game whose rise only starts in the last three days
(ranked 47th), and the other sits 3rd in a quiet week that lists 2 —
both are at the edge of what the snapshot can show.

Determinism: the same input run twice produces byte-identical output.
Runtime is far under the 2-second cap per case (largest practice
snapshot runs in well under 0.2 s on this machine).
