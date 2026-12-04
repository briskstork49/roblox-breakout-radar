# Undervisited Radar

[![make.fun](https://img.shields.io/badge/make.fun-bounty-blue)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Referral](https://img.shields.io/badge/referral-84pdv2nv-green)](https://make.fun/r/84pdv2nv)

Offline ranker for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
($500 prize pool). Reads one Roblox game snapshot and writes a ranked shortlist
of the under-25,000-visit games most likely to pass 100,000 visits within 30 days.

## Run

```sh
python3 main.py   # reads $MAKEFUN_INPUT_DIR/<id>.in, writes $MAKEFUN_OUTPUT_DIR/<id>.out
```

Pure Python 3 standard library, no network, deterministic. ~0.07 s per snapshot
(2 s cap), ~16 MB memory (1024 MB cap).

## Model

- **Ridge logistic regression** (30 features) fitted on the kit's 12 public
  practice snapshots: recent level (last-3/last-7 day means), robust growth
  slopes (OLS + Theil-Sen on log daily visits, nonzero days only), spike and
  stability measures, favorites rate, session length, age, level-vs-required
  daily visits, and the platform drift estimated from established games.
- **Structural projection ensemble (20%)**: Theil-Sen growth capped at 20%/day
  with decay, projecting 30 days of visits vs the 100k gap.
- **List length by expected score**: week kind is inferred from platform drift
  (viral / normal / quiet / no-breakout), and the number of picks maximises the
  expected NDCG-style score under that kind's breakout-count prior — so
  no-breakout weeks output an empty list instead of guessing.

## Practice results (official checker, bar 0.4)

| case | score | case | score |
|------|-------|------|-------|
| ex1  | 1.000 | p07  | 0.643 |
| p01  | 0.235 | p08  | 1.000 |
| p02  | 0.433 | p09  | 0.707 |
| p03  | 0.765 | p10  | 1.000 |
| p04  | 0.624 | p11  | 1.000 |
| p05  | 0.553 | p12  | 1.000 |
| p06  | 0.515 |      |       |

12 of 13 public examples pass (92/100 dev points). Leave-one-snapshot-out
cross-validation of the same configuration: mean score 0.699, 11/12 practice
snapshots pass at bar 0.4.

## License

MIT
