# Undervisited Radar

[![make.fun](https://img.shields.io/badge/make.fun-bounty-blue)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Referral](https://img.shields.io/badge/referral-84pdv2nv-green)](https://make.fun/r/84pdv2nv)

Offline ranker for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
($500 prize pool). It reads one snapshot of Roblox games and writes a ranked
shortlist of the games under 25,000 total visits most likely to pass 100,000
visits within the next 30 days.

## Run

```sh
python3 main.py   # $MAKEFUN_INPUT_DIR/<id>.in -> $MAKEFUN_OUTPUT_DIR/<id>.out
```

Pure Python 3 standard library, no network, deterministic: the same snapshot
always produces byte-identical output. About 0.03 s per snapshot (cap: 2 s),
~13 MB memory (cap: 1024 MB).

## How it picks

- **Ridge logistic regression, 30 features**, fitted on the kit's 12 public
  practice snapshots: recent level (means of the last 3 / last 7 days), robust
  growth slopes (OLS and Theil-Sen on log daily visits over nonzero days only),
  spike and stability measures, favorites rate, session length, game age,
  level versus the daily visits still needed to reach 100k, and the platform
  drift estimated from the established (25k+) games in the same snapshot.
- **Structural projection, 20% weight**: a Theil-Sen growth rate capped at
  20% per day with decay, projecting 30 days of visits against the 100k gap.
  The two signals are combined by rank average.
- **How many to list**: the week kind is inferred from platform drift
  (viral / normal / quiet / no-breakout), and the list length is chosen to
  maximise the expected NDCG-style score under that kind's breakout-count
  prior. Quiet/no-breakout weeks therefore output a short list or an empty
  list instead of guessing.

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

12 of the 13 public examples pass (92/100 dev points; only p01 misses the 0.4
bar). Leave-one-snapshot-out cross-validation of the same configuration:
mean score 0.699, 11/12 practice snapshots pass at bar 0.4.

## License

MIT
