#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot from /input/<id>.in and writes {"ranked": [...]} to
/output/<id>.out. Pure standard library, offline, deterministic.

Model (fitted by hand on the 12 public practice snapshots):
  * 30 per-game features describing the 14-day visit history, staying
    power (favorites rate, session length), age and distance to the
    100k target, plus one snapshot-level feature: the platform drift,
    the median log-slope of daily visits over the mature games
    (visits >= 25,000).
  * Ridge logistic regression on those features gives a breakout
    probability for every eligible game (visits < 25,000).
  * A structural projection ranks the same games by projected total
    visits 30 days out: Theil-Sen daily growth, capped at +20%/day,
    with a 0.97 daily decay applied to the level.
  * Final order is the 80/20 average of the two ranks.
  * The platform drift also classifies the week (none / quiet /
    normal / viral) and sets the list length: a week where nothing
    breaks out gets an empty list; quiet weeks list 2, normal weeks
    6, viral weeks 10.

Every log uses log1p so a zero count is safe, and every ratio guards
its denominator, so short histories and all-zero games cannot crash
the run.
"""

import json
import math
import os
import statistics
import sys

# ---------------------------------------------------------------- constants
ELIGIBLE_MAX = 25000
TARGET = 100000
HORIZON_DAYS = 30
GROWTH_CAP = 0.20
DECAY = 0.97

# Week classification on the platform drift (median mature-game log slope).
DRIFT_NONE = -0.017    # below this: a week where nothing breaks out
DRIFT_QUIET = -0.0015  # below this: quiet week
DRIFT_VIRAL = 0.012    # at or above this: viral week

# List length per week type.
K_BY_WEEK = {"quiet": 2, "normal": 6, "viral": 10, "none": 0}

# Ridge logistic weights, fitted on the 12 practice snapshots
# (lambda 0.3, features standardized with MU/SD below).
INTERCEPT = -7.0697
WEIGHTS = [
    1.836, 0.355, -0.4613, 0.6476, -1.7947, -1.3869, 1.0977, -0.6371,
    -0.7731, -0.2174, 0.2057, -0.0453, 0.1977, -0.1116, 2.1099, 0.2633,
    -1.9091, -1.6781, -0.3657, -0.1402, 1.0977, 0.3979, 0.1003, 1.801,
    0.812, -1.1783, 0.1357, -1.3869, 1.0977, 0.9422,
]
MU = [
    4.7122, 4.6248, 4.4454, 4.7275, 4.5727, 0.016, 0.0081, 2.8826,
    1.3694, 2.0746, 1.8571, 0.7488, 0.4095, 0.0525, 4.969, 13.8987,
    3.5728, 8.0603, 0.0856, 0.0999, 0.243, 0.3225, 0.8523, 5.791,
    0.1027, 0.4675, 0.0615, 0.1599, 0.081, -0.0011,
]
SD = [
    1.5461, 1.5022, 1.4295, 1.571, 1.6761, 0.1002, 0.093, 2.5648,
    1.1923, 3.8914, 2.5104, 1.102, 0.1732, 0.0298, 1.4145, 7.7481,
    1.5817, 1.315, 0.1271, 0.1673, 2.79, 0.2713, 0.2877, 1.5738,
    0.596, 0.2865, 0.0638, 1.0018, 0.93, 0.0185,
]

# ------------------------------------------------------------------ helpers
def log1p_safe(value):
    return math.log1p(value) if value > 0 else 0.0


def ols_slope(xs, ys):
    """Ordinary least squares slope of ys on xs (0 when degenerate)."""
    n = len(xs)
    if n < 2:
        return 0.0
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    denom = sum((x - mean_x) ** 2 for x in xs)
    if denom <= 0:
        return 0.0
    return sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / denom


def theil_sen_slope(xs, ys):
    """Median pairwise slope; robust to one-day spikes. 0 when degenerate."""
    n = len(xs)
    if n < 2:
        return 0.0
    slopes = []
    for i in range(n):
        for j in range(i + 1, n):
            if xs[j] != xs[i]:
                slopes.append((ys[j] - ys[i]) / (xs[j] - xs[i]))
    if not slopes:
        return 0.0
    return statistics.median(slopes)


def nonzero_log_points(daily):
    """(day index, log1p visits) for days with at least one visit."""
    xs, ys = [], []
    for i, value in enumerate(daily):
        if value > 0:
            xs.append(i)
            ys.append(math.log1p(value))
    return xs, ys


# ---------------------------------------------------------------- features
def platform_drift(games):
    """Median OLS log-slope of the mature games' daily visits.

    Mature games (>= 25,000 visits) show the platform's own drift:
    viral weeks drift up, quiet weeks drift down, and weeks where
    nothing breaks out drift down hardest.
    """
    slopes = []
    for game in games:
        if game["visits"] < ELIGIBLE_MAX:
            continue
        xs, ys = nonzero_log_points(game["daily_visits"])
        if len(xs) >= 3:
            slopes.append(ols_slope(xs, ys))
    if not slopes:
        return 0.0
    return statistics.median(slopes)


def describe_game(game, drift):
    """The 30 features, in the exact order the weights expect.

    0  log level, last 3 days        15 session length (minutes)
    1  log level, last 7 days        16 log age (days since release)
    2  log level, all days           17 log total visits
    3  log last day                  18 last-7 level / required daily
    4  log previous day              19 last-3 level / required daily
    5  OLS slope of log daily        20 Theil-Sen slope * 30 days
    6  Theil-Sen slope of log daily  21 spread (std) of log daily
    7  spike ratio (max / mean)      22 share of days with visits
    8  last day / last-7 level       23 log sum of last 3 days
    9  last-3 level / first-half mean 24 log last day - log last-7 level
    10 second-half / first-half mean 25 newness 1 / (1 + age / 30)
    11 trailing run of rising days   26 visits / 100,000 target
    12 share of rising days          27 OLS slope * 10
    13 favorites / visits            28 Theil-Sen slope * 10
    14 log favorites                 29 platform drift (snapshot level)
    """
    daily = [max(0, int(v)) for v in game["daily_visits"]]
    n = len(daily)
    visits = max(0, int(game["visits"]))
    favorites = max(0, int(game.get("favorites", 0)))
    session = float(game.get("avg_session_min", 0.0))
    age = max(1, int(game.get("days_since_release", 1)))

    xs, ys = nonzero_log_points(daily)
    slope_ols = ols_slope(xs, ys)
    slope_ts = theil_sen_slope(xs, ys)

    def tail_mean(k):
        tail = daily[-k:] if k <= n else daily
        return sum(tail) / len(tail) if tail else 0.0

    level3 = tail_mean(3)
    level7 = tail_mean(7)
    level_all = sum(daily) / n if n else 0.0
    last_day = daily[-1] if n else 0
    prev_day = daily[-2] if n >= 2 else 0
    mean_all = level_all if level_all > 0 else 1.0
    spike = max(daily) / mean_all if daily else 1.0

    half = n // 2
    first_mean = sum(daily[:half]) / half if half else 0.0
    second_mean = sum(daily[half:]) / (n - half) if n - half else 0.0
    growth_recent = level3 / first_mean if first_mean > 0 else 1.0
    growth_half = second_mean / first_mean if first_mean > 0 else 1.0

    rising_run = 0
    for i in range(n - 1, 0, -1):
        if daily[i] > daily[i - 1]:
            rising_run += 1
        else:
            break
    rising_days = sum(1 for i in range(1, n) if daily[i] > daily[i - 1])
    rising_share = rising_days / (n - 1) if n > 1 else 0.0

    needed_daily = max((TARGET - visits) / float(HORIZON_DAYS), 1.0)
    spread = 0.0
    if len(ys) >= 2:
        mean_log = sum(ys) / len(ys)
        spread = math.sqrt(sum((v - mean_log) ** 2 for v in ys) / len(ys))
    nonzero_share = len(xs) / n if n else 0.0

    return [
        log1p_safe(level3),
        log1p_safe(level7),
        log1p_safe(level_all),
        log1p_safe(last_day),
        log1p_safe(prev_day),
        slope_ols,
        slope_ts,
        spike,
        last_day / level7 if level7 > 0 else 1.0,
        growth_recent,
        growth_half,
        float(rising_run),
        rising_share,
        favorites / visits if visits > 0 else 0.0,
        log1p_safe(favorites),
        session,
        math.log(age),
        log1p_safe(visits),
        level7 / needed_daily,
        level3 / needed_daily,
        slope_ts * HORIZON_DAYS,
        spread,
        nonzero_share,
        log1p_safe(sum(daily[-3:])),
        log1p_safe(last_day) - log1p_safe(level7),
        1.0 / (1.0 + age / 30.0),
        visits / float(TARGET),
        slope_ols * 10.0,
        slope_ts * 10.0,
        drift,
    ]


def breakout_probability(features):
    """Ridge logistic probability from the standardized features."""
    total = INTERCEPT
    for weight, value, mean, scale in zip(WEIGHTS, features, MU, SD):
        total += weight * (value - mean) / scale
    total = max(-30.0, min(30.0, total))
    return 1.0 / (1.0 + math.exp(-total))


def projected_total(game):
    """Visits 30 days out under capped, decaying Theil-Sen growth."""
    daily = [max(0, int(v)) for v in game["daily_visits"]]
    xs, ys = nonzero_log_points(daily)
    growth = min(theil_sen_slope(xs, ys), GROWTH_CAP)
    tail = daily[-7:] if len(daily) >= 7 else daily
    level = sum(tail) / len(tail) if tail else 0.0
    total = float(game["visits"])
    today = level
    for _ in range(HORIZON_DAYS):
        today = today * (1.0 + growth) * DECAY
        total += today
    return total


def week_kind(drift):
    if drift < DRIFT_NONE:
        return "none"
    if drift < DRIFT_QUIET:
        return "quiet"
    if drift < DRIFT_VIRAL:
        return "normal"
    return "viral"


def rank_snapshot(snapshot):
    games = snapshot["games"]
    drift = platform_drift(games)
    scored = []
    for game in games:
        if game["visits"] >= ELIGIBLE_MAX:
            continue
        prob = breakout_probability(describe_game(game, drift))
        projection = projected_total(game)
        scored.append((game["id"], prob, projection))
    by_prob = sorted(scored, key=lambda item: -item[1])
    by_proj = sorted(scored, key=lambda item: -item[2])
    rank_prob = {gid: i + 1 for i, (gid, _, _) in enumerate(by_prob)}
    rank_proj = {gid: i + 1 for i, (gid, _, _) in enumerate(by_proj)}
    blended = sorted(
        scored,
        key=lambda item: 0.8 * rank_prob[item[0]] + 0.2 * rank_proj[item[0]],
    )
    limit = K_BY_WEEK[week_kind(drift)]
    return [gid for gid, _, _ in blended[:limit]]


def main():
    in_dir = "/input"
    out_dir = "/output"
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(name for name in os.listdir(in_dir) if name.endswith(".in"))
    for name in names:
        case_id = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as handle:
            snapshot = json.load(handle)
        ranked = rank_snapshot(snapshot)
        out_path = os.path.join(out_dir, case_id + ".out")
        with open(out_path, "w", encoding="utf-8") as handle:
            json.dump({"ranked": ranked}, handle)
            handle.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
