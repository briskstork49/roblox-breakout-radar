"""Undervisited Radar: rank Roblox games most likely to pass 100k visits in 30 days.

Reads one snapshot JSON from MAKEFUN_INPUT_DIR/<id>.in, writes
{"ranked": [...]} to MAKEFUN_OUTPUT_DIR/<id>.out (defaults /input, /output).
Pure standard library, deterministic, offline.

Model: ridge logistic regression on 30 per-game features (level, robust growth
slopes, spike/stability, quality signals, age, platform drift), fitted on the
12 public practice snapshots. Picks are chosen by expected-score maximisation
over the week-kind breakout-count prior (see B_DIST).

Rebuilt in a sealed make.fun recording from final_fit.py + gen_main.py
(v2.1: 80% logistic / 20% structural-projection ensemble, log(0) guards).
"""
import json
import math
import os
import statistics

MU = [4.712228743890272, 4.624822707388195, 0.17914760628792847, 0.014944928995248213, 0.12352616154429856, 0.0070588884318331544, 0.26104822737990346, 2.1344335155039826, 1.461505376344086, 0.052467210006016916, 13.898709677419369, 3.5727746340272803, 8.06029058782559, 11.931612903225806, -3.3640129388109345, -0.0010429538619858446, 4.54970371674445, 11.931612903225806, 0.6165781745513121, 0.14365591397849461, 0.008378698724612672, 0.007504442352839309, 0.8021005036311073, -0.000499980969388898, 0.12456911540628413, 0.18019056014991428, 0.008101842293818984, 0.4739525166030247, 5.243498091577223, 41.87225806451613]
SD = [1.5461124279882394, 1.5022400151672886, 0.4147385926011858, 0.08596166589102133, 0.20431918363770768, 0.07737444508385062, 0.7080508795594537, 2.733556592538683, 2.9355664567531514, 0.029846974926636672, 7.748135707201991, 1.5817431155028097, 1.3149902098839394, 4.0277599340967605, 1.6219018898674156, 0.01846976959292395, 1.5545259881178264, 4.0277599340967605, 1.7238229459003571, 0.35074049147124814, 0.051370570729151646, 0.0435204720956247, 2.004489813927325, 0.041821276201046594, 0.20347355304519918, 0.41454837699929203, 0.07369368402797356, 0.5280774949767808, 1.6777677862796532, 577.1364681093914]
W = [-6.8935677501547366, 0.7549071719292996, 0.238598821649112, -0.4442526321099995, -0.797945320676654, -0.39748669792854513, 1.3524122005945194, -0.04909810919195696, -1.1620821374717223, 0.26351498442390053, 0.5603824850508728, 0.25364657327124857, -0.3977383627424569, 0.17385485837400372, -0.20017706852102587, 0.653745081825309, 1.1551823611244694, 0.6380899321857246, -0.20017706852102587, -0.3119648043572353, 0.9512934167419308, -0.20426634357841147, 0.3208537207030432, 0.5964369746208049, -0.7274013301012024, -0.5039972425930325, -0.49592442005581266, 1.1304386881544544, -0.22683500727139988, -0.035121654173773116, 0.14312191482120842]
W_RANK = [1.0 / math.log2(i + 2) for i in range(10)]
B_DIST = {
    "quiet": {0: 0.02, 2: 0.25, 3: 0.45, 4: 0.28},
    "normal": {0: 0.02, 4: 0.15, 5: 0.2, 6: 0.25, 7: 0.2, 8: 0.2},
    "viral": {0: 0.01, 11: 0.15, 12: 0.15, 13: 0.15, 14: 0.15, 15: 0.15,
              16: 0.1, 17: 0.08, 18: 0.07},
    "none": {0: 0.95, 2: 0.05},
}
ENSEMBLE_W = 0.2  # v2: 80% logistic rank + 20% structural-projection rank

def log_slope(d):
    if len(d) < 2:
        return 0.0
    ys = [math.log(v + 1) for v in d]
    n = len(d)
    mx = sum(range(n)) / n
    my = sum(ys) / n
    den = sum((i - mx) ** 2 for i in range(n))
    if den == 0:
        return 0.0
    return sum((i - mx) * (y - my) for i, y in enumerate(ys)) / den


def theil_sen(d):
    ys = [math.log(v + 1) for v in d]
    slopes = []
    for i in range(len(ys)):
        for j in range(i + 1, len(ys)):
            slopes.append((ys[j] - ys[i]) / (j - i))
    return statistics.median(slopes) if slopes else 0.0


def features(g, drift):
    d = g["daily_visits"]
    nz = [v for v in d if v > 0]
    l3 = sum(d[-3:]) / 3.0
    l7 = sum(d[-7:]) / 7.0
    sl7 = log_slope(d[-7:])
    slnz = log_slope(nz) if len(nz) >= 3 else 0.0
    sl14 = log_slope(d)
    ts = theil_sen(nz) if len(nz) >= 3 else 0.0
    first7 = sum(d[:7]) / 7.0
    grow7 = math.log(l7 / max(1.0, first7) + 1e-9) if first7 > 0 else 0.0
    spike = max(d) / max(1.0, l3)
    up = 0
    for i in range(len(d) - 1, 0, -1):
        if d[i] >= d[i - 1]:
            up += 1
        else:
            break
    fav = g["favorites"] / max(1, g["visits"])
    sess = g["avg_session_min"]
    need = (100000 - g["visits"]) / 30.0
    first_nz = nz[0] if nz else 0
    prev4 = sum(d[-7:-3]) / 4.0 if len(d) >= 7 else l7
    accel = math.log((l3 + 1) / (prev4 + 1))
    young = 1.0 if g["days_since_release"] <= 5 else 0.0
    cv7 = (statistics.pstdev(d[-7:]) / max(1.0, l7)) if l7 > 0 else 0.0
    last_diff = (d[-1] - d[-2]) if len(d) >= 2 else 0.0
    return [
        math.log(l3 + 1), math.log(l7 + 1),
        sl7, slnz, sl14, ts, grow7, spike, up,
        fav, sess,
        math.log(g["days_since_release"]), math.log(g["visits"] + 1),
        len(nz), math.log(max(l3, 1e-9) / max(1.0, need)), drift,
        math.log(first_nz + 1), len(nz), accel, young,
        slnz * fav * 10, slnz * min(sess, 30) / 30,
        math.log(l3 + 1) * young, ts * young,
        sl14 - drift, sl7 - drift, ts - drift,
        cv7, math.log(max(nz) + 1) if nz else 0.0, last_diff,
    ]


def predict_proba(feat):
    z = W[0]
    for wi, fi, mui, sdi in zip(W[1:], feat, MU, SD):
        z += wi * (fi - mui) / sdi
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def proj_ratio(g):
    d = g["daily_visits"]
    nz = [v for v in d if v > 0]
    if not nz:
        return 0.0
    level = sum(d[-3:]) / 3.0
    r = max(-0.05, min(0.20, theil_sen(nz)))
    total = 0.0
    lvl = level
    rr = r
    for _ in range(30):
        lvl *= (1 + rr)
        total += lvl
        rr *= 0.97
        if rr < 0:
            rr = 0.0
    need = 100000 - g["visits"]
    return math.log(max(total, 1e-9) / max(1.0, need))


def rank_average(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return [r / len(values) for r in ranks]


def kind_from_drift(drift):
    if drift > 0.015:
        return "viral"
    if drift < -0.018:
        return "none"
    if drift < -0.006:
        return "quiet"
    return "normal"


def choose_k(probs, kind):
    b_dist = B_DIST[kind]
    best_k, best_e = 0, b_dist.get(0, 0.0)
    cum = 0.0
    for k in range(1, min(10, len(probs)) + 1):
        cum += probs[k - 1] * W_RANK[k - 1]
        e = 0.0
        for b, pb in b_dist.items():
            if b == 0:
                continue
            m = max(k, min(b, 10))
            den = sum(W_RANK[:m])
            e += pb * cum / den
        if e > best_e:
            best_e, best_k = e, k
    return best_k


def rank_snapshot(snap):
    games = snap["games"]
    est = [log_slope(g["daily_visits"]) for g in games if g["visits"] >= 25000]
    drift = statistics.median(est) if est else 0.0
    elig = [g for g in games if g["visits"] < 25000]
    if not elig:
        return []
    probs = [predict_proba(features(g, drift)) for g in elig]
    if ENSEMBLE_W > 0:
        pr = [proj_ratio(g) for g in elig]
        rp = rank_average(probs)
        rr = rank_average(pr)
        comb = [(1 - ENSEMBLE_W) * a + ENSEMBLE_W * b for a, b in zip(rp, rr)]
    else:
        comb = probs
    order = sorted(range(len(elig)), key=lambda i: (-comb[i], elig[i]["id"]))
    sorted_probs = [probs[i] for i in order]
    kind = kind_from_drift(drift)
    k = choose_k(sorted_probs, kind)
    return [elig[i]["id"] for i in order[:k]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if not os.path.isdir(in_dir):
        in_dir = "input" if os.path.isdir("input") else in_dir
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    for name in names:
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            snap = json.load(fh)
        ranked = rank_snapshot(snap)
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}))
    if not names:
        # stdin/stdout fallback for local debugging
        snap = json.load(__import__("sys").stdin)
        print(json.dumps({"ranked": rank_snapshot(snap)}))


if __name__ == "__main__":
    main()
