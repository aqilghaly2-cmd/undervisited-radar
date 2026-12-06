#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot of game records from /input/<id>.in and writes a ranked
shortlist of at most 10 game ids (games under 25,000 visits) to
/output/<id>.out: the games judged most likely to reach 100,000 visits
within 30 days of the snapshot.

Method (fitted offline on the 12 public practice snapshots, whose outcomes
the kit publishes; all weights are constants below):

1.  For every eligible game, a ridge regression predicts the logarithm of
    its next-30-days visit gain from seven features of its snapshot record:
    its recent daily level, the growth slope of its active window (the days
    since its daily visits first became non-zero), the slope of the last
    seven active days, its recent momentum, its favorites share, its average
    session length and its level relative to the visits it still needs.
2.  The regression residual spread turns the predicted gain into a breakout
    probability: P(gain >= 100,000 - visits) under a normal model on the
    log-gain scale.
3.  A week-level model predicts how many breakouts the snapshot's week
    holds from the platform-wide drift of daily visits (all games and the
    established games separately) and the count of strongly growing games;
    every game's log-gain prediction is then shifted by one common offset
    so the probabilities sum to that count. This is what lets the program
    answer with an empty list in a week where nothing is going to break
    out, and with a full list of ten in a viral week.
4.  The list length (0 to 10) is the one with the highest expected contest
    score: the expected numerator uses the pick probabilities and the
    rank weights 1/log2(i+1), and the expected denominator uses the
    Poisson-binomial distribution of the total breakout count.

The program is deterministic: no randomness, no clock, no network.
"""

import json
import math
import os

# --- fitted constants (ridge regression on the 12 practice snapshots) ---
FEAT_MU = [4.712228743890272, 0.020753974476536787, 0.028437456741998216,
           0.016143790714172795, 0.052467210006016916, 13.898709677419369,
           -2.6445964999207856]
FEAT_SD = [1.5461124289882395, 0.08976315180073183, 0.1270682077588637,
           0.45277265483493195, 0.02984697592663667, 7.748135708201991,
           0.9480515130421536]
GAIN_COEF = [8.012736377199833, 1.9799437416569787, 1.0190521871547151,
             -1.1799077279951933, 0.5805134651284128, 0.08030986690174406,
             0.050373346600248926, -0.5601559167096264]
SIGMA = 0.7444298473221904
# week model: expected breakouts ~ CCOEF . [1, drift7, edrift7, strong]
CCOEF = [-3.9163618742487096, -0.04517294280053204, -1.02300189275817,
         0.4185825204168904]

RANK_W = [1.0 / math.log2(i + 2) for i in range(10)]
IDEAL = []
_acc = 0.0
for _w in RANK_W:
    _acc += _w
    IDEAL.append(_acc)


def _clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def _slope(series):
    """Least-squares slope of log(x + 1) over the series."""
    m = len(series)
    if m < 2:
        return 0.0
    ys = [math.log(x + 1.0) for x in series]
    mx = (m - 1) / 2.0
    my = sum(ys) / m
    num = 0.0
    den = 0.0
    for i, y in enumerate(ys):
        num += (i - mx) * (y - my)
        den += (i - mx) * (i - mx)
    return num / den if den > 0 else 0.0


def _phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def game_features(g):
    """Return (feature vector, need, L3, tr) for one game record."""
    dv = g["daily_visits"]
    n = len(dv)
    first = n
    for i, x in enumerate(dv):
        if x > 0:
            first = i
            break
    act = dv[first:]
    a = len(act)
    if n >= 3:
        l3 = sum(dv[-3:]) / 3.0
    else:
        l3 = sum(dv) / max(n, 1)
    tr = _clip(_slope(act), -0.1, 0.8)
    trr = _clip(_slope(act[-7:]) if a >= 3 else tr, -0.1, 0.8)
    if a >= 6:
        mom = _clip(math.log((sum(act[-3:]) / 3.0 + 1.0) /
                             (sum(act[-6:-3]) / 3.0 + 1.0)), -1.5, 1.5)
    else:
        mom = 0.0
    v = g["visits"]
    need = 100000 - v
    fav = g["favorites"] / max(v, 1)
    sess = g["avg_session_min"]
    lr = math.log(l3 * 30.0 / max(need, 1) + 0.02)
    feats = [math.log(l3 + 1.0), tr, trr, mom, fav, sess, lr]
    return feats, need, l3, tr


def forecast(snapshot):
    games = snapshot["games"]
    if not games:
        return []
    n_days = len(games[0]["daily_visits"])
    half = max(1, n_days // 2)

    def drift(subset):
        if not subset:
            return None
        first_half = 0.0
        second_half = 0.0
        for g in subset:
            dv = g["daily_visits"]
            first_half += sum(dv[:half])
            second_half += sum(dv[half:])
        if first_half <= 0:
            return None
        return second_half / first_half

    drift7 = drift(games)
    if drift7 is None:
        drift7 = 1.0
    established = [g for g in games if g["visits"] >= 25000]
    edrift7 = drift(established)
    if edrift7 is None:
        edrift7 = drift7

    rows = []  # (id, mu_log_gain, need)
    strong = 0
    for g in games:
        if g["visits"] >= 25000:
            continue
        feats, need, l3, tr = game_features(g)
        if tr > 0.1 and l3 > 150:
            strong += 1
        z = [(feats[i] - FEAT_MU[i]) / FEAT_SD[i] for i in range(7)]
        mu_log = GAIN_COEF[0] + sum(GAIN_COEF[i + 1] * z[i] for i in range(7))
        rows.append((str(g["id"]), mu_log, need))
    if not rows:
        return []

    def prob(mu_log, need, delta):
        return 1.0 - _phi((math.log(need + 5.0) - (mu_log + delta)) / SIGMA)

    raw_sum = sum(prob(mu, need, 0.0) for _, mu, need in rows)
    target = CCOEF[0] + CCOEF[1] * drift7 + CCOEF[2] * edrift7 + CCOEF[3] * strong
    target = max(0.0, target, 0.5 * raw_sum)

    def total(delta):
        return sum(prob(mu, need, delta) for _, mu, need in rows)

    lo, hi = -3.0, 3.0
    if total(hi) < target:
        delta = hi
    elif total(lo) > target:
        delta = lo
    else:
        for _ in range(50):
            mid = (lo + hi) / 2.0
            if total(mid) < target:
                lo = mid
            else:
                hi = mid
        delta = (lo + hi) / 2.0

    probs = [(prob(mu, need, delta), gid) for gid, mu, need in rows]
    probs.sort(key=lambda t: (-t[0], t[1]))
    sorted_p = [p for p, _ in probs]

    # Poisson-binomial distribution of the total breakout count (cap 40).
    dist = [0.0] * 41
    dist[0] = 1.0
    for p in sorted_p:
        nd = [0.0] * 41
        for t in range(41):
            nd[t] += dist[t] * (1.0 - p)
            if t > 0:
                nd[t] += dist[t - 1] * p
        dist = nd

    best_m, best_e = 0, dist[0]
    for m in range(1, min(10, len(sorted_p)) + 1):
        num = sum(sorted_p[i] * RANK_W[i] for i in range(m))
        e_ideal = 0.0
        for t in range(41):
            e_ideal += dist[t] * IDEAL[max(m, min(t, 10)) - 1]
        e = num / e_ideal if e_ideal > 0 else 0.0
        if e > best_e:
            best_e, best_m = e, m
    return [gid for _, gid in probs[:best_m]]


def main():
    in_dir = "/input"
    out_dir = "/output"
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        picks = forecast(snapshot)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}) + "\n")


if __name__ == "__main__":
    main()
