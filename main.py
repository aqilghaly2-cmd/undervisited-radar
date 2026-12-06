#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

For every snapshot file in /input this program writes a shortlist of at
most ten game ids to /output: the games that start the snapshot under
25,000 total visits and are judged most likely to reach 100,000 visits
within the thirty days that follow it.

How the judgement is made (every weight below was fitted on the twelve
public practice snapshots whose thirty-day outcomes the kit publishes):

*   A ridge regression predicts each eligible game's thirty-day visit
    gain, on a log scale, from seven features of its record: its recent
    daily level, the growth slope across its active window (the days
    since its daily visits first became non-zero), the slope of its last
    seven active days, its recent momentum, the share of its visits that
    became favorites, its average session length, and its recent level
    measured against the visits it still needs.
*   The regression's residual spread turns each predicted gain into a
    breakout probability under a normal model on the log scale.
*   A week-level model, driven by the platform-wide drift of daily
    visits and the number of strongly growing games, predicts how many
    breakouts the week holds. One offset shared by all games then shifts
    the predicted gains until the probabilities add up to that count, so
    a dead week yields an empty shortlist and a viral week a full one.
*   The shortlist length, from zero to ten, is the length whose expected
    contest score is highest, with the denominator's expectation taken
    over the Poisson-binomial distribution of the total breakout count.

The program is deterministic: no randomness, no clock, no network.
"""

import json
import math
import os

# --- constants fitted on the twelve practice snapshots ---
FEAT_MU = [4.712228743890272, 0.020753974476536784, 0.028437456741998216,
           0.016143790714172795, 0.052467210006016916, 13.898709677419369,
           -2.6445964999207856]
FEAT_SD = [1.5461124289882395, 0.08976315180073183, 0.1270682077588637,
           0.45277265483493195, 0.02984697592663667, 7.748135708201991,
           0.9480515130421536]
GAIN_COEF = [8.012736377199833, 1.9799437416569787, 1.0190521871547165,
             -1.1799077279951948, 0.5805134651284134, 0.0803098669017441,
             0.05037334660024889, -0.5601559167096263]
SIGMA = 0.7444298473221904
# week model: expected breakouts ~ WEEK_COEF . [1, drift, est. drift, strong]
WEEK_COEF = [-3.1884841058594384, -0.5529519573953208, -1.1345265067506676,
             0.4207636236059152]

RANK_W = [1.0 / math.log2(i + 2) for i in range(10)]
IDEAL = []
_running = 0.0
for _w in RANK_W:
    _running += _w
    IDEAL.append(_running)


def _clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def _log_slope(series):
    """Least-squares slope of log(x + 1) across the series."""
    m = len(series)
    if m < 2:
        return 0.0
    centre = (m - 1) / 2.0
    ys = [math.log(x + 1.0) for x in series]
    y_mean = sum(ys) / m
    num = 0.0
    den = 0.0
    for i, y in enumerate(ys):
        num += (i - centre) * (y - y_mean)
        den += (i - centre) * (i - centre)
    return num / den if den > 0 else 0.0


def _norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def describe_game(g):
    """Model features and bookkeeping for one game record.

    Returns (features, visits_still_needed, recent_level, active_slope).
    """
    dv = g["daily_visits"]
    n = len(dv)
    start = n
    for i, x in enumerate(dv):
        if x > 0:
            start = i
            break
    active = dv[start:]
    a = len(active)
    recent = sum(dv[-3:]) / 3.0 if n >= 3 else sum(dv) / max(n, 1)
    slope = _clamp(_log_slope(active), -0.1, 0.8)
    if a >= 3:
        slope_recent = _clamp(_log_slope(active[-7:]), -0.1, 0.8)
    else:
        slope_recent = slope
    if a >= 6:
        momentum = _clamp(
            math.log((sum(active[-3:]) / 3.0 + 1.0) /
                     (sum(active[-6:-3]) / 3.0 + 1.0)), -1.5, 1.5)
    else:
        momentum = 0.0
    visits = g["visits"]
    need = 100000 - visits
    features = [
        math.log(recent + 1.0),
        slope,
        slope_recent,
        momentum,
        g["favorites"] / max(visits, 1),
        float(g["avg_session_min"]),
        math.log(recent * 30.0 / max(need, 1) + 0.02),
    ]
    return features, need, recent, slope


def platform_drift(games, n_days):
    """Ratio of second-half to first-half daily visits, or None."""
    half = max(1, n_days // 2)
    head = 0.0
    tail = 0.0
    for g in games:
        dv = g["daily_visits"]
        head += sum(dv[:half])
        tail += sum(dv[half:])
    if head <= 0:
        return None
    return tail / head


def shortlist(snapshot):
    games = snapshot["games"]
    if not games:
        return []
    n_days = len(games[0]["daily_visits"])
    drift = platform_drift(games, n_days)
    if drift is None:
        drift = 1.0
    established = [g for g in games if g["visits"] >= 25000]
    est_drift = platform_drift(established, n_days)
    if est_drift is None:
        est_drift = drift

    # One row per eligible game: (id, predicted log gain, visits needed).
    rows = []
    strong = 0
    for g in games:
        if g["visits"] >= 25000:
            continue
        features, need, recent, slope = describe_game(g)
        if slope > 0.1 and recent > 150:
            strong += 1
        mu = GAIN_COEF[0]
        for i in range(7):
            mu += GAIN_COEF[i + 1] * (features[i] - FEAT_MU[i]) / FEAT_SD[i]
        rows.append((str(g["id"]), mu, need))
    if not rows:
        return []

    # Precompute each game's log-need once: the calibration below asks
    # for the probability sum at dozens of offsets, and recomputing the
    # logarithm on every pass would waste most of the run's budget.
    log_needs = [math.log(need + 5.0) for _, _, need in rows]

    def breakout_prob(mu, log_need, offset):
        return 1.0 - _norm_cdf((log_need - (mu + offset)) / SIGMA)

    def prob_sum(offset):
        return sum(breakout_prob(mu, ln, offset)
                   for (_, mu, _), ln in zip(rows, log_needs))

    uncalibrated = prob_sum(0.0)
    week_pred = (WEEK_COEF[0] + WEEK_COEF[1] * drift +
                 WEEK_COEF[2] * est_drift + WEEK_COEF[3] * strong)
    target = max(0.0, week_pred, 0.5 * uncalibrated)

    # One shared offset moves the probabilities onto the week's count.
    lo, hi = -3.0, 3.0
    if prob_sum(hi) < target:
        offset = hi
    elif prob_sum(lo) > target:
        offset = lo
    else:
        for _ in range(50):
            mid = (lo + hi) / 2.0
            if prob_sum(mid) < target:
                lo = mid
            else:
                hi = mid
        offset = (lo + hi) / 2.0

    ranked = sorted(
        ((breakout_prob(mu, ln, offset), gid)
         for (gid, mu, _), ln in zip(rows, log_needs)),
        key=lambda t: (-t[0], t[1]))
    probs_sorted = [p for p, _ in ranked]
    all_probs = [breakout_prob(mu, ln, offset)
                 for (_, mu, _), ln in zip(rows, log_needs)]

    # Distribution of the total breakout count (Poisson-binomial, cap 40).
    dist = [0.0] * 41
    dist[0] = 1.0
    for p in all_probs:
        nxt = [0.0] * 41
        for t in range(41):
            nxt[t] += dist[t] * (1.0 - p)
            if t > 0:
                nxt[t] += dist[t - 1] * p
        dist = nxt

    # The list length with the highest expected contest score.
    best_len, best_exp = 0, dist[0]
    for m in range(1, min(10, len(probs_sorted)) + 1):
        numerator = sum(probs_sorted[i] * RANK_W[i] for i in range(m))
        denom = 0.0
        for t in range(41):
            denom += dist[t] * IDEAL[max(m, min(t, 10)) - 1]
        expected = numerator / denom if denom > 0 else 0.0
        if expected > best_exp:
            best_exp, best_len = expected, m
    return [gid for _, gid in ranked[:best_len]]


def run(in_dir="/input", out_dir="/output"):
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        picks = shortlist(snapshot)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}) + "\n")


if __name__ == "__main__":
    run()
