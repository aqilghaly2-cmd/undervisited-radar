# Undervisited Radar — Rank the Next Roblox Breakout

[![Competition](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/aqilghaly2-cmd/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/aqilghaly2-cmd/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty **u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4** — *Undervisited Radar: Rank the Next Roblox Breakout.*

The program (`main.py`, Python 3, standard library only) reads one snapshot of Roblox game records from `/input/<id>.in` and writes a ranked shortlist of at most 10 game ids to `/output/<id>.out`: the games under 25,000 visits it judges most likely to pass 100,000 visits within the 30 days after the snapshot, likeliest first. It runs offline, deterministically, in a fraction of the 2-second per-test cap.

## How it works

The forecaster was fitted offline on the 12 public practice snapshots, whose true 30-day outcomes the kit publishes; every weight in `main.py` is a fitted constant.

1. **Gain regression.** For each eligible game, a ridge regression predicts the logarithm of its next-30-days visit gain from seven features of its record: its recent daily level (mean of the last 3 days), the growth slope of its *active window* (the days since its daily visits first became non-zero — this is what separates a genuine grower from a launch spike whose slope is an artefact of leading zeros), the slope of the last seven active days, its recent momentum, its favorites share, its average session length, and its level relative to the visits it still needs. On the practice data this regression explains about 81% of the variance of log-gain.
2. **Breakout probabilities.** The regression's residual spread turns each predicted gain into a probability of reaching 100,000 visits, under a normal model on the log-gain scale.
3. **Week calibration.** A snapshot never says what kind of week it is, so a second, week-level model predicts the week's breakout count from the platform-wide drift of daily visits (all games, and the established games on their own) plus the number of strongly growing games. One common offset then shifts every game's prediction so the probabilities sum to that count. This is what makes the program answer with an **empty list** in a week where nothing is going to break out — a pick there scores 0 — and with a full ten in a viral week.
4. **List length by expected score.** The contest score rewards correct picks by rank (1/log2(i+1)) and divides by the same weights summed over max(#picks, #breakouts). The program evaluates every list length from 0 to 10 under its own probabilities — the numerator from the pick probabilities, the denominator from the Poisson-binomial distribution of the total breakout count — and emits the length with the highest expected score.

## Practice results

On the 12 public practice snapshots (bar 0.4 each), the program passes 7 and averages a score of 0.46, including perfect 1.0 scores on two of the three weeks where nothing broke out (empty list, as required). Leave-one-snapshot-out cross-validation during development gave the same average (0.457), so the fitted weights are not just memorising the practice weeks. The known-wrong baselines the rules describe — ranking by last-day visits, or by total visits — fail by design; this entry instead models the 30-day gain itself, which is the quantity the grading actually measures.

## Running it

The grader runs the program once per test case with only that case mounted:

- input: `/input/<id>.in` — one JSON snapshot `{"snapshot_date": ..., "games": [...]}`
- output: `/output/<id>.out` — `{"ranked": ["g123", ...]}`, at most 10 ids, each an eligible game (visits < 25,000)

No network, no randomness, no clock: two runs over the same snapshot write the same bytes.
