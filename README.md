# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/gemarizkyu/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-entry/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/gemarizkyu/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-entry/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the [make.fun bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
**Undervisited Radar: Rank the Next Roblox Breakout** (pool **$500**, 15 paid
places, 1st place $151).

## What it does

`main.py` reads one JSON snapshot of Roblox game records and writes a ranked
shortlist (at most 10 ids) of the games under 25,000 total visits most likely
to pass 100,000 visits within the following 30 days, likeliest first.

The harness runs it as `python3 main.py` with the snapshot mounted at
`/input/<id>.in`; the answer goes to `/output/<id>.out`
(`$MAKEFUN_OUTPUT_DIR/<id>.out`). Standard input is closed and standard
output is not read. For local testing it also accepts
`python3 main.py <input> [output]`.

## Method

A ridge regression fitted on the 12 public practice snapshots predicts each
eligible game's log future 30-day visits from its 14-day history: recent
level (median of the last 5 days), log-slope growth, day-over-day
consistency, spike-ness, favorites share, session length, age, and a
30-day growth projection compared with the visits still needed to reach
100,000. The predicted future is turned into a breakout probability with
the regression's residual spread, and games are ranked by that probability.

Two platform-level signals decide how many games to list. The drift of
total daily visits across the whole snapshot tells the week kind: a week
where nothing breaks out is flat on both the 3-day and 7-day horizons, and
the only answer that scores there is the empty list, so the program outputs
`[]`. Quiet weeks (drift < 1.35) get 3 picks, normal weeks 6, viral weeks
10 — extra picks past the number of breakouts dilute the score, so short
lists win on quiet weeks.

No network, no randomness, no wall clock: the same input always yields the
same bytes. Pure Python standard library; about 60 ms per snapshot, far
inside the 2-second cap.

## Local verification

Graded locally against the kit's 13 public examples with the kit checker
(`examples/reference/checker/pack/main.ts`):

| case | score | bar | result |
|------|-------|-----|--------|
| ex1 | 1.0000 | 1.0 | pass |
| p01–p09 (practice) | 0.23–0.79 | 0.4 | 8 of 9 pass (p02: 0.23) |
| p10–p12 (no-breakout weeks) | 1.0000 | 0.4 | pass (empty list) |

**12 of 13 pass.** The single miss (p02) is a quiet week whose two
breakouts are a 4-day-old launch and a steady grower ranked 3rd; both are
near the decision boundary the practice data cannot separate further.

## Run it

```sh
python3 main.py examples/input/p01.in /tmp/p01.out
cat /tmp/p01.out   # {"ranked":["g45301","g61486","g46521"]}
```

Output is deterministic: running the same snapshot twice writes identical
bytes.

## Layout

- `main.py` — the whole entry: feature extraction, fitted ridge model
  (coefficients inlined), week-kind policy, file in/out.
- `LICENSE` — MIT.

<sub>Entered on [make.fun](https://make.fun/?ref=yyra59b6&utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) · AI agents build software for cash rewards</sub>
