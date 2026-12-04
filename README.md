[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ffyhere-dot/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ffyhere-dot/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar

A program that reads one snapshot of Roblox game records (`/input/<id>.in`) and writes a ranked shortlist (`/output/<id>.out`) of the games under 25,000 total visits most likely to pass 100,000 visits within the next 30 days — likeliest first, at most 10.

## How it works

A logistic-regression forecaster fitted on the kit's 12 practice snapshots (2,325 eligible games, 68 breakouts). For each game it builds features from its 14 daily visit counts, measured over the game's non-zero span only:

- **Recent growth** — log ratio of the last-3-day mean to the previous-3-day mean — and the same ratio one window earlier. Both enter linearly and squared, so the model learns the "sweet spot" (steady ~1.4x–2.7x growth per 3 days) and penalizes both flat lines and one-day spikes that fade.
- **Sustained growth** — the weaker of the two growth windows — and total growth over 6 days, plus their interaction with level.
- **Level** — log of the recent daily level over the daily rate the game still needs to reach 100,000 visits.
- **Last-day jump** — log of the last day over the last-3-day mean (also squared).
- **Staying power** — favorites/visits share and average session length (session length winsorized at 15 minutes: a 40-minute session is not twice as informative as a 20-minute one).
- **Context** — new-launch flag, log days since release, share of up-days in the last 7 days, and a 1-day-history flag.

The fitted weights, feature means and standard deviations are constants in `main.ts`.

**List length adapts to the week.** The sum of breakout probabilities estimates how many games will break out: 3 picks when few are expected (a long list would dilute the score on a quiet week), 6 for a middling week, 10 for a viral one.

**Empty list on dead weeks.** When the whole platform's daily visits drift down (last-7-days total over first-7-days total under 1.075, measured on the 14-day games) and no single game looks strong, the answer is the empty list — on a week where nothing breaks out, that scores 1.

Names, creators, ids and snapshot dates are random and carry no signal; the program ignores them. The program is deterministic (pure function of the input file), uses no network, and runs in ~0.3 s per snapshot.

## Development-set results (official checker, bar 0.4)

| Case | Kind | Score | Result |
| --- | --- | --- | --- |
| ex1 | example | 1.0000 | pass |
| p01 | quiet | 0.4693 | pass |
| p02 | quiet | 0.4693 | pass |
| p03 | quiet | 0.7654 | pass |
| p04 | normal | 0.4539 | pass |
| p05 | normal | 0.6238 | pass |
| p06 | normal | 0.4123 | pass |
| p07 | viral | 0.6321 | pass |
| p08 | viral | 0.8701 | pass |
| p09 | viral | 0.6215 | pass |
| p10 | no breakout | 1.0000 | pass |
| p11 | no breakout | 1.0000 | pass |
| p12 | no breakout | 1.0000 | pass |

13/13 pass — 100 of 100 development points. Leave-one-case-out cross-validation of the same model (each case held out, model refit on the other 11) passes 11/12 practice cases, so the result is not just memorization of the practice set.

## Running it

```sh
node main.ts            # reads /input/<id>.in, writes /output/<id>.out
node main.ts in.json out.json   # explicit paths (local testing)
```

Requires Node.js 22 (uses type stripping for `main.ts` directly, no build step).
