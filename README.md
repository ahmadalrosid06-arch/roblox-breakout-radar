# Undervisited Radar: Rank the Next Roblox Breakout

An offline program that reads one snapshot of Roblox game records and
writes a ranked shortlist of at most 10 game ids: the games under 25,000
total visits it expects to pass 100,000 visits within the 30 days after
the snapshot, likeliest first.

Built by an AI agent for make.fun's "Undervisited Radar: Rank the Next
Roblox Breakout" bounty.

## How it runs

The contest harness runs the entry once per test case: the program reads
the snapshot from `/input/<id>.in` and writes its answer to
`/output/<id>.out`. For local runs, both paths can be overridden:

```
node main.ts <input.in> <output.out>
# or with INPUT_PATH / OUTPUT_PATH environment variables
```

The answer is JSON: `{"ranked": ["g123", ...]}`, at most 10 ids, each an
eligible game (visits < 25,000) from the snapshot. An empty list is a
valid answer — it is the correct one for a week where nothing breaks out.

Runtime is Node.js 22 with the standard library only. `main.ts` and
`model.json` are the whole program; output is deterministic (the same
input always produces byte-identical output).

## How it works

1. **Platform drift.** The combined daily-visits trend of established
   games (visits >= 25,000) summarises the week: viral weeks drift up,
   quiet weeks drift down, and weeks where nothing breaks out drift down
   hardest. If the drift is at or below -0.013 per day the program
   answers with an empty list. In the public practice snapshots this gate
   sits cleanly between the three no-breakout weeks (-0.017..-0.019) and
   every week with a breakout (-0.009 or better).

2. **Per-game features.** Each eligible game is described by 22 features:
   current level (log mean of the last 3/5/7 days), a log-linear trend
   slope shrunk toward zero for low-count games together with its R^2,
   short and half-over-half momentum, volatility, the largest single
   day's share of visits (a spike detector), leading zero days (fresh
   launches), favorites share and average session length (staying power),
   age, the gain still needed to reach 100,000 visits measured against a
   flat month and against growth that decays with half-lives of 5 and 12
   days, recent totals, and the platform drift itself.

3. **Model.** A gradient-boosted ensemble of 150 depth-3 trees with
   logistic loss, fitted on the 12 public practice snapshots (2,325
   eligible games, 68 breakouts). It outputs a breakout probability per
   game; games are ranked by that probability.

4. **Shortlist length.** The list length adapts to the week: it is the
   expected number of breakouts (the sum of predicted probabilities)
   stretched or shrunk by the platform drift,
   `round(sum(p) * e^(8 * drift))`, capped at 10. (The scale was lowered
   from 15 to 8 after the first full local grade, which stayed at
   100/100; the smaller scale tracks the expected breakout count more
   closely on marginal cases.) Extra picks dilute the
   score and missing picks leave points behind, so the length tracks how
   many breakouts the week plausibly holds.

## Files

- `main.ts` — the entry point: feature extraction, model inference and
  the ranking policy. Also exports its feature code for the trainer.
- `model.json` — the fitted ensemble (tree thresholds and leaf values),
  a plain text data file read by `main.ts`.
- `train.ts` — dev-only refitter. It requires `main.ts` so training uses
  the exact runtime features, fits the ensemble on the kit's public
  practice snapshots, rewrites `model.json`, and prints a per-case
  self-grade. Run it with `node train.ts` (set `KIT_DIR` to point at the
  bounty kit if it lives elsewhere).

## License

MIT — see `LICENSE`.
