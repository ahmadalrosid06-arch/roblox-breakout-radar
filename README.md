# Undervisited Radar: Rank the Next Roblox Breakout

A program that reads one snapshot of Roblox game records and writes a
ranked list of at most 10 game ids: the games under 25,000 total visits
most likely to pass 100,000 total visits within the 30 days after the
snapshot, likeliest first.

## How to run

```
node main.ts /input /output
```

For every `<id>.in` in the input directory (one JSON snapshot,
`{"snapshot_date": ..., "games": [...]}`), the program writes
`<id>.out` in the output directory containing `{"ranked": [...]}`.
With no arguments it reads `/input` and writes `/output`, as the grader
mounts them. Node.js 22, standard library only, no network. Runs in
tens of milliseconds per snapshot and is fully deterministic.

## The model

Each eligible game (total visits under 25,000) is scored by a
gradient-boosted tree ensemble — 150 depth-3 trees fitted by log loss —
that estimates its probability of breaking out. The ensemble was fitted
on the 12 public practice snapshots (2,325 eligible games, 68
breakouts) and ships as `model.json`, a text data file this program
reads at startup.

Every game is described by 22 features, all computed from the snapshot
record itself:

- recent level: log mean daily visits over the last 3, 5 and 7 days;
- trend: the log-linear slope of daily visits, shrunk toward zero by
  the number of active days, and the fit's R²;
- momentum: last 3 days against the 4 before them, and last half of
  the window against the first half;
- volatility of the log daily counts, and the largest single day's
  share of the window (a one-day spike detector);
- leading zero days (a new launch's fingerprint), days since release;
- favorites share and average session length (staying power);
- the required-gain multiple to reach 100,000 visits;
- two growth projections: the fitted daily level grown for 30 days
  with the growth rate decaying at 5-day and 12-day half-lives, each
  compared with the visits still needed;
- total visits, window level, last day's visits, active days, days to
  target at the recent pace, and trend acceleration.

## The answer's length, and the empty week

The list length adapts to the snapshot: about the expected number of
breakouts (the sum of the predicted probabilities), scaled slightly
with the platform-wide drift — the per-day log slope of the
established games' combined daily visits — and capped at 10.

When that drift falls to −0.009 per day or below, the week is one
where nothing breaks out (in the practice data those weeks drift
−0.011…−0.018 per day, while every breakout week stays above −0.006),
and the program answers with an empty list, the only answer that
scores in such a week.

## Refitting

`node train.ts` refits the ensemble from the kit's public examples and
rewrites `model.json`; it is a development tool and is not run by the
grader. Feature extraction lives in `main.ts` and is shared by both,
so the model is always fitted on exactly the features used at run
time.
