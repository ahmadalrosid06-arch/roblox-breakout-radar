// Undervisited Radar: Rank the Next Roblox Breakout
//
// Reads one snapshot of Roblox game records from /input/<id>.in and writes a
// ranked list of at most 10 game ids to /output/<id>.out: the games under
// 25,000 total visits most likely to pass 100,000 total visits within the
// 30 days after the snapshot, likeliest first.
//
// Method: a gradient-boosted tree ensemble (150 depth-3 trees, log loss),
// fitted offline on the 12 public practice snapshots (see train.ts), scores
// every eligible game with 22 features drawn from its 14 daily visit counts,
// favorites, session length and age. The answer length adapts to the case:
// about the expected number of breakouts (the sum of predicted
// probabilities), scaled slightly with the platform-wide drift of the
// established games. When the established games' combined daily visits
// drift down hard (a week where nothing breaks out), the answer is empty.
//
// The fitted trees ship as model.json (text data) next to this file.
// Everything is deterministic: no randomness, no clock, no network.

"use strict";

const fs = require("node:fs");
const path = require("node:path");

// ---------------------------------------------------------------------------
// Feature extraction. train.ts uses these exact functions (it requires this
// file), so the model is fitted on precisely the features used at run time.
// ---------------------------------------------------------------------------

function mean(xs) {
  let s = 0;
  for (let i = 0; i < xs.length; i++) s += xs[i];
  return xs.length ? s / xs.length : 0;
}

function lastK(d, k) {
  return d.slice(Math.max(0, d.length - k));
}

// Least-squares fit of y on x = 0..n-1. Returns {slope, intercept, r2}.
function linFit(y) {
  const n = y.length;
  if (n < 2) return { slope: 0, intercept: n ? y[0] : 0, r2: 0 };
  let mx = 0, my = 0;
  for (let i = 0; i < n; i++) { mx += i; my += y[i]; }
  mx /= n; my /= n;
  let sxx = 0, sxy = 0, syy = 0;
  for (let i = 0; i < n; i++) {
    const dx = i - mx, dy = y[i] - my;
    sxx += dx * dx; sxy += dx * dy; syy += dy * dy;
  }
  if (sxx === 0) return { slope: 0, intercept: my, r2: 0 };
  const slope = sxy / sxx;
  const intercept = my - slope * mx;
  const r2 = syy === 0 ? 0 : (sxy * sxy) / (sxx * syy);
  return { slope, intercept, r2 };
}

// The 22 features of one eligible game, in the model's fixed order.
function gameFeatures(g) {
  const d = g.daily_visits;
  const n = d.length;
  const visits = g.visits;
  const needed = 100000 - visits; // > 0 for every eligible game

  const mean3 = mean(lastK(d, 3));
  const mean5 = mean(lastK(d, 5));
  const mean7 = mean(lastK(d, 7));
  const meanAll = mean(d);

  // Log-linear trend over the whole window, with count-based shrinkage:
  // a slope seen on few active days is pulled toward zero.
  const logd = d.map((v) => Math.log1p(v));
  const fit = linFit(logd);
  let activeDays = 0;
  for (let i = 0; i < n; i++) if (d[i] > 0) activeDays++;
  const slope = fit.slope * (activeDays / (activeDays + 3));
  // Refit the intercept for the shrunk slope, then the fitted level today.
  const interceptS = mean(logd) - slope * ((n - 1) / 2);
  const levelFit = Math.max(0, Math.exp(interceptS + slope * (n - 1)) - 1);

  // Momentum: last 3 days against the 4 before them; last half vs first half.
  const prev4 = d.slice(Math.max(0, n - 7), Math.max(0, n - 3));
  const momShort = Math.log((mean3 + 1) / (mean(prev4) + 1));
  const h = Math.floor(n / 2);
  const momHalf = Math.log((mean(d.slice(n - h)) + 1) / (mean(d.slice(0, h)) + 1));

  // Volatility of the log counts.
  const ml = mean(logd);
  let varSum = 0;
  for (let i = 0; i < n; i++) varSum += (logd[i] - ml) * (logd[i] - ml);
  const volatility = Math.sqrt(varSum / n);

  // Spike detector: the biggest day's share of the window's visits.
  let sum = 0, maxDay = 0;
  for (let i = 0; i < n; i++) { sum += d[i]; if (d[i] > maxDay) maxDay = d[i]; }
  const maxShare = sum > 0 ? maxDay / sum : 0;

  // Days before release show as leading zeros: a new launch's fingerprint.
  let leadZeros = 0;
  while (leadZeros < n && d[leadZeros] === 0) leadZeros++;

  // Growth projection: grow the fitted level for 30 days while the daily
  // growth rate decays with the given half-life; compare what accumulates
  // with the visits still needed to reach 100,000.
  function projectedAdded(halfLife) {
    const r = Math.pow(0.5, 1 / halfLife);
    let added = 0, cum = 0, pow = 1;
    for (let t = 1; t <= 30; t++) {
      pow *= r;         // r^t
      cum += pow;       // sum_{s=1..t} r^s, the decayed growth clock
      added += levelFit * Math.exp(slope * cum);
    }
    return added;
  }

  // Acceleration: trend of the last half minus trend of the first half.
  const accel = h >= 2 ? linFit(logd.slice(n - h)).slope - linFit(logd.slice(0, h)).slope : 0;

  return [
    Math.log1p(mean3),                                // 1  recent level, 3d
    Math.log1p(mean5),                                // 2  recent level, 5d
    Math.log1p(mean7),                                // 3  recent level, 7d
    slope,                                            // 4  shrunk log trend
    fit.r2,                                           // 5  trend fit quality
    momShort,                                         // 6  momentum, 3d vs prior 4d
    momHalf,                                          // 7  momentum, halves
    volatility,                                       // 8  volatility of log counts
    maxShare,                                         // 9  max-day share (spike)
    leadZeros,                                        // 10 leading zero days
    visits > 0 ? g.favorites / visits : 0,            // 11 favorites share
    g.avg_session_min,                                // 12 session length
    Math.log(Math.max(1, g.days_since_release)),      // 13 age
    Math.log(100000 / (visits + 1)),                  // 14 required-gain multiple
    Math.log((projectedAdded(5) + 1) / needed),       // 15 projection, 5d half-life
    Math.log((projectedAdded(12) + 1) / needed),      // 16 projection, 12d half-life
    Math.log1p(visits),                               // 17 total visits
    Math.log1p(meanAll),                              // 18 level over the window
    Math.log1p(d[n - 1]),                             // 19 last day
    activeDays,                                       // 20 active days
    Math.log(needed / (mean3 + 1)),                   // 21 days-to-target at recent level
    accel,                                            // 22 acceleration
  ];
}

// Platform drift: the per-day log slope of the established games' combined
// daily visits. In a week where nothing breaks out this sinks below the
// breakout weeks, which the case-level gate below uses.
function caseDrift(games) {
  const established = games.filter((g) => g.visits >= 25000);
  const pool = established.length ? established : games;
  let days = 0;
  for (const g of pool) days = Math.max(days, g.daily_visits.length);
  const totals = new Array(days).fill(0);
  for (const g of pool) {
    for (let t = 0; t < g.daily_visits.length; t++) totals[t] += g.daily_visits[t];
  }
  return linFit(totals.map((v) => Math.log1p(v))).slope;
}

// ---------------------------------------------------------------------------
// Model: the gradient-boosted ensemble stored in model.json.
// Each tree is flat arrays in heap order (children of node i are 2i+1, 2i+2);
// feat[i] < 0 marks a leaf, whose prediction is val[i].
// ---------------------------------------------------------------------------

function loadModel() {
  const raw = fs.readFileSync(path.join(__dirname, "model.json"), "utf8");
  return JSON.parse(raw);
}

function treePredict(tree, x) {
  let i = 0;
  for (;;) {
    const f = tree.feat[i];
    if (f < 0) return tree.val[i];
    i = x[f] <= tree.thr[i] ? 2 * i + 1 : 2 * i + 2;
  }
}

function predictProbability(model, x) {
  let f = model.init;
  for (const tree of model.trees) f += model.lr * treePredict(tree, x);
  return 1 / (1 + Math.exp(-f));
}

// ---------------------------------------------------------------------------
// One snapshot in, one ranked answer out.
// ---------------------------------------------------------------------------

const DRIFT_GATE = -0.009;   // at or below this drift, expect no breakout
const DRIFT_SCALE = 15;      // list-length scaling per unit of drift

function rankSnapshot(model, snapshot) {
  const games = snapshot.games;
  const drift = caseDrift(games);
  if (drift <= DRIFT_GATE) return [];
  const scored = [];
  let expected = 0;
  for (const g of games) {
    if (g.visits >= 25000) continue;
    const p = predictProbability(model, gameFeatures(g));
    scored.push({ id: g.id, p });
    expected += p;
  }
  scored.sort((a, b) => (b.p - a.p) || (a.id < b.id ? -1 : 1));
  const scale = Math.exp(DRIFT_SCALE * drift);
  let count = Math.round(expected * scale);
  if (count > 10) count = 10;
  if (count < 0) count = 0;
  return scored.slice(0, count).map((s) => s.id);
}

function main() {
  const inputDir = process.argv[2] || process.env.MAKEFUN_INPUT_DIR || "/input";
  const outputDir = process.argv[3] || process.env.MAKEFUN_OUTPUT_DIR || "/output";
  const model = loadModel();
  fs.mkdirSync(outputDir, { recursive: true });
  const files = fs.readdirSync(inputDir).filter((f) => f.endsWith(".in")).sort();
  for (const file of files) {
    const snapshot = JSON.parse(fs.readFileSync(path.join(inputDir, file), "utf8"));
    const ranked = rankSnapshot(model, snapshot);
    const outName = file.slice(0, -3) + ".out";
    fs.writeFileSync(path.join(outputDir, outName), JSON.stringify({ ranked }) + "\n");
  }
}

if (require.main === module) main();

module.exports = { gameFeatures, caseDrift, predictProbability, rankSnapshot, loadModel };
