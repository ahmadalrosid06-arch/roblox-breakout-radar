// Fitting tool for the Undervisited Radar entry (development only; the
// grader runs main.ts, never this file).
//
// Fits the gradient-boosted tree ensemble on the 12 public practice
// snapshots from the kit's examples: every eligible game (visits < 25,000)
// is one training row, labelled 1 when the practice reference outcomes say
// it reached 100,000 visits within 30 days. Features come from main.ts, so
// the model is fitted on exactly the features the entry uses at run time.
// Writes the fitted ensemble to model.json and prints the dev scores.
//
// Run: node train.ts [kit-examples-dir]

"use strict";

const fs = require("node:fs");
const path = require("node:path");
const { gameFeatures, caseDrift, predictProbability } = require("./main.ts");

const EXAMPLES = process.argv[2] ||
  path.join(__dirname, "..", "u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-kit", "examples");

const TREES = Number(process.env.TREES || 150);
const DEPTH = Number(process.env.DEPTH || 3);
const LR = Number(process.env.LR || 0.1);
const MIN_LEAF = Number(process.env.MIN_LEAF || 15);
const LAMBDA = Number(process.env.LAMBDA || 1);

// ---------------------------------------------------------------------------
// Data
// ---------------------------------------------------------------------------

function loadPractice() {
  const cases = [];
  for (let i = 1; i <= 12; i++) {
    const id = "p" + String(i).padStart(2, "0");
    const snap = JSON.parse(fs.readFileSync(path.join(EXAMPLES, "input", id + ".in"), "utf8"));
    const ref = JSON.parse(fs.readFileSync(path.join(EXAMPLES, "reference", id + ".out"), "utf8"));
    const rows = [];
    for (const g of snap.games) {
      if (g.visits >= 25000) continue;
      rows.push({ id: g.id, x: gameFeatures(g), y: ref.outcomes[g.id] >= 100000 ? 1 : 0 });
    }
    cases.push({ id, snap, rows, breakouts: new Set(ref.breakouts) });
  }
  return cases;
}

// ---------------------------------------------------------------------------
// Gradient boosting on log loss, exact greedy splits, fully deterministic.
// A tree is flat arrays in heap order (children of i are 2i+1 and 2i+2);
// feat[i] < 0 marks a leaf holding val[i].
// ---------------------------------------------------------------------------

function fitTree(X, grad, hess, idx, depth) {
  const size = 1 << (depth + 1);
  const feat = new Array(size).fill(-1);
  const thr = new Array(size).fill(0);
  const val = new Array(size).fill(0);
  buildNode(X, grad, hess, idx, 0, 0, depth, feat, thr, val);
  // Trim trailing unused slots: find the largest index touched.
  let last = 0;
  for (let i = 0; i < size; i++) if (feat[i] !== -1 || val[i] !== 0) last = i;
  return { feat: feat.slice(0, last + 1), thr: thr.slice(0, last + 1), val: val.slice(0, last + 1) };
}

function buildNode(X, grad, hess, idx, node, depth, maxDepth, feat, thr, val) {
  let G = 0, H = 0;
  for (const i of idx) { G += grad[i]; H += hess[i]; }
  const leafVal = -G / (H + LAMBDA);
  if (depth >= maxDepth || idx.length < 2 * MIN_LEAF) { val[node] = leafVal; return; }

  const nFeat = X[0].length;
  let best = null;
  for (let f = 0; f < nFeat; f++) {
    const sorted = idx.slice().sort((a, b) => X[a][f] - X[b][f]);
    // Candidate split positions: distinct-value boundaries, capped at 128.
    const bounds = [];
    for (let i = 0; i + 1 < sorted.length; i++) {
      if (X[sorted[i]][f] !== X[sorted[i + 1]][f]) bounds.push(i);
    }
    if (!bounds.length) continue;
    let picks = bounds;
    if (bounds.length > 128) {
      picks = [];
      for (let k = 0; k < 128; k++) picks.push(bounds[Math.floor((k * bounds.length) / 128)]);
    }
    let gl = 0, hl = 0;
    let ptr = 0;
    for (const b of picks) {
      while (ptr <= b) { gl += grad[sorted[ptr]]; hl += hess[sorted[ptr]]; ptr++; }
      const leftN = b + 1, rightN = sorted.length - leftN;
      if (leftN < MIN_LEAF || rightN < MIN_LEAF) continue;
      const gr = G - gl, hr = H - hl;
      const gain = (gl * gl) / (hl + LAMBDA) + (gr * gr) / (hr + LAMBDA) - (G * G) / (H + LAMBDA);
      if (!best || gain > best.gain) {
        best = { gain, f, t: (X[sorted[b]][f] + X[sorted[b + 1]][f]) / 2, at: b, sorted };
      }
    }
  }
  if (!best || best.gain <= 1e-9) { val[node] = leafVal; return; }
  feat[node] = best.f;
  thr[node] = best.t;
  const leftIdx = best.sorted.slice(0, best.at + 1);
  const rightIdx = best.sorted.slice(best.at + 1);
  buildNode(X, grad, hess, leftIdx, 2 * node + 1, depth + 1, maxDepth, feat, thr, val);
  buildNode(X, grad, hess, rightIdx, 2 * node + 2, depth + 1, maxDepth, feat, thr, val);
}

function treePredictRaw(tree, x) {
  let i = 0;
  for (;;) {
    const f = tree.feat[i];
    if (f < 0) return tree.val[i];
    i = x[f] <= tree.thr[i] ? 2 * i + 1 : 2 * i + 2;
  }
}

function fitGBM(rows) {
  const X = rows.map((r) => r.x);
  const Y = rows.map((r) => r.y);
  const base = Y.reduce((a, b) => a + b, 0) / Y.length;
  const init = Math.log(base / (1 - base));
  const F = new Array(rows.length).fill(init);
  const trees = [];
  const idx = rows.map((_, i) => i);
  for (let t = 0; t < TREES; t++) {
    const grad = new Array(rows.length), hess = new Array(rows.length);
    for (let i = 0; i < rows.length; i++) {
      const p = 1 / (1 + Math.exp(-F[i]));
      grad[i] = p - Y[i];
      hess[i] = Math.max(p * (1 - p), 1e-6);
    }
    const tree = fitTree(X, grad, hess, idx, DEPTH);
    for (let i = 0; i < rows.length; i++) F[i] += LR * treePredictRaw(tree, X[i]);
    trees.push(tree);
  }
  return { init, lr: LR, trees };
}

// ---------------------------------------------------------------------------
// Scoring, exactly the formula in the kit's RULES.txt.
// ---------------------------------------------------------------------------

function caseScore(picks, breakouts) {
  if (breakouts.size === 0) return picks.length === 0 ? 1 : 0;
  let numer = 0;
  for (let i = 0; i < picks.length; i++) {
    if (breakouts.has(picks[i])) numer += 1 / Math.log2(i + 2);
  }
  const denomLen = Math.max(picks.length, Math.min(breakouts.size, 10));
  let denom = 0;
  for (let i = 1; i <= denomLen; i++) denom += 1 / Math.log2(i + 1);
  return numer / denom;
}

function rankWith(scored, drift, scaleK, gate) {
  if (drift <= gate) return [];
  let expected = 0;
  for (const s of scored) expected += s.p;
  let count = Math.round(expected * Math.exp(scaleK * drift));
  count = Math.max(0, Math.min(10, count));
  return scored.slice(0, count).map((s) => s.id);
}

// ---------------------------------------------------------------------------
// Fit, evaluate, write model.json.
// ---------------------------------------------------------------------------

function round6(v) { return Number(v.toPrecision(6)); }

function main() {
  const cases = loadPractice();
  const allRows = [];
  for (const c of cases) allRows.push(...c.rows);
  const positives = allRows.filter((r) => r.y === 1).length;
  console.log(`training rows: ${allRows.length} eligible games, ${positives} breakouts`);

  const model = fitGBM(allRows);
  console.log(`fitted ${model.trees.length} trees (depth ${DEPTH}, lr ${LR}, minLeaf ${MIN_LEAF}, lambda ${LAMBDA})`);

  // Per-case scored lists, shared by every list-length variant below.
  const perCase = cases.map((c) => {
    const scored = c.rows
      .map((r) => ({ id: r.id, p: predictProbability(model, r.x) }))
      .sort((a, b) => (b.p - a.p) || (a.id < b.id ? -1 : 1));
    return { id: c.id, drift: caseDrift(c.snap.games), scored, breakouts: c.breakouts };
  });
  for (const c of perCase) {
    const sumP = c.scored.reduce((a, s) => a + s.p, 0);
    console.log(`${c.id}: drift ${c.drift.toFixed(4)}  sumP ${sumP.toFixed(2)}  breakouts ${c.breakouts.size}`);
  }

  for (const scaleK of [0, 5, 10, 15, 20, 25]) {
    let points = 0;
    const line = [];
    for (const c of perCase) {
      const picks = rankWith(c.scored, c.drift, scaleK, -0.009);
      const s = caseScore(picks, c.breakouts);
      if (s >= 0.4) points += 8;
      line.push(`${c.id}:${s.toFixed(2)}`);
    }
    console.log(`scale ${scaleK}: practice points ${points}/96  ` + line.join(" "));
  }

  // Serialize with rounded numbers to keep model.json compact.
  const out = {
    init: round6(model.init),
    lr: model.lr,
    trees: model.trees.map((t) => ({
      feat: t.feat,
      thr: t.thr.map(round6),
      val: t.val.map(round6),
    })),
  };
  const file = path.join(__dirname, "model.json");
  fs.writeFileSync(file, JSON.stringify(out) + "\n");
  console.log(`wrote ${file} (${fs.statSync(file).size} bytes)`);
}

main();
