// train.ts — dev-only fitter for model.json. NOT used at runtime.
//
// Loads the kit's 12 public practice snapshots and their outcomes (every
// game's total visits 30 days after the snapshot), labels each eligible
// game (visits < 25,000) as breakout / no-breakout (final total >= 100,000),
// extracts features with the exact code the runtime uses (it requires
// main.ts), fits a gradient-boosted tree ensemble (150 trees, depth 3,
// logistic loss), writes model.json next to main.ts, and prints diagnostics
// including a per-case self-grade with the contest's scoring formula.
//
// Run:  node train.ts            (KIT_DIR env var can override the kit path)

const fs = require("node:fs");
const path = require("node:path");

const kit = require("./main.ts");

const KIT_DIR =
  process.env.KIT_DIR ||
  path.join(
    __dirname,
    "..",
    "u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-kit",
  );

const CASES = [
  "p01", "p02", "p03", "p04", "p05", "p06",
  "p07", "p08", "p09", "p10", "p11", "p12",
];

interface Row {
  x: number[];
  y: number;
}

// ---------------------------------------------------------------------------
// Load practice data
// ---------------------------------------------------------------------------

const rows: Row[] = [];
const perCase: {
  id: string;
  drift: number;
  breakouts: number;
  pSum: number;
  games: any[];
}[] = [];

for (const id of CASES) {
  const snap = JSON.parse(
    fs.readFileSync(path.join(KIT_DIR, "examples", "input", id + ".in"), "utf8"),
  );
  const ref = JSON.parse(
    fs.readFileSync(
      path.join(KIT_DIR, "examples", "reference", id + ".out"),
      "utf8",
    ),
  );
  const { drift, items } = kit.extractAll(snap.games);
  let breakouts = 0;
  let pSum = 0;
  for (const it of items) {
    if (it.visits >= 25000) continue;
    const y = ref.outcomes[it.id] >= 100000 ? 1 : 0;
    breakouts += y;
    rows.push({ x: it.x, y });
  }
  perCase.push({ id, drift, breakouts, pSum, games: snap.games });
  console.log(
    `${id}: drift=${drift.toFixed(4)} eligible=${items.filter((i: any) => i.visits < 25000).length} breakouts=${breakouts}`,
  );
}

const pos = rows.filter((r) => r.y === 1).length;
console.log(`training rows=${rows.length} positives=${pos}`);

// ---------------------------------------------------------------------------
// Gradient boosting with binned split search (deterministic: no randomness,
// fixed iteration order, quantile bin edges computed once from the data).
// ---------------------------------------------------------------------------

const NFEAT = kit.FEATURE_COUNT;
const NBINS = 32;
const MAX_DEPTH = 3;
const MIN_LEAF = 12;
const LAMBDA = 1.0;
const LR = 0.1;
const NTREES = 150;

// Quantile bin edges per feature.
const edges: number[][] = [];
for (let j = 0; j < NFEAT; j++) {
  const vals = rows.map((r) => r.x[j]).sort((a, b) => a - b);
  const e: number[] = [];
  for (let b = 1; b < NBINS; b++) {
    const v = vals[Math.floor((b / NBINS) * vals.length)];
    if (e.length === 0 || v > e[e.length - 1]) e.push(v);
  }
  edges.push(e);
}

function binOf(j: number, v: number): number {
  const e = edges[j];
  let b = 0;
  while (b < e.length && v > e[b]) b++;
  return b;
}

// Precompute bin indices: bins[row][feature].
const bins: number[][] = rows.map((r) => {
  const arr = new Array(NFEAT);
  for (let j = 0; j < NFEAT; j++) arr[j] = binOf(j, r.x[j]);
  return arr;
});

const init = Math.log(pos / (rows.length - pos));
const F = rows.map(() => init);

interface Node {
  f: number[];
  t: number[];
  l: number[];
  r: number[];
  v: number[];
}

function fitTree(grad: number[], hess: number[]): Node {
  const tree: Node = { f: [], t: [], l: [], r: [], v: [] };

  function build(idx: number[], depth: number): number {
    const nodeId = tree.f.length;
    tree.f.push(0);
    tree.t.push(0);
    tree.l.push(-1);
    tree.r.push(-1);
    tree.v.push(0);

    let G = 0;
    let H = 0;
    for (const i of idx) {
      G += grad[i];
      H += hess[i];
    }
    const leafValue = -G / (H + LAMBDA);

    if (depth < MAX_DEPTH && idx.length >= 2 * MIN_LEAF) {
      let bestGain = 1e-9;
      let bestFeat = -1;
      let bestBin = -1;
      const parentScore = (G * G) / (H + LAMBDA);
      for (let j = 0; j < NFEAT; j++) {
        const e = edges[j];
        if (e.length === 0) continue;
        const gBin = new Array(e.length + 1).fill(0);
        const hBin = new Array(e.length + 1).fill(0);
        const cBin = new Array(e.length + 1).fill(0);
        for (const i of idx) {
          const b = bins[i][j];
          gBin[b] += grad[i];
          hBin[b] += hess[i];
          cBin[b] += 1;
        }
        let GL = 0;
        let HL = 0;
        let CL = 0;
        for (let s = 0; s < e.length; s++) {
          GL += gBin[s];
          HL += hBin[s];
          CL += cBin[s];
          const CR = idx.length - CL;
          if (CL < MIN_LEAF || CR < MIN_LEAF) continue;
          const GR = G - GL;
          const HR = H - HL;
          const gain =
            (GL * GL) / (HL + LAMBDA) + (GR * GR) / (HR + LAMBDA) - parentScore;
          if (gain > bestGain) {
            bestGain = gain;
            bestFeat = j;
            bestBin = s;
          }
        }
      }
      if (bestFeat >= 0) {
        const leftIdx: number[] = [];
        const rightIdx: number[] = [];
        for (const i of idx) {
          if (bins[i][bestFeat] <= bestBin) leftIdx.push(i);
          else rightIdx.push(i);
        }
        tree.f[nodeId] = bestFeat;
        tree.t[nodeId] = edges[bestFeat][bestBin];
        const leftId = build(leftIdx, depth + 1);
        const rightId = build(rightIdx, depth + 1);
        tree.l[nodeId] = leftId;
        tree.r[nodeId] = rightId;
        return nodeId;
      }
    }
    tree.v[nodeId] = leafValue;
    return nodeId;
  }

  build(rows.map((_, i) => i), 0);
  return tree;
}

function treePredictIdx(tree: Node, i: number): number {
  let node = 0;
  while (tree.l[node] !== -1) {
    node =
      rows[i].x[tree.f[node]] <= tree.t[node] ? tree.l[node] : tree.r[node];
  }
  return tree.v[node];
}

const trees: Node[] = [];
for (let iter = 0; iter < NTREES; iter++) {
  const grad = new Array(rows.length);
  const hess = new Array(rows.length);
  for (let i = 0; i < rows.length; i++) {
    const p = 1 / (1 + Math.exp(-F[i]));
    grad[i] = p - rows[i].y;
    hess[i] = Math.max(1e-4, p * (1 - p));
  }
  const tree = fitTree(grad, hess);
  trees.push(tree);
  for (let i = 0; i < rows.length; i++) F[i] += LR * treePredictIdx(tree, i);
  if ((iter + 1) % 50 === 0) {
    let loss = 0;
    for (let i = 0; i < rows.length; i++) {
      const p = 1 / (1 + Math.exp(-F[i]));
      loss += -(rows[i].y * Math.log(p) + (1 - rows[i].y) * Math.log(1 - p));
    }
    console.log(`iter ${iter + 1}: train logloss=${(loss / rows.length).toFixed(4)}`);
  }
}

// ---------------------------------------------------------------------------
// Save model.json (thresholds and leaf values rounded to 6 significant
// digits to keep the file compact; predictions re-checked below).
// ---------------------------------------------------------------------------

const round6 = (x: number): number => Number(x.toPrecision(6));
const model = {
  init: round6(init),
  lr: LR,
  trees: trees.map((tr) => ({
    f: tr.f,
    t: tr.t.map(round6),
    l: tr.l,
    r: tr.r,
    v: tr.v.map(round6),
  })),
};
const modelPath = path.join(__dirname, "model.json");
fs.writeFileSync(modelPath, JSON.stringify(model));
console.log(
  `wrote ${modelPath} (${fs.statSync(modelPath).size} bytes, ${trees.length} trees)`,
);

// ---------------------------------------------------------------------------
// Self-grade on the practice cases with the contest's scoring formula.
// ---------------------------------------------------------------------------

function contestScore(picks: string[], truth: string[]): number {
  if (truth.length === 0) return picks.length === 0 ? 1 : 0;
  const tset = new Set(truth);
  let num = 0;
  for (let i = 0; i < picks.length; i++) {
    if (tset.has(picks[i])) num += 1 / Math.log2(i + 2);
  }
  const denomLen = Math.max(picks.length, Math.min(truth.length, 10));
  let den = 0;
  for (let i = 0; i < denomLen; i++) den += 1 / Math.log2(i + 2);
  return num / den;
}

let totalScore = 0;
for (const c of perCase) {
  const ref = JSON.parse(
    fs.readFileSync(
      path.join(KIT_DIR, "examples", "reference", c.id + ".out"),
      "utf8",
    ),
  );
  const picks = kit.rankGames(c.games, model);
  const s = contestScore(picks, ref.breakouts);
  totalScore += s;
  console.log(
    `${c.id}: breakouts=${ref.breakouts.length} picks=${picks.length} score=${s.toFixed(4)}`,
  );
}
console.log(`mean practice score=${(totalScore / perCase.length).toFixed(4)}`);
