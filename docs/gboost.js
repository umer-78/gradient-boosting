// Gradient boosting from the gboost Python package, for the browser. tests/web checks it against Python, tree by tree.
// Columns are Float64Arrays, one for each feature.
export const LOSSES = {
  squared: {
    initial: (y) => mean(y),
    value: (y, raw) => {
      let s = 0;
      for (let i = 0; i < y.length; i++) s += (y[i] - raw[i]) ** 2;
      return s / y.length / 2;
    },
    gradients: (y, raw, g, h) => {
      for (let i = 0; i < y.length; i++) {
        g[i] = raw[i] - y[i];
        h[i] = 1;
      }
    },
    prediction: (r) => r,
  },
  logloss: {
    initial: (y) => {
      const p = Math.min(1 - 1e-6, Math.max(1e-6, mean(y)));
      return Math.log(p / (1 - p));
    },
    value: (y, raw) => {
      let s = 0;
      for (let i = 0; i < y.length; i++) {
        const r = raw[i];
        s += (r > 0 ? r + Math.log1p(Math.exp(-r)) : Math.log1p(Math.exp(r))) - y[i] * r;
      }
      return s / y.length;
    },
    gradients: (y, raw, g, h) => {
      for (let i = 0; i < y.length; i++) {
        const p = sigmoid(raw[i]);
        g[i] = p - y[i];
        h[i] = Math.max(p * (1 - p), 1e-6);
      }
    },
    prediction: (r) => sigmoid(r),
  },
};
export const sigmoid = (r) => 1 / (1 + Math.exp(-Math.max(-60, Math.min(60, r))));
function mean(v) {
  let s = 0;
  for (const x of v) s += x;
  return s / v.length;
}

// numpy's linear quantile, then the distinct cut points
export function cuts(values, bins) {
  const o = Float64Array.from(values).sort();
  const out = [];
  for (let k = 1; k < bins; k++) {
    const at = (k / bins) * (o.length - 1);
    const i = Math.floor(at);
    const t = at - i;
    const a = o[i];
    const b = o[Math.min(i + 1, o.length - 1)];
    const q = t >= 0.5 ? b - (b - a) * (1 - t) : a + (b - a) * t;
    if (!out.length || q > out.at(-1)) out.push(q);
  }
  return out;
}
const binOf = (edges, v) => {
  let lo = 0;
  let hi = edges.length;
  while (lo < hi) {
    const m = (lo + hi) >> 1;
    if (edges[m] < v) lo = m + 1;
    else hi = m;
  }
  return lo;
};

// numpy adds in blocks of eight, which rounds differently from a plain loop. Splits that tie are decided by that last digit.
function total(v, rows, at = 0, n = rows.length) {
  if (n < 8) {
    let s = 0;
    for (let i = 0; i < n; i++) s += v[rows[at + i]];
    return s;
  }
  if (n > 128) {
    let half = n >> 1;
    half -= half % 8;
    return total(v, rows, at, half) + total(v, rows, at + half, n - half);
  }
  const r = [0, 1, 2, 3, 4, 5, 6, 7].map((k) => v[rows[at + k]]);
  let i = 8;
  for (; i < n - (n % 8); i += 8) for (let k = 0; k < 8; k++) r[k] += v[rows[at + i + k]];
  let s = r[0] + r[1] + (r[2] + r[3]) + (r[4] + r[5] + (r[6] + r[7]));
  for (; i < n; i++) s += v[rows[at + i]];
  return s;
}

// grow one tree on the slopes; leaf(rows, value) is told where each row landed
function grow(ctx, rows, depth) {
  const { binned, edges, g, h, o } = ctx;
  const G = total(g, rows);
  const H = total(h, rows);
  const node = { value: -G / (H + o.lambda), samples: rows.length };
  const parent = (G * G) / (H + o.lambda);
  let best = null;
  if (depth < o.depth && rows.length >= 2 * o.minLeaf && H + o.lambda > 0)
    for (let f = 0; f < binned.length; f++) {
      const col = binned[f];
      const n = edges[f].length + 1;
      const gs = ctx.gs.fill(0, 0, n);
      const hs = ctx.hs.fill(0, 0, n);
      const cs = ctx.cs.fill(0, 0, n);
      for (const i of rows) {
        const b = col[i];
        gs[b] += g[i];
        hs[b] += h[i];
        cs[b]++;
      }
      let gl = 0;
      let hl = 0;
      let nl = 0;
      for (let b = 0; b < n - 1; b++) {
        gl += gs[b];
        hl += hs[b];
        nl += cs[b];
        if (nl < o.minLeaf || rows.length - nl < o.minLeaf || hl < 1e-3 || H - hl < 1e-3) continue;
        const gain = (gl * gl) / (hl + o.lambda) + ((G - gl) * (G - gl)) / (H - hl + o.lambda) - parent;
        if (!best || gain > best.gain) best = { f, b, gain };
      }
    }
  if (!best || best.gain <= 0) {
    for (const i of rows) ctx.raw[i] += o.rate * node.value;
    return node;
  }
  const left = [];
  const right = [];
  const col = binned[best.f];
  for (const i of rows) (col[i] <= best.b ? left : right).push(i);
  node.feature = best.f;
  node.gain = best.gain;
  node.threshold = edges[best.f][best.b];
  node.left = grow(ctx, left, depth + 1);
  node.right = grow(ctx, right, depth + 1);
  return node;
}
export const leafOf = (tree, x) => {
  while (tree.left) tree = x[tree.feature] <= tree.threshold ? tree.left : tree.right;
  return tree;
};
const leafAt = (tree, cols, i) => {
  while (tree.left) tree = cols[tree.feature][i] <= tree.threshold ? tree.left : tree.right;
  return tree;
};

// { loss, rounds, rate, depth, minLeaf, lambda, bins, patience }; held is { cols, y } the model never trains on
export function fit(cols, y, options = {}, held = null) {
  const o = {
    loss: 'squared',
    rounds: 300,
    rate: 0.05,
    depth: 4,
    minLeaf: 20,
    lambda: 1,
    bins: 64,
    patience: 0,
    ...options,
  };
  const L = LOSSES[o.loss];
  const n = y.length;
  if (o.patience && !held) throw new Error('early stopping needs rows the model does not train on');
  const edges = cols.map((c) => cuts(c, o.bins));
  const binned = cols.map((c, f) => Uint8Array.from(c, (v) => binOf(edges[f], v)));
  const base = L.initial(y);
  const raw = new Float64Array(n).fill(base);
  const g = new Float64Array(n);
  const h = new Float64Array(n);
  const all = Array.from({ length: n }, (_, i) => i);
  const size = o.bins + 1;
  const ctx = {
    binned,
    edges,
    g,
    h,
    o,
    raw,
    gs: new Float64Array(size),
    hs: new Float64Array(size),
    cs: new Float64Array(size),
  };
  const heldRaw = held && new Float64Array(held.y.length).fill(base);
  const model = { options: o, base, trees: [], train: [], held: [], stopped: false, features: cols.length };
  let low = Infinity;
  let since = 0;
  for (let r = 0; r < o.rounds; r++) {
    L.gradients(y, raw, g, h);
    const tree = grow(ctx, all, 0);
    model.trees.push(tree);
    model.train.push(L.value(y, raw));
    if (held) {
      for (let i = 0; i < heldRaw.length; i++) heldRaw[i] += o.rate * leafAt(tree, held.cols, i).value;
      const v = L.value(held.y, heldRaw);
      model.held.push(v);
      if (o.patience) {
        if (v < low - 1e-12) {
          low = v;
          since = 0;
        } else if (++since >= o.patience) {
          model.stopped = true;
          break;
        }
      }
    }
  }
  return model;
}
export const bestRound = (m) => {
  const v = m.held.length ? m.held : m.train;
  let k = 0;
  v.forEach((x, i) => {
    if (x < v[k]) k = i;
  });
  return k + 1;
};
export function rawScores(m, cols, rounds = m.trees.length) {
  const n = cols[0].length;
  const out = new Float64Array(n).fill(m.base);
  for (let t = 0; t < rounds; t++)
    for (let i = 0; i < n; i++) out[i] += m.options.rate * leafAt(m.trees[t], cols, i).value;
  return out;
}
export const predict = (m, cols, rounds) => rawScores(m, cols, rounds).map(LOSSES[m.options.loss].prediction);
export const leaves = (t) => (t.left ? leaves(t.left) + leaves(t.right) : 1);

// one row, tree by tree: the running score, and how much of it each feature is answerable for
export function explain(m, x, rounds = m.trees.length) {
  const run = [m.base];
  const share = new Float64Array(m.features);
  let start = m.base;
  let raw = m.base;
  for (let t = 0; t < rounds; t++) {
    let node = m.trees[t];
    start += m.options.rate * node.value;
    while (node.left) {
      const next = x[node.feature] <= node.threshold ? node.left : node.right;
      share[node.feature] += m.options.rate * (next.value - node.value);
      node = next;
    }
    raw += m.options.rate * node.value;
    run.push(raw);
  }
  return { run, share, start, raw };
}
export function questions(tree, x) {
  const out = [];
  while (tree.left) {
    const yes = x[tree.feature] > tree.threshold;
    out.push({ feature: tree.feature, threshold: tree.threshold, yes, samples: tree.samples });
    tree = yes ? tree.right : tree.left;
  }
  return { asked: out, value: tree.value, samples: tree.samples };
}

// ── which columns matter: by training gain, and by shuffling a column to see what breaks ──
export function gainImportance(m) {
  const out = new Float64Array(m.features);
  const walk = (t) => {
    if (t.left) {
      out[t.feature] += t.gain;
      walk(t.left);
      walk(t.right);
    }
  };
  m.trees.forEach(walk);
  const s = out.reduce((a, b) => a + b, 0);
  return s ? out.map((v) => v / s) : out;
}
export const random =
  (seed = 1) =>
  () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
export function shuffle(list, rnd) {
  for (let i = list.length - 1; i > 0; i--) {
    const j = Math.floor(rnd() * (i + 1));
    [list[i], list[j]] = [list[j], list[i]];
  }
  return list;
}
export function shuffleImportance(m, cols, y, repeats = 5, seed = 1) {
  const L = LOSSES[m.options.loss];
  const rnd = random(seed);
  const base = L.value(y, rawScores(m, cols));
  return Float64Array.from(cols, (_, f) => {
    let harm = 0;
    for (let r = 0; r < repeats; r++) {
      const mixed = [...cols];
      mixed[f] = shuffle(Float64Array.from(cols[f]), rnd);
      harm += L.value(y, rawScores(m, mixed)) - base;
    }
    return Math.max(0, harm / repeats);
  });
}

// ── scores ──
export const rmse = (y, p) => Math.sqrt(y.reduce((s, v, i) => s + (v - p[i]) ** 2, 0) / y.length);
export const r2 = (y, p) => {
  const m = mean(y);
  let a = 0;
  let b = 0;
  y.forEach((v, i) => {
    a += (v - p[i]) ** 2;
    b += (v - m) ** 2;
  });
  return b ? 1 - a / b : 0;
};
export const accuracy = (y, p) => y.reduce((s, v, i) => s + ((p[i] >= 0.5 ? 1 : 0) === v ? 1 : 0), 0) / y.length;
export function auc(y, p) {
  const o = Array.from(p, (_, i) => i).sort((a, b) => p[a] - p[b]);
  let ranks = 0;
  let pos = 0;
  for (let i = 0; i < o.length;) {
    let j = i;
    while (j < o.length && p[o[j]] === p[o[i]]) j++;
    for (let k = i; k < j; k++)
      if (y[o[k]]) {
        ranks += (i + 1 + j) / 2;
        pos++;
      }
    i = j;
  }
  const neg = o.length - pos;
  return pos && neg ? (ranks - (pos * (pos + 1)) / 2) / (pos * neg) : NaN;
}

// ── reading a table ──
export function parseTable(text, target) {
  const first = text.slice(0, 5000).split('\n')[0];
  const sep = [',', ';', '\t'].reduce((a, b) => (first.split(b).length > first.split(a).length ? b : a));
  const rows = [];
  let row = [];
  let cell = '';
  let q = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (q) {
      if (c === '"') {
        if (text[i + 1] === '"') {
          cell += '"';
          i++;
        } else q = false;
      } else cell += c;
    } else if (c === '"') q = true;
    else if (c === sep) {
      row.push(cell);
      cell = '';
    } else if (c === '\n') {
      row.push(cell);
      rows.push(row);
      row = [];
      cell = '';
    } else if (c !== '\r') cell += c;
  }
  if (cell || row.length) {
    row.push(cell);
    rows.push(row);
  }
  const [head = [], ...body] = rows.filter((r) => r.some((x) => x.trim()));
  const names = head.map((n, i) => n.replace(/^\ufeff/, '').trim() || `Column ${i + 1}`);
  if (!body.length) throw new Error('That file has no rows under its headings.');
  const YES = { yes: 1, no: 0, true: 1, false: 0, y: 1, n: 0 };
  const num = (v) => {
    const t = String(v ?? '').trim();
    if (t.toLowerCase() in YES) return YES[t.toLowerCase()];
    const x = t.replace(/(\d),(?=\d{3}\b)/g, '$1');
    return x === '' ? NaN : Number(x);
  };
  const good = names.map((_, c) => {
    let ok = 0;
    for (const r of body) if (Number.isFinite(num(r[c]))) ok++;
    return ok / body.length > 0.8;
  });
  const kept = names.map((_, c) => c).filter((c) => good[c]);
  if (kept.length < 2)
    throw new Error('I need at least two columns of numbers: something to predict and something to predict it from.');
  const goal = kept.includes(target) ? target : kept.at(-1);
  const use = kept.filter((c) => c !== goal);
  const clean = body.map((r) => kept.map((c) => num(r[c]))).filter((r) => r.every(Number.isFinite));
  const at = (c) => kept.indexOf(c);
  if (clean.length < 80)
    throw new Error(`Only ${clean.length} rows have a number in every column. I need at least 80.`);
  const y = Float64Array.from(clean, (r) => r[at(goal)]);
  const kinds = new Set(y);
  if (kinds.size < 2) throw new Error(`Every row has the same ${names[goal]}, so there’s nothing to learn.`);
  return {
    features: use.map((c) => names[c]),
    cols: use.map((c) => Float64Array.from(clean, (r) => r[at(c)])),
    y,
    target: names[goal],
    targets: kept.map((c) => ({ c, name: names[c] })),
    goal,
    skipped: body.length - clean.length,
    dropped: names.filter((_, c) => !good[c]),
    task: [...kinds].every((v) => v === 0 || v === 1) ? 'logloss' : 'squared',
  };
}
export const pickRows = (t, order) => ({
  cols: t.cols.map((c) => Float64Array.from(order, (i) => c[i])),
  y: Float64Array.from(order, (i) => t.y[i]),
});
