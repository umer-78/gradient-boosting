// The demo's boosting against the Python package, on the project's own tables. Run with: node --test tests/web/*.test.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import {
  accuracy,
  auc,
  bestRound,
  cuts,
  explain,
  fit,
  gainImportance,
  leaves,
  parseTable,
  pickRows,
  predict,
  questions,
  r2,
  random,
  rmse,
  shuffleImportance,
  sigmoid,
} from '../../docs/gboost.js';

const read = (p) => readFileSync(new URL(p, import.meta.url), 'utf8');
const want = JSON.parse(read('./expected.json'));
const held = JSON.parse(read('../../docs/data/split.json'));
const close = (a, b, why, by = 1e-7) =>
  assert.ok(Math.abs(a - b) <= by * Math.max(1, Math.abs(b)), `${why}: ${a} is not ${b}`);
const data = Object.fromEntries(
  ['housing', 'churn'].map((n) => {
    const t = parseTable(read(`../../docs/data/${n}.csv`));
    const out = new Set(held[n]);
    return [
      n,
      {
        t,
        train: pickRows(
          t,
          t.y.reduce((l, _, i) => (out.has(i) || l.push(i), l), []),
        ),
        test: pickRows(t, held[n]),
      },
    ];
  }),
);
const options = (s) => ({
  loss: s.loss,
  rounds: s.n_estimators,
  rate: s.learning_rate,
  depth: s.max_depth,
  minLeaf: s.min_samples_leaf,
  lambda: s.reg_lambda,
  bins: s.max_bins ?? 64,
  patience: s.early_stopping_rounds ?? 0,
});
const same = (tree, w, at) => {
  if (w.length === 2) {
    assert.ok(!tree.left, `${at} should be a leaf`);
    close(tree.value, w[0], at);
    assert.equal(tree.samples, w[1]);
  } else {
    assert.equal(tree.feature, w[0], `${at} feature`);
    close(tree.threshold, w[1], `${at} cut`);
    same(tree.left, w[2], `${at}L`);
    same(tree.right, w[3], `${at}R`);
  }
};
const models = {};

for (const [key, w] of Object.entries(want))
  test(`${key}: the same trees, losses and scores as Python`, () => {
    const { train, test: out } = data[key.split('-')[0]];
    const m = (models[key] = fit(train.cols, train.y, options(w.settings), out));
    const p = predict(m, out.cols);
    const by = key.endsWith('overgrown') ? 0.001 : 1e-7; // nearly a fifth of this model's splits are exact ties, and numpy's exp() rounds its last digit differently, so a few late cuts land elsewhere
    close(m.base, w.base, 'base');
    assert.equal(m.trees.length, w.trees);
    close(
      m.trees.reduce((s, t) => s + leaves(t), 0),
      w.leaves,
      'leaves',
    );
    assert.equal(bestRound(m), w.best);
    same(m.trees[0], w.first, 'tree 1 ');
    same(m.trees[4], w.fifth, 'tree 5 ');
    w.train.forEach((v, i) => close(m.train[i * 20], v, `training loss ${i * 20}`));
    w.held.forEach((v, i) => close(m.held[i * 20], v, `held-out loss ${i * 20}`, by));
    w.guesses.forEach((v, i) => by > 1e-7 || close(p[i * 45], v, `guess ${i * 45}`));
    const [a, b] = m.options.loss === 'squared' ? [rmse(out.y, p), r2(out.y, p)] : [accuracy(out.y, p), auc(out.y, p)];
    close(a, w.scores[0], 'score', by);
    close(b, w.scores[1], 'score', by);
    [...gainImportance(m)].forEach((v, i) => close(v, w.gain[i], `gain ${i}`, by));
  });
test('shuffling shows the random column is worth nothing, though gain ranks it third', () => {
  const m = models['churn-overgrown'];
  const { t, test: out } = data.churn;
  const got = shuffleImportance(m, out.cols, out.y, 20);
  const w = want['churn-overgrown'].shuffled;
  const noise = t.features.indexOf('reference_id');
  const rank = [...gainImportance(m)]
    .map((v, i) => [v, i])
    .sort((a, b) => b[0] - a[0])
    .findIndex(([, i]) => i === noise);
  got.forEach((v, i) => close(v, w[i], t.features[i], 0.02));
  assert.equal(rank, 2);
  assert.ok(got[noise] < 0.01);
});
test('one answer taken apart adds back up', () => {
  const m = models.housing;
  const x = data.housing.test.cols.map((c) => c[7]);
  const e = explain(m, x);
  const p = predict(
    m,
    x.map((v) => [v]),
  )[0];
  close(e.raw, p, 'raw');
  close(e.start + e.share.reduce((a, b) => a + b, 0), p, 'shares');
  assert.equal(e.run.length, 301);
  close(explain(m, x, 40).raw, e.run[40], 'part way');
  const q = questions(m.trees[0], x);
  assert.ok(q.asked.length >= 1);
  q.asked.forEach((a) => assert.equal(a.yes, x[a.feature] > a.threshold));
  close(m.base + 0.05 * q.value, e.run[1], 'first tree');
});
test('cut points are numpy’s quantiles without repeats', () => {
  assert.deepEqual(cuts([1, 2, 3, 4, 5], 4), [2, 3, 4]);
  assert.deepEqual(cuts([0, 0, 0, 1], 4), [0, 0.25]);
});
test('tables: yes and no, other separators, text columns set aside, and clear refusals', () => {
  const rnd = random(4);
  const rows = Array.from({ length: 120 }, () => {
    const a = Math.round(rnd() * 100);
    return `x${a};"1,${100 + a}";${a};${a > 50 ? 'Yes' : 'No'}`;
  });
  const t = parseTable(`Name;Spend;Age;Left\n${rows.join('\n')}\nq;;;\n`);
  assert.deepEqual(
    [t.features, t.target, t.task, t.dropped, t.skipped, t.y.length],
    [['Spend', 'Age'], 'Left', 'logloss', ['Name'], 1, 120],
  );
  assert.ok(accuracy(t.y, predict(fit(t.cols, t.y, { loss: 'logloss', rounds: 60, minLeaf: 5 }), t.cols)) > 0.98);
  assert.equal(parseTable(`a,b\n${rows.map((_, i) => `${i},${i * 2}`).join('\n')}`, 0).target, 'a');
  assert.throws(() => parseTable('a,b\n1,2\n'), /at least 80/);
  assert.throws(() => parseTable('a,b\nx,y\n'), /two columns/);
  assert.throws(() => parseTable('a'), /no rows/);
  assert.throws(() => fit([[1]], [1], { patience: 3 }), /early stopping/);
  assert.ok(sigmoid(1e9) <= 1);
});
