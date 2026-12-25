// The page: ask a boosted model for a price and take the answer apart, grow one, see the shape it learned, and catch it out.
import { $, h, clamp, still, onSeen, tip, lineChart, stage, tween, dropFile, load as fetchData } from './viz.js';
import {
  LOSSES,
  accuracy,
  auc,
  bestRound,
  explain,
  fit,
  gainImportance,
  leafOf,
  leaves,
  parseTable,
  pickRows,
  predict,
  questions,
  r2,
  random,
  rmse,
  shuffle,
  shuffleImportance,
} from './gboost.js';
import { animate, spring, stagger } from './vendor/motion.js';

const live = (globalThis.fxLive ||= {});
let heroReady;
live.ready = new Promise((r) => {
  heroReady = r;
});
const n0 = (v) => Math.round(v).toLocaleString('en-US');
const num = (v) =>
  v >= 1900 && v <= 2100 && Number.isInteger(v) ? String(v) : Math.abs(v) >= 1000 ? n0(v) : String(+v.toPrecision(3));
const pct = (v) => `${v < 0.1 || v > 0.9 ? (v * 100).toFixed(1) : Math.round(v * 100)}%`;
const plural = (n, one, many = `${one}s`) => `${n0(n)} ${n === 1 ? one : many}`;
const say = (el, ...p) => $(el).replaceChildren(...p.filter((x) => x !== null && x !== false && x !== undefined));
const hit = (t) => h('mark', {}, t);
const seg = (el, items, get, set) => {
  const draw = () =>
    $(el).replaceChildren(
      ...items().map(([v, t]) =>
        h(
          'button',
          {
            type: 'button',
            'aria-pressed': String(get() === v),
            onclick: () => {
              set(v);
              draw();
            },
          },
          t,
        ),
      ),
    );
  draw();
  return draw;
};
const NICE = {
  rooms: 'Rooms',
  area_m2: 'Area in m²',
  age_years: 'Age in years',
  km_to_centre: 'Kilometres to the centre',
  quality: 'Quality',
  reference_id: 'Reference number',
  price: 'price',
  tenure_months: 'Months as a customer',
  monthly_charge: 'Monthly charge',
  support_tickets: 'Support tickets',
  contract: 'Contract',
  autopay: 'Pays automatically',
  churned: 'leaving',
};
const CHOICES = { contract: ['Monthly', 'One year', 'Two years'], autopay: ['No', 'Yes'] };
const nice = (n) => NICE[n] || n;
const ASK = {
  rooms: (v) => `Does it have more than ${v} rooms?`,
  area_m2: (v) => `Is it bigger than ${v} m²?`,
  age_years: (v) => `Is it older than ${v} years?`,
  km_to_centre: (v) => `Is it more than ${v} km out?`,
  quality: (v) => `Is its quality above ${v}?`,
  reference_id: (v) => `Is the reference number above ${v}?`,
  tenure_months: (v) => `Have they stayed longer than ${v} months?`,
  monthly_charge: (v) => `Do they pay more than ${v} a month?`,
  support_tickets: (v) => `Have they raised more than ${v} tickets?`,
};

// ── tables ──
const TABLES = {
  housing: {
    name: 'House prices',
    start: { rooms: 4, area_m2: 110, age_years: 20, km_to_centre: 6, quality: 4, reference_id: 0 },
  },
  churn: {
    name: 'Customers who leave',
    start: { tenure_months: 5, monthly_charge: 85, support_tickets: 2, contract: 0, autopay: 0, reference_id: 0 },
  },
};
const split = fetchData('data/split.json');
async function table(id) {
  const T = TABLES[id];
  if (!T.t) {
    T.t = parseTable(await fetchData(`data/${id}.csv`, 'text'));
    const held = (await split)[id];
    const out = new Set(held);
    T.train = pickRows(
      T.t,
      [...T.t.y.keys()].filter((i) => !out.has(i)),
    );
    T.test = pickRows(T.t, held);
  }
  return T;
}
function ownTable(text, goal) {
  const t = parseTable(text, goal);
  const order = shuffle([...t.y.keys()], random(7)).slice(0, 15000);
  const cut = Math.floor(order.length * 0.7);
  return {
    name: 'Your table',
    own: true,
    text,
    t,
    train: pickRows(t, order.slice(0, cut)),
    test: pickRows(t, order.slice(cut)),
    start: Object.fromEntries(t.features.map((f, i) => [f, [...t.cols[i]].sort((a, b) => a - b)[t.y.length >> 1]])),
    rows: order.length,
  };
}

// ── the model on the page: the first two sections, the surface and the step sizes all use the same table ──
const RATES = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1];
const state = { T: null, m: null, x: [], id: 'housing' };
const settings = () => ({
  loss: state.T.t.task,
  rate: RATES[$('#rate').value],
  depth: Number($('#depth').value),
  minLeaf: Number($('#leaf').value),
  rounds: Number($('#rounds').value),
  patience: $('#stop').checked ? 20 : 0,
});
const yes = () => state.T.t.task === 'logloss';
const shown = (raw) => LOSSES[state.T.t.task].prediction(raw);
const tell = (v) => (yes() ? pct(v) : num(v));
const typical = (v) => (yes() ? v : Math.sqrt(2 * v)); // the squared loss is kept halved, so this is the root mean square miss
let growing = 0;
function regrow(first) {
  clearTimeout(growing);
  const o = settings();
  $('#rateV').textContent = `${o.rate} of it`;
  $('#depthV').textContent = o.depth;
  $('#leafV').textContent = o.minLeaf;
  $('#roundsV').textContent = o.patience ? `up to ${o.rounds}` : o.rounds;
  if (first) return grown(o);
  $('#grow').classList.add('busy');
  growing = setTimeout(() => grown(o), 90);
}
function grown(o) {
  state.m = fit(state.T.train.cols, state.T.train.y, o, state.T.test);
  $('#grow').classList.remove('busy');
  const n = state.m.trees.length;
  for (const id of ['upTo', 'which', 'shapeAt']) {
    const e = $(`#${id}`);
    e.max = String(n);
    e.value = String(id === 'which' ? Math.min(Number(e.value), n) : n);
  }
  drawLoss();
  ask();
  if (surf.ready) shapeUp();
  surf.dirty = true;
}
function use(T, id) {
  state.T = T;
  state.id = id;
  state.x = T.t.features.map((f) => T.start[f] ?? 0);
  const t = T.t;
  $('#tableSays').textContent =
    `${plural(t.y.length, 'row')}, ${plural(t.features.length, 'column')} to learn from.${T.own ? ` It’s read here in your browser and never uploaded.${t.dropped.length ? ` I set aside ${t.dropped.slice(0, 4).join(', ')}${t.dropped.length > 4 ? ' and others' : ''}: not numbers.` : ''}${t.skipped ? ` ${plural(t.skipped, 'row')} had a gap and ${t.skipped === 1 ? 'was' : 'were'} left out.` : ''}${T.rows < t.y.length ? ' It’s a big table, so I used 15,000 rows picked at random.' : ''}` : ' Generated for this project.'}`;
  $('#goalBox').hidden = !T.own;
  if (T.own) {
    $('#goal').replaceChildren(...t.targets.map((g) => h('option', { value: g.c, selected: g.c === t.goal }, g.name)));
  }
  $('#ask-h').textContent =
    id === 'housing'
      ? 'Price a house'
      : id === 'churn'
        ? 'Will this customer leave?'
        : `Ask your model about ${t.target}`;
  $('#askLead').textContent =
    id === 'housing'
      ? 'Set up a house. The model starts from the average price and corrects itself one small tree at a time.'
      : id === 'churn'
        ? 'Describe a customer. The model starts from the average chance of leaving and corrects itself one small tree at a time.'
        : 'Set each column. The model starts from the average and corrects itself one small tree at a time.';
  drawDials();
  fillAxes();
  regrow(true);
  $('#steps').dataset.stale = '1';
  stepsSoon();
}
const problem = (t) => {
  $('#problem').hidden = !t;
  $('#problem').textContent = t || '';
};
let own = null;
const drawTables = seg(
  '#tables',
  () => [...Object.entries(TABLES).map(([id, T]) => [id, T.name]), ...(own ? [['own', 'Your table']] : [])],
  () => state.id,
  async (id) => {
    problem('');
    state.id = id;
    use(id === 'own' ? own : await table(id), id);
  },
);
dropFile($('#drop'), $('#pick'), (text) => {
  try {
    own = ownTable(text);
    problem('');
    $('#leaf').value = String(Math.min(20, Math.max(1, Math.floor(own.train.y.length / 20))));
    use(own, 'own');
    drawTables();
  } catch (e) {
    problem(e.message);
  }
});
$('#goal').addEventListener('change', (e) => {
  try {
    own = ownTable(own.text, Number(e.target.value));
    problem('');
    use(own, 'own');
  } catch (err) {
    problem(err.message);
  }
});
for (const id of ['rate', 'depth', 'leaf', 'rounds', 'stop'])
  $(`#${id}`).addEventListener(id === 'stop' ? 'change' : 'input', () => {
    preset = '';
    drawPresets();
    regrow();
  });
let preset = 'Sensible';
const PRESETS = {
  Sensible: [2, 4, 20, 300],
  'One big tree': [7, 8, 1, 50],
  'Too eager': [6, 6, 5, 300],
  Timid: [0, 2, 20, 600],
};
const drawPresets = seg(
  '#presets',
  () => Object.keys(PRESETS).map((k) => [k, k]),
  () => preset,
  (k) => {
    preset = k;
    const [a, b, c, d] = PRESETS[k];
    $('#rate').value = a;
    $('#depth').value = b;
    $('#leaf').value = c;
    $('#rounds').value = d;
    $('#stop').checked = false;
    regrow();
  },
);

// ── ask ──
function drawDials() {
  $('#dials').replaceChildren(
    ...state.T.t.features.slice(0, 14).map((f, i) => {
      const all = state.T.t.cols[i];
      const kinds = [...new Set(all)].sort((a, b) => a - b);
      const o = [...all].sort((a, b) => a - b);
      const whole = kinds.every(Number.isInteger);
      const pick = CHOICES[f] || (kinds.length <= 3 ? kinds.map(String) : null);
      const id = `d${i}`;
      if (pick)
        return h(
          'div',
          { class: 'field' },
          h('label', { for: id }, nice(f)),
          h(
            'select',
            {
              id,
              onchange: (e) => {
                state.x[i] = kinds[e.target.selectedIndex];
                ask();
                redrawShape();
              },
            },
            kinds.map((k, j) => h('option', { selected: k === state.x[i] }, pick[j] ?? k)),
          ),
        );
      const lo = o[Math.floor(o.length * 0.005)];
      const hi = o[Math.floor(o.length * 0.995)];
      const step = whole ? 1 : Number(((hi - lo) / 100).toPrecision(1)) || 0.01;
      const out = h('output', {}, num(state.x[i]));
      return h(
        'div',
        { class: 'field' },
        h('label', { for: id }, `${nice(f)} `, out),
        h('input', {
          type: 'range',
          id,
          min: whole ? lo : Math.floor(lo / step) * step,
          max: hi,
          step,
          value: String(state.x[i]),
          oninput: (e) => {
            state.x[i] = Number(e.target.value);
            out.textContent = num(state.x[i]);
            ask();
            redrawShape();
          },
        }),
      );
    }),
  );
}
let runChart;
let was = null;
let stopTick = () => {};
function ask() {
  const { m, x, T } = state;
  const all = explain(m, x);
  const k = Math.min(Number($('#upTo').value), m.trees.length);
  const e = k === m.trees.length ? all : explain(m, x, k);
  const v = shown(e.raw);
  const run = all.run.map(shown);
  const last = m.trees.length;
  $('#upToV').textContent = `${k} of ${last}`;
  stopTick();
  const from = was ?? v;
  was = v;
  stopTick = tween((t) => {
    $('#price').textContent = tell(from + (v - from) * t);
  }, 260);
  $('#priceNote').textContent = yes()
    ? state.id === 'churn'
      ? 'chance of leaving'
      : `chance of ${T.t.target}`
    : state.id === 'housing'
      ? `is its price. The average house is ${num(m.base)}.`
      : `${T.t.target}. The average is ${num(m.base)}.`;
  const every = Math.max(1, Math.ceil(last / 150));
  const xs = run.map((_, i) => i).filter((i) => i % every === 0 || i === last);
  const o = {
    series: [{ name: 'Running guess', color: 'var(--c1)', x: xs, y: xs.map((i) => run[i]), width: 2.5 }],
    marks: k < last ? [{ x: k }] : [],
    dots: [{ x: k, y: run[k], color: 'var(--c1)', r: 5.5 }],
    x: { label: 'Trees added', fmt: n0, name: 'After tree' },
    y: { fmt: tell },
    height: 210,
    table: true,
    label: 'The guess after each tree',
  };
  runChart ? runChart.update(o) : (runChart = lineChart($('#runChart'), o));
  // each feature's share of the distance from the average
  const parts = T.t.features
    .map((f, i) => [f, e.share[i], x[i]])
    .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
    .slice(0, 8);
  const big = Math.max(...parts.map((p) => Math.abs(p[1])), 1e-9);
  const show = (f, v) => CHOICES[f]?.[v]?.toLowerCase() ?? num(v);
  $('#whyTitle').textContent = yes() ? 'What pushed the chance up or down' : 'What moved it from the average';
  if ($('#pushes').children.length !== parts.length)
    $('#pushes').replaceChildren(
      ...parts.map(() => h('div', { class: 'push' }, h('span', {}), h('i', {}, h('em', {})), h('b', {}))),
    );
  parts.forEach(([f, s, val], i) => {
    const row = $('#pushes').children[i];
    const em = row.querySelector('em');
    const w = (Math.abs(s) / big) * 50;
    row.className = `push ${s >= 0 ? 'up' : 'down'}`;
    row.firstChild.replaceChildren(nice(f), h('small', {}, show(f, val)));
    em.style.width = `${w}%`;
    em.style.left = s >= 0 ? '50%' : `${50 - w}%`;
    row.lastChild.textContent = yes()
      ? Math.abs(s) < 0.005
        ? 'nothing'
        : `${s > 0 ? 'up' : 'down'} ${Math.abs(s).toFixed(2)}`
      : `${s >= 0 ? '+' : '−'}${num(Math.abs(s))}`;
  });
  drawAsks();
}
$('#upTo').addEventListener('input', ask);
$('#which').addEventListener('input', () => drawAsks());
function drawAsks() {
  const { m, x, T } = state;
  const k = clamp(Number($('#which').value), 1, m.trees.length);
  const q = questions(m.trees[k - 1], x);
  const step = m.options.rate * q.value;
  $('#whichV').textContent = `${k} of ${m.trees.length}`;
  const word = (a) => {
    const f = T.t.features[a.feature];
    if (CHOICES[f]) {
      const c = CHOICES[f];
      const cut = Math.floor(a.threshold);
      return f === 'autopay'
        ? 'Do they pay automatically?'
        : `Is the contract longer than ${c[cut]?.toLowerCase() ?? cut}?`;
    }
    return ASK[f] ? ASK[f](num(a.threshold)) : `Is ${f} above ${num(a.threshold)}?`;
  };
  $('#asks').replaceChildren(
    ...(q.asked.length
      ? q.asked.map((a) => h('li', {}, h('span', {}, word(a)), h('b', {}, a.yes ? 'Yes' : 'No')))
      : [h('li', {}, h('span', {}, 'Nothing. It gives every row the same correction.'))]),
  );
  say(
    '#asksSay',
    `${plural(q.samples, 'row')} ended up here. The tree says move ${q.value >= 0 ? 'up' : 'down'} ${num(Math.abs(q.value))}, and we take ${m.options.rate} of it: `,
    hit(`${step >= 0 ? '+' : '−'}${num(Math.abs(step))}`),
    yes() ? ' on the log-odds scale.' : '.',
  );
}

// ── how the losses went ──
let lossChart;
function drawLoss() {
  const { m, T } = state;
  const best = bestRound(m);
  const n = m.trees.length;
  const every = Math.max(1, Math.ceil(n / 200));
  const xs = Array.from({ length: n }, (_, i) => i + 1).filter(
    (i) => i % every === 0 || i === n || i === 1 || i === best,
  );
  const y = (a) => xs.map((i) => typical(a[i - 1]));
  const low = typical(m.held[best - 1]);
  const end = typical(m.held.at(-1));
  const start = typical(LOSSES[m.options.loss].value(T.test.y, new Float64Array(T.test.y.length).fill(m.base)));
  const o = {
    series: [
      { name: 'Rows held back', color: 'var(--c2)', y: y(m.held), x: xs, width: 2.6 },
      { name: 'Rows it learned from', color: 'var(--c1)', y: y(m.train), x: xs },
    ],
    marks: [{ x: best, name: `best at ${best}` }],
    dots: [{ x: best, y: low, color: 'var(--c2)' }],
    x: { label: 'Trees', fmt: n0, name: 'Tree' },
    y: { fmt: num, zero: true },
    height: 300,
    table: true,
    label: 'Error on the rows it learned from and on the rows held back, after each tree',
  };
  lossChart ? lossChart.update(o) : (lossChart = lineChart($('#lossChart'), o));
  const worse = end / low - 1;
  const wasted = n - best;
  if (m.stopped)
    say(
      '#growSays',
      hit(`It stopped itself at tree ${n}`),
      `. The held-back rows were best served at tree ${best}, and 20 more trees didn’t help.`,
    );
  else if (worse > 0.01)
    say(
      '#growSays',
      'The held-back rows were best served at tree ',
      hit(String(best)),
      `. The ${plural(wasted, 'tree')} after that ${worse > 0.08 ? 'made it clearly worse: it was memorising.' : 'only polished what it had already seen.'}`,
    );
  else if (wasted < n * 0.06)
    say('#growSays', hit('It’s still improving'), ' at the last tree. Give it more trees or a bigger step.');
  else
    say(
      '#growSays',
      `It levels off around tree ${best}. `,
      hit('More trees wouldn’t hurt much'),
      ', and wouldn’t help either.',
    );
  const p = predict(m, T.test.cols);
  const rows = yes()
    ? [
        ['Right on held-back rows', pct(accuracy(T.test.y, p))],
        [
          'Always saying the usual answer',
          pct(Math.max(...[0, 1].map((k) => T.test.y.reduce((s, v) => s + (v === k ? 1 : 0), 0) / T.test.y.length))),
        ],
        ['Ranks a yes above a no', pct(auc(T.test.y, p))],
      ]
    : [
        ['Typical miss', num(rmse(T.test.y, p))],
        ['Always saying the average', num(start)],
        ['Differences explained', pct(Math.max(0, r2(T.test.y, p)))],
      ];
  $('#marks').replaceChildren(
    ...[...rows, ['Leaves in all', n0(m.trees.reduce((s, t) => s + leaves(t), 0))]].map(([k, v]) =>
      h('div', {}, h('dt', {}, k), h('dd', {}, v)),
    ),
  );
}

// ── the surface ──
const surf = { ready: false, dirty: true, n: 34, at: 300, goal: null, low: 0, high: 1, version: 0 };
function fillAxes() {
  const f = state.T.t.features;
  const pick = state.id === 'housing' ? [1, 3] : state.id === 'churn' ? [0, 1] : [0, Math.min(1, f.length - 1)];
  for (const [id, k] of [
    ['axX', pick[0]],
    ['axZ', pick[1]],
  ])
    $(`#${id}`).replaceChildren(...f.map((n, i) => h('option', { value: i, selected: i === k }, nice(n))));
}
const range = (i) => {
  const o = [...state.T.t.cols[i]].sort((a, b) => a - b);
  return [o[Math.floor(o.length * 0.01)], o[Math.floor(o.length * 0.99)]];
};
function shapeUp() {
  const { m, x } = state;
  const N = surf.n;
  const a = Number($('#axX').value);
  const b = Number($('#axZ').value);
  const [x0, x1] = range(a);
  const [z0, z1] = range(b);
  const upTo = Math.min(Number($('#shapeAt').value), m.trees.length);
  const rows = [];
  $('#shapeAtV').textContent = upTo;
  for (let j = 0; j < N; j++)
    for (let i = 0; i < N; i++) {
      const r = [...x];
      r[a] = x0 + ((x1 - x0) * i) / (N - 1);
      if (b !== a) r[b] = z0 + ((z1 - z0) * j) / (N - 1);
      rows.push(r);
    }
  const at = (k) =>
    rows.map((r) => {
      let s = m.base;
      for (let t = 0; t < k; t++) s += m.options.rate * leafOf(m.trees[t], r).value;
      return shown(s);
    });
  const key = [state.m.trees.length, m.options.rate, m.options.depth, m.options.minLeaf, a, b, x.join(), state.id].join(
    '|',
  );
  if (key !== surf.key) {
    const full = at(m.trees.length);
    surf.key = key;
    surf.low = yes() ? 0 : Math.min(...full, m.base);
    surf.high = yes() ? 1 : Math.max(...full, m.base);
  }
  surf.goal = at(upTo);
  surf.names = [nice(state.T.t.features[a]), nice(state.T.t.features[b])];
  surf.ends = [x0, x1, z0, z1];
  surf.version++;
  surf.dirty = false;
  view?.wake();
}
let view;
let playing = null;
const redrawShape = () => {
  if (surf.ready) shapeUp();
  else surf.dirty = true;
};
for (const id of ['axX', 'axZ', 'shapeAt'])
  $(`#${id}`).addEventListener('input', () => {
    if (id === 'shapeAt') playing?.();
    shapeUp();
  });
$('#playShape').addEventListener('click', () => {
  playing?.();
  const n = state.m.trees.length;
  const run = tween(
    (t) => {
      $('#shapeAt').value = String(Math.round(n * t * t));
      shapeUp();
    },
    6500,
    (t) => t,
  );
  playing = () => {
    run();
    playing = null;
  };
});
const makeSurface = () =>
  stage(
    $('#surface'),
    ({ THREE, root, colour, label }) => {
      const N = surf.n;
      const W = 6.4;
      const D = 6.4;
      const H = 2.7;
      const ink = colour('--w-ink');
      const low = colour('--c1');
      const high = colour('--c2');
      const pale = colour('--w-panel');
      const tone = new THREE.Color();
      const mid = pale.clone().lerp(ink, 0.12);
      // flat-topped steps read as steps: every cell keeps its own four corners
      const cells = (N - 1) * (N - 1);
      const pos = new Float32Array(cells * 12);
      const col = new Float32Array(cells * 12);
      const idx = [];
      const X = (i) => (i / (N - 1) - 0.5) * W;
      const Z = (j) => (0.5 - j / (N - 1)) * D;
      let c = 0;
      for (let j = 0; j < N - 1; j++)
        for (let i = 0; i < N - 1; i++, c++) {
          [
            [i, j],
            [i + 1, j],
            [i, j + 1],
            [i + 1, j + 1],
          ].forEach(([a, b], k) => {
            pos[(c * 4 + k) * 3] = X(a);
            pos[(c * 4 + k) * 3 + 2] = Z(b);
          });
          idx.push(c * 4, c * 4 + 1, c * 4 + 2, c * 4 + 1, c * 4 + 3, c * 4 + 2);
        }
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
      g.setAttribute('color', new THREE.BufferAttribute(col, 3));
      g.setIndex(idx);
      const mesh = new THREE.Mesh(
        g,
        new THREE.MeshLambertMaterial({
          vertexColors: true,
          side: THREE.DoubleSide,
          polygonOffset: true,
          polygonOffsetFactor: 1,
          polygonOffsetUnits: 1,
        }),
      );
      mesh.frustumCulled = false;
      root.add(mesh);
      const li = [];
      for (let j = 0; j < N; j++)
        for (let i = 0; i < N; i++) {
          if (i < N - 1) li.push(j * N + i, j * N + i + 1);
          if (j < N - 1) li.push(j * N + i, (j + 1) * N + i);
        }
      const lp = new Float32Array(N * N * 3);
      const lg = new THREE.BufferGeometry();
      for (let j = 0; j < N; j++)
        for (let i = 0; i < N; i++) {
          lp[(j * N + i) * 3] = X(i);
          lp[(j * N + i) * 3 + 2] = Z(j);
        }
      lg.setAttribute('position', new THREE.BufferAttribute(lp, 3));
      lg.setIndex(li);
      const wires = new THREE.LineSegments(
        lg,
        new THREE.LineBasicMaterial({ color: ink, transparent: true, opacity: 0.2 }),
      );
      wires.frustumCulled = false;
      root.add(wires);
      const floor = new THREE.LineSegments(
        new THREE.EdgesGeometry(new THREE.BoxGeometry(W, H, D)),
        new THREE.LineBasicMaterial({ color: ink, transparent: true, opacity: 0.18 }),
      );
      floor.position.y = H / 2;
      root.add(floor);
      root.position.y = -H / 2;
      const tags = Array.from({ length: 8 }, () => label('', 'soft'));
      const now = new Float32Array(N * N);
      let seen = -1;
      let begun = false;
      return {
        frame(t, dt) {
          if (!surf.goal) return false;
          const span = surf.high - surf.low || 1;
          const k = still() || !begun ? 1 : 1 - Math.exp(-dt * 9);
          let far = 0;
          begun = true;
          for (let i = 0; i < now.length; i++) {
            const d = ((surf.goal[i] - surf.low) / span) * H - now[i];
            far = Math.max(far, Math.abs(d));
            now[i] += d * k;
            lp[i * 3 + 1] = now[i] + 0.004;
          }
          const put = (v, i, k2) => {
            pos[(v * 4 + k2) * 3 + 1] = now[i];
            const u = now[i] / H;
            tone.copy(mid).lerp(u < 0.5 ? low : high, Math.min(1, Math.abs(u - 0.5) * 1.9));
            col.set([tone.r, tone.g, tone.b], (v * 4 + k2) * 3);
          };
          for (let j = 0, v = 0; j < N - 1; j++)
            for (let i = 0; i < N - 1; i++, v++) {
              put(v, j * N + i, 0);
              put(v, j * N + i + 1, 1);
              put(v, (j + 1) * N + i, 2);
              put(v, (j + 1) * N + i + 1, 3);
            }
          g.attributes.position.needsUpdate =
            g.attributes.color.needsUpdate =
            lg.attributes.position.needsUpdate =
              true;
          g.computeVertexNormals();
          if (seen !== surf.version) {
            seen = surf.version;
            const [a0, a1, b0, b1] = surf.ends;
            [
              [surf.names[0], 0, 0, D / 2 + 0.75],
              [num(a0), -W / 2 + 0.35, 0, D / 2 + 0.4],
              [num(a1), W / 2, 0, D / 2 + 0.3],
              [surf.names[1], -W / 2 - 0.85, -0.1, 0.2],
              [num(b0), -W / 2 - 0.4, 0, D / 2 - 0.45],
              [num(b1), -W / 2 - 0.2, -0.3, -D / 2 + 0.2],
              [tell(surf.low), -W / 2 - 0.4, 0.22, -D / 2],
              [tell(surf.high), -W / 2 - 0.4, H, -D / 2],
            ].forEach(([w, ...p], i) => {
              tags[i].text(w);
              tags[i].set(...p);
            });
          }
          return far > 0.003;
        },
        pick(ray, e) {
          if (!ray || !surf.goal) return tip.hide();
          const q = ray.intersectObject(mesh)[0];
          if (!q) return tip.hide();
          const i = clamp(Math.round((q.point.x / W + 0.5) * (N - 1)), 0, N - 1);
          const j = clamp(Math.round((0.5 - q.point.z / D) * (N - 1)), 0, N - 1);
          const [a0, a1, b0, b1] = surf.ends;
          tip.show(e.clientX, e.clientY, tell(surf.goal[j * N + i]), [
            { value: num(a0 + ((a1 - a0) * i) / (N - 1)), label: surf.names[0] },
            { value: num(b0 + ((b1 - b0) * j) / (N - 1)), label: surf.names[1] },
          ]);
        },
      };
    },
    { distance: 13.4, pitch: 0.46, yaw: -0.62, minPitch: 0.1, maxPitch: 1.3, sway: 0.07, fov: 34, lift: 0.03 },
  );

// ── five sizes of step ──
let stepChart;
let stepsNear = false;
async function drawSteps() {
  if (!stepsNear || !$('#steps').dataset.stale) return;
  delete $('#steps').dataset.stale;
  const T = state.T;
  const rates = [0.02, 0.05, 0.1, 0.3, 1];
  const runs = [];
  $('#steps').classList.add('busy');
  for (const rate of rates) {
    await new Promise((r) => setTimeout(r, 0));
    if (state.T !== T) {
      $('#steps').dataset.stale = '1';
      return drawSteps();
    }
    runs.push(fit(T.train.cols, T.train.y, { loss: T.t.task, rate, rounds: 300 }, T.test));
  }
  const xs = Array.from({ length: 151 }, (_, i) => Math.max(1, i * 2));
  const ys = runs.map((m) => xs.map((i) => typical(m.held[i - 1])));
  const best = runs.map((m) => {
    const r = bestRound(m);
    return [r, typical(m.held[r - 1])];
  });
  const top = Math.min(...best.map((b) => b[1]));
  const win = best.findIndex((b) => b[1] === top);
  const worst = best.at(-1);
  const lift = [46, 60, 74, 87, 100];
  const cap = typical(LOSSES[T.t.task].value(T.test.y, new Float64Array(T.test.y.length).fill(runs[0].base)));
  const o = {
    series: rates.map((r, i) => ({
      name: r === 1 ? 'All of it' : `${r} of it`,
      color: `color-mix(in oklab, var(--accent) ${lift[i]}%, var(--w-panel))`,
      y: ys[i].map((v) => Math.min(v, cap * 1.25)),
      x: xs,
      width: i === win ? 3.2 : 2,
    })),
    dots: best.map(([r, v], i) => ({
      x: r,
      y: v,
      color: `color-mix(in oklab, var(--accent) ${lift[i]}%, var(--w-panel))`,
      r: i === win ? 6 : 4,
    })),
    x: { label: 'Trees', fmt: n0, name: 'Tree' },
    y: { fmt: num, domain: [top * 0.96, cap * 1.02] },
    height: 320,
    table: true,
    label: 'Error on held-back rows for five sizes of step',
  };
  stepChart ? stepChart.update(o) : (stepChart = lineChart($('#stepChart'), o));
  $('#steps').classList.remove('busy');
  const name = (i) => (rates[i] === 1 ? 'taking all of each correction' : `taking ${rates[i]} of each correction`);
  say(
    '#stepSays',
    'The lowest error comes from ',
    hit(name(win)),
    `, at tree ${best[win][0]}. `,
    win === 4
      ? 'On this table the biggest step wins. It can happen when the pattern is simple.'
      : `Taking all of it was at its best after ${plural(worst[0], 'tree')}${typical(runs[4].held.at(-1)) > worst[1] * 1.03 ? ' and got worse from there.' : ' and never caught up.'}`,
  );
}
const stepsSoon = () => {
  clearTimeout(stepsSoon.t);
  stepsSoon.t = setTimeout(drawSteps, 250);
};

// ── the random column ──
const trap = { kind: 'over', on: 'new', cache: {} };
async function drawNoise() {
  const T = await table('churn');
  const over = trap.kind === 'over';
  const key = `${trap.kind}${trap.on}`;
  $('#noise').classList.add('busy');
  await new Promise((r) => setTimeout(r, 30));
  const m = (trap.cache[trap.kind] ??= fit(
    T.train.cols,
    T.train.y,
    over ? { loss: 'logloss', depth: 6, minLeaf: 2, lambda: 0 } : { loss: 'logloss', rounds: 85 },
  ));
  const D = trap.on === 'new' ? T.test : T.train;
  const harm = (trap.cache[key] ??= shuffleImportance(m, D.cols, D.y, 4));
  if (key !== `${trap.kind}${trap.on}`) return;
  const gain = gainImportance(m);
  const sum = harm.reduce((a, b) => a + b, 0) || 1;
  const rows = T.t.features.map((f, i) => ({ f, g: gain[i], s: harm[i] / sum })).sort((a, b) => b.g - a.g);
  const big = Math.max(...rows.flatMap((r) => [r.g, r.s]));
  const place = rows.findIndex((r) => r.f === 'reference_id');
  const bad = rows[place];
  const words = ['first', 'second', 'third', 'fourth', 'fifth', 'last'];
  $('#noise').classList.remove('busy');
  $('#pairs').replaceChildren(
    h(
      'div',
      { class: 'pair head' },
      h('span', {}),
      h('span', {}, h('i', { style: { background: 'var(--c1)' } }), 'What the model says it relied on'),
      h('span', {}, h('i', { style: { background: 'var(--c2)' } }), 'What breaks when it’s shuffled'),
    ),
    ...rows.map((r) =>
      h(
        'div',
        { class: `pair${r.f === 'reference_id' ? ' trap' : ''}` },
        h('span', {}, nice(r.f), r.f === 'reference_id' && h('small', {}, 'random numbers')),
        ...[
          [r.g, 'var(--c1)'],
          [r.s, 'var(--c2)'],
        ].map(([v, c]) =>
          h(
            'span',
            {},
            h('i', { class: 'track' }, h('em', { style: { width: `${(100 * v) / big}%`, background: c } })),
            h('b', {}, pct(v)),
          ),
        ),
      ),
    ),
  );
  if (!still())
    animate(
      [...document.querySelectorAll('#pairs em')],
      { transform: ['scaleX(0)', 'scaleX(1)'] },
      { type: spring, bounce: 0.1, duration: 0.6, delay: stagger(0.025) },
    );
  const beats = rows.slice(place + 1).map((r) => nice(r.f).replace(/^./, (l) => l.toLowerCase()));
  if (trap.on === 'old' && bad.s > 0.02)
    say(
      '#noiseSays',
      'Tested on the customers it trained on, the random numbers look ',
      hit(`worth ${pct(bad.s)}`),
      '. The model memorised them, so losing them hurts. Always test on rows it hasn’t seen.',
    );
  else
    say(
      '#noiseSays',
      'By its own account the random numbers come ',
      hit(`${words[place]} of six`),
      beats.length && over ? `, ahead of the ${beats[0]}. ` : '. ',
      bad.s < 0.01 ? 'Shuffle them and nothing breaks.' : `Shuffling them costs ${pct(bad.s)}.`,
      over ? null : ' A careful model hardly touches them.',
    );
}
seg(
  '#kind',
  () => [
    ['over', 'Overgrown'],
    ['care', 'Careful'],
  ],
  () => trap.kind,
  (v) => {
    trap.kind = v;
    drawNoise();
  },
);
seg(
  '#on',
  () => [
    ['new', 'New customers'],
    ['old', 'The ones it trained on'],
  ],
  () => trap.on,
  (v) => {
    trap.on = v;
    drawNoise();
  },
);

// ── go ──
use(await table('housing'), 'housing');
drawTables();
{
  // the hero climbs with the model from the first section
  const T = state.T;
  const m = state.m;
  const R = 300;
  const n = T.test.y.length;
  const y = T.test.y;
  const order = [...y].sort((a, b) => a - b);
  const lo = order[Math.floor(n * 0.005)];
  const hi = order[Math.floor(n * 0.985)];
  const at = new Float32Array((R + 1) * n);
  const raw = new Float64Array(n).fill(m.base);
  const area = T.test.cols[1];
  const a0 = Math.min(...area);
  const a1 = Math.max(...area);
  const miss = [];
  const share = [];
  const u = (v) => clamp((v - lo) / (hi - lo), -0.02, 1.04);
  for (let r = 0; r <= R; r++) {
    if (r)
      for (let i = 0; i < n; i++)
        raw[i] +=
          m.options.rate *
          leafOf(
            m.trees[r - 1],
            T.test.cols.map((c) => c[i]),
          ).value;
    for (let i = 0; i < n; i++) at[r * n + i] = u(raw[i]);
    miss.push(rmse(y, raw));
    share.push(Math.max(0, r2(y, raw)));
  }
  live.houses = {
    n,
    rounds: R,
    x: Float32Array.from(y, u),
    z: Float32Array.from(area, (v) => (v - a0) / (a1 - a0)),
    at,
  };
  let told = -1;
  live.at = (r) => {
    if (r === told) return;
    told = r;
    $('#hTrees').textContent = r;
    $('#hMiss').textContent = n0(miss[r]);
    $('#hShare').textContent = `${Math.round(share[r] * 100)}%`;
  };
  live.at(still() ? R : 0);
  if (still()) live.hold = R;
  const acts = [
    ['Watch it learn', undefined],
    ['1 tree', 1],
    ['20 trees', 20],
    ['100 trees', 100],
  ];
  $('#hActs').replaceChildren(
    ...acts.map(([t, v], i) =>
      h(
        'button',
        {
          type: 'button',
          class: 'fx-act',
          'aria-pressed': String(i === 0),
          onclick: (e) => {
            live.hold = v;
            if (v === undefined) live.restart = true;
            else if (still()) live.at(v);
            for (const b of $('#hActs').children) b.setAttribute('aria-pressed', String(b === e.currentTarget));
          },
        },
        t,
      ),
    ),
  );
  heroReady();
}
onSeen($('#surface'), () => {
  surf.ready = true;
  shapeUp();
  view = makeSurface();
});
new IntersectionObserver(
  ([e]) => {
    stepsNear = e.isIntersecting;
    if (stepsNear) drawSteps();
  },
  { rootMargin: '500px' },
).observe($('#steps'));
onSeen($('#pairs'), drawNoise);
