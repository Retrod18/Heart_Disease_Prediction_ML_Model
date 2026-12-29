import { T, $, $$, bars, scene, load, slider, syncOut, esc } from './lib.js';

const M = await load('model.json');
/* In this dataset class 1 is "healthy" and class 0 is "disease", so disease = 1 - P(class 1).
   The option lists follow the dataset's own coding. */
const F = {
  age: ['Age', 29, 77, 1, ' years'], sex: ['Sex', { 0: 'Female', 1: 'Male' }],
  cp: ['Chest pain', { 0: 'No chest pain', 1: 'Atypical angina', 2: 'Non-anginal pain', 3: 'Typical angina' }],
  trestbps: ['Resting blood pressure', 94, 200, 1, ' mmHg'], chol: ['Cholesterol', 126, 564, 1, ' mg/dL'],
  fbs: ['Fasting blood sugar', { 0: '120 mg/dL or less', 1: 'Over 120 mg/dL' }],
  restecg: ['Resting ECG', { 0: 'Enlarged left ventricle', 1: 'Normal', 2: 'ST-T abnormality' }],
  thalach: ['Highest heart rate reached', 71, 202, 1, ' bpm'], exang: ['Chest pain on exercise', { 0: 'No', 1: 'Yes' }],
  oldpeak: ['ST depression on exercise', 0, 6.2, 0.1, ''], slope: ['ST slope at peak', { 0: 'Falling', 1: 'Flat', 2: 'Rising' }],
  ca: ['Narrowed major vessels', 0, 3, 1, ''], thal: ['Blood flow scan', { 2: 'Normal', 1: 'Fixed defect', 3: 'Reversible defect' }],
};
const START = { age: 54, sex: 1, cp: 2, trestbps: 130, chol: 240, fbs: 0, restecg: 1, thalach: 150, exang: 0, oldpeak: 1, slope: 1, ca: 0, thal: 2 };
const PROFILES = { 'Starting profile': START, 'Fewer warning signs': { ...START, age: 44, sex: 0, thalach: 172, oldpeak: 0, slope: 2 }, 'More warning signs': { ...START, age: 62, cp: 0, thalach: 118, exang: 1, oldpeak: 2.6, ca: 2, thal: 3 } };

$('#controls').innerHTML = M.features.map((k) => {
  const [l, a, b, s, u] = F[k];
  return typeof a === 'object' ? `<div class="field"><label for="${k}">${l}</label><select id="${k}">${Object.entries(a).map(([v, t]) => `<option value="${v}">${esc(t)}</option>`).join('')}</select></div>` : slider(k, l, a, b, s, START[k], u);
}).join('');
$('#profiles').innerHTML = Object.keys(PROFILES).map((n) => `<button type="button" class="chip" aria-pressed="false">${n}</button>`).join('');
const x = { ...START };
export const disease = (v) => 1 - 1 / (1 + Math.exp(-(M.intercept + M.features.reduce((s, k, i) => s + M.coef[i] * v[k], 0))));

function show() {
  const p = disease(x);
  $('#risk').textContent = p > 0.99 ? 'Over 99%' : p < 0.01 ? 'Under 1%' : `${Math.round(p * 100)}%`;
  $('#riskword').textContent = `The model would label this profile “${p > 0.5 ? 'disease' : 'healthy'}”. This is not a diagnosis.`;
  const rows = M.features.map((k, i) => ({ label: F[k][0], value: -M.coef[i] * (x[k] - START[k]) })).filter((r) => Math.abs(r.value) > 0.005).sort((a, b) => Math.abs(b.value) - Math.abs(a.value));
  $('#why').innerHTML = '';
  if (rows.length) bars($('#why'), rows.map((r) => ({ ...r, text: `${r.value < 0 ? '−' : '+'}${Math.abs(r.value).toFixed(2)}`, tip: `${r.label}: shifts the model's score (log-odds) by ${r.value.toFixed(2)}` })), { diverge: true, max: Math.max(1, Math.abs(rows[0].value)) });
  else $('#why').innerHTML = '<li style="display:block;color:var(--muted)">Nothing yet. Change a measurement to see its effect.</li>';
  $$('#profiles .chip').forEach((c) => c.setAttribute('aria-pressed', String(M.features.every((k) => PROFILES[c.textContent][k] === x[k]))));
  ecg?.redraw();
}
const set = (v) => { Object.assign(x, v); for (const k of M.features) { const el = $(`#${k}`); el.value = x[k]; if (el.type === 'range') syncOut(el); } show(); };
$('#controls').addEventListener('input', (e) => { x[e.target.id] = Number(e.target.value); show(); });
$('#profiles').addEventListener('click', (e) => { if (PROFILES[e.target.textContent]) set(PROFILES[e.target.textContent]); });

/* ── hero: a drawn ECG trace that beats at the chosen heart rate ── */
const bump = (p, c, w, h) => h * Math.exp(-((p - c) ** 2) / (2 * w * w));
const beat = (p) => bump(p, 0.2, 0.025, 0.12) - bump(p, 0.335, 0.008, 0.14) + bump(p, 0.36, 0.011, 1) - bump(p, 0.388, 0.01, 0.28) + bump(p, 0.6, 0.045, 0.24);
const ecg = scene($('#scene'), (g, s) => {
  const wide = s.w > 800, mid = s.h * (wide ? 0.42 : 0.3), amp = s.h * (wide ? 0.27 : 0.17), len = wide ? 430 : 230;
  const speed = len * (x.thalach / 60) * 0.42, head = (s.t * speed + s.w * 0.86) % (s.w + 160);
  g.lineJoin = 'round';
  for (const [w, a] of [[16, 0.1], [7, 0.22], [2.6, 1]]) {
    g.lineWidth = w; g.strokeStyle = T.accent;
    for (let i = 0; i < 26; i++) {
      const x0 = (i / 26) * s.w, x1 = ((i + 1) / 26) * s.w, gone = (head - x1 + s.w + 160) % (s.w + 160);
      g.globalAlpha = a * Math.max(0.3, 1 - gone / s.w);
      g.beginPath();
      for (let n = 0; n <= 28; n++) { const X = x0 + ((x1 - x0) * n) / 28; const near = Math.max(0, 1 - Math.abs(X - s.px) / 180); const Y = mid - beat((((X % len) + len) % len) / len) * amp * (1 + near * 0.45); n === 0 ? g.moveTo(X, Y) : g.lineTo(X, Y); }
      g.stroke();
    }
  }
  g.globalAlpha = 1;
  if (head < s.w) { g.fillStyle = T.ink; g.beginPath(); g.arc(head, mid - beat((head % len) / len) * amp, 6, 0, 7); g.fill(); }
});
set({ ...START, exang: 1, oldpeak: 1.8, thalach: 138 }); // open on a changed profile, so the reasons are visible
