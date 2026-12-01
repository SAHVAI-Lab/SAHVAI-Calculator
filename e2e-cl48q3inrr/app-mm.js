// SAHVAI-MM, step 4 of the end-to-end pipeline (internal deployment package): the AI hemorrhage volumes from SAHVAI Web
// (passed on by SAHVAI Web or SAHVAI 3D-4D), with age and GCS, feed the eSAH score, its DCI subscore, CHESS and NLR.
import { scoreAll } from './lib/scores.js';
import { receivedHandoff, pipelineBanner } from './lib/handoff.js';

const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const mL = v => v == null ? '–' : v < 10 ? v.toFixed(2) : v.toFixed(1);
const IVH_MIN = 0.5;   // mL of AI intraventricular blood that ticks the CHESS IVH item (the user can change it)

let vols = null, from = null;   // AI volumes {SAH, IPH, IVH, total} and the hand-off they came with

for (let g = 15; g >= 3; g--) $('gcs').insertAdjacentHTML('beforeend', `<option value="${g}">${g}</option>`);

function inputs() {
  const num = id => { const v = parseFloat($(id).value); return isFinite(v) ? v : null; };
  const src = document.querySelector('input[name=src]:checked').value;
  const sahv = src === 'ai' ? (vols ? vols.SAH : null) : num('abc2');
  return { age: num('age'), gcs: num('gcs'), sahv, sahv_source: src === 'ai' ? 'AI SAH volume (SAHVAI Web; all subarachnoid blood)' : 'ABC/2 cisternal SAHV (manual)',
    hh: parseInt($('hh').value), posterior: $('loc').value === 'posterior', hydro: $('hydro').checked, ivh: $('ivh').checked, infarct: $('infarct').checked,
    neut: num('neut'), lymph: num('lymph') };
}

function renderVols() {
  const card = (k, val, sub, c, cls = '') => `<div class="vol ${cls}" style="--c:${c}"><div class="k">${k}</div><div class="v">${mL(val)} <small>mL</small></div><div class="s">${sub}</div></div>`;
  $('vols').innerHTML = vols
    ? card('SAH', vols.SAH, 'subarachnoid (AI)', 'var(--sah)') + card('IPH', vols.IPH, 'intraparenchymal (AI)', 'var(--iph)') +
      card('IVH', vols.IVH, 'intraventricular (AI)', 'var(--ivh)') + card('Total blood', vols.total, from && from.label ? esc(from.label) : 'SAH + IPH + IVH', 'var(--mayo-blue)', 'total')
    : `<p class="small mm-novol">No AI volumes on this page yet: run a scan through <a href="headsup.html">HEADS-UP</a> or <a href="index.html">SAHVAI Web</a> and continue to step 4, or enter the ABC/2 cisternal SAHV below.</p>`;
  $('aiSah').textContent = vols ? mL(vols.SAH) : '–';
  const ai = document.querySelector('input[name=src][value=ai]');
  ai.disabled = !vols;
  if (!vols) document.querySelector('input[name=src][value=abc2]').checked = true;
}

function update() {
  const x = inputs(), r = scoreAll(x);
  const tone = p => p == null ? '' : p >= 50 ? 'hi' : p >= 25 ? 'mid' : 'lo';
  const box = (title, big, sub, p, extra = '') => `<div class="mm-res ${tone(p)}"><div class="k">${title}</div><div class="v">${big}</div><div class="s">${sub}</div>${extra}</div>`;
  const need = what => `<span class="small">enter ${what}</span>`;
  const e = r.esah, d = r.dci, c = r.chess, n = r.nlr;
  $('out').innerHTML = `<div class="mm-res-grid">
    ${box('eSAH score', e ? `${e.score}<small>/5</small>` : '–', e ? `age ${e.points.age} + GCS ${e.points.gcs} + SAHV ${e.points.sahv} points` : need('age, GCS and SAHV'), null)}
    ${box('Unfavourable outcome', e ? `${e.unfavorable_pct}%` : '–', e ? `discharge mRS 4–6, observed at eSAH ${e.score} (n = ${e.n})` : '', e && e.unfavorable_pct)}
    ${box('In-hospital mortality', e ? `${e.mortality_pct}%` : '–', e ? `observed at eSAH ${e.score} (n = ${e.n})` : '', e && e.mortality_pct)}
    ${box('DCI (eSAH subscore)', d ? `${d.dci_pct}%` : '–', d ? `subscore ${d.subscore}/4 (GCS + SAHV points), observed (n = ${d.n})` : need('GCS and SAHV'), d && d.dci_pct)}
    ${box('CHESS shunt risk', c ? `${c.shunt_pct}%` : '–', c ? `CHESS ${c.score}/8 (estimate)` : '', c && c.shunt_pct)}
    ${box('NLR DCI risk', n ? `${n.dci_pct}%` : '–', n ? `NLR ${n.nlr.toFixed(2)}${n.above_cutoff ? ' (above 12.03)' : ''} (estimate)` : need('blood counts'), n && n.dci_pct)}
  </div>
  <div class="mm-overall ${r.overall ? r.overall.toLowerCase() : ''}"><b>Overall: ${r.overall || '–'}</b>${r.recommendation ? ` · ${esc(r.recommendation)}` : ''}</div>
  <p class="small">SAHV for eSAH: ${x.sahv == null ? '–' : mL(x.sahv) + ' mL'} · ${esc(x.sahv_source)}${x.sahv != null && document.querySelector('input[name=src]:checked').value === 'ai' ? ' — the eSAH cut-offs were derived on cisternal SAHV' : ''}.</p>`;
  return { x, r };
}

$('dl').onclick = () => {
  const { x, r } = update();
  const rep = { tool: 'SAHVAI-MM (end-to-end pipeline step 4, internal package)', created: new Date().toISOString(), scan: from ? from.label || null : null,
    ai_volumes_ml: vols, inputs: x, results: r, headsup: from && from.summary ? from.summary : null,
    sources: { esah: 'Sharma et al., Sci Rep 2024;14:30753 (Tables 3-5); de Oliveira Souza et al., Sci Rep 2026;16:4218', chess_nlr: 'percentages as on the public SAHVAI-MM tab; not yet checked against the source papers' },
    note: 'Research use only. Not a medical device.' };
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(rep, null, 2)], { type: 'application/json' }));
  a.download = 'sahvai-mm-report.json'; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 2000);
};

document.querySelectorAll('#mm input, #mm select').forEach(el => el.addEventListener(el.type === 'checkbox' || el.type === 'radio' || el.tagName === 'SELECT' ? 'change' : 'input', update));
$('abc2').addEventListener('focus', () => { document.querySelector('input[name=src][value=abc2]').checked = true; update(); });

renderVols(); update();

receivedHandoff().then(h => {
  if (!h || !h.volumes) return;
  from = h; vols = h.volumes;
  document.querySelector('input[name=src][value=ai]').checked = true;
  $('mm').before(pipelineBanner(h, 'mm', 'done'));
  if (h.age != null && !$('age').value) { $('age').value = h.age; $('ageNote').textContent = `Age ${h.age} from the DICOM header; correct it if needed.`; }
  if (vols.IVH >= IVH_MIN) { $('ivh').checked = true; $('ivhNote').textContent = `(ticked: AI IVH ${mL(vols.IVH)} mL)`; }
  else $('ivhNote').textContent = `(AI IVH ${mL(vols.IVH)} mL)`;
  renderVols(); update();
});

