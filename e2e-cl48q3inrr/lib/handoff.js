// Hand-off of a scan between SAHVAI Web tools (same origin): HEADS-UP stores the scan the user gave it
// (the original files, or a demo case URL) plus its findings in IndexedDB, then opens a segmentation tool
// with ?handoff=<id>. The tool reads the entry and runs the scan as if it had been dropped there.
// Nothing leaves the browser.

const DB = 'sahvai-handoff', STORE = 'scans', MAX_AGE = 24 * 3600 * 1000;

function db() {
  return new Promise((res, rej) => {
    const r = indexedDB.open(DB, 1);
    r.onupgradeneeded = () => r.result.createObjectStore(STORE);
    r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error);
  });
}
function tx(mode, fn) {
  return db().then(d => new Promise((res, rej) => {
    const t = d.transaction(STORE, mode), out = fn(t.objectStore(STORE));
    t.oncomplete = () => { d.close(); res(out && 'result' in out ? out.result : undefined); };
    t.onerror = () => { d.close(); rej(t.error); };
  }));
}

// entry: { files: File[] } or { demo: url, demoName }, plus { from, summary, note }
export async function putHandoff(entry) {
  const id = Date.now().toString(36) + Math.random().toString(36).slice(2, 7);
  await tx('readwrite', s => {
    const c = s.openCursor();   // drop entries older than a day
    c.onsuccess = () => { const k = c.result; if (!k) return; if (Date.now() - (k.value.created || 0) > MAX_AGE) k.delete(); k.continue(); };
    s.put({ ...entry, created: Date.now() }, id);
  });
  return id;
}

export async function getHandoff(id) {
  if (!id || !self.indexedDB) return null;
  try { return (await tx('readonly', s => s.get(id))) || null; } catch { return null; }
}

// Internal deployment package: the end-to-end pipeline HEADS-UP (detect + classify) -> SAHVAI Web (segment) ->
// SAHVAI 3D-4D (3D view). Only these pages are in the package, so they are the only targets.
export const TARGETS = {
  web: { page: 'index.html', tab: 'sahvai-web', name: 'SAHVAI Web (BrainHemoAI)', does: 'SAH, IPH and IVH masks and volumes (Hybrid 2D/3D UNet), axial review' },
  sahvai3d: { page: '3d.html', tab: 'sahvai-3d', name: 'SAHVAI 3D-4D', does: 'the same segmentation shown in 3D; add serial scans for volumes over time' },
};
// step 4 is opened with the volumes from step 2 or 3 (not offered on HEADS-UP, which has no volumes)
export const STEP4 = { page: 'mm.html', tab: 'mm', name: 'SAHVAI-MM' };
// which tools suit which subtype, best first (BrainHemoAI segments SAH, IPH and IVH; not subdural or epidural blood)
export const ROUTES = {
  SAH: ['web', 'sahvai3d'],
  IPH: ['web', 'sahvai3d'],
  IVH: ['web', 'sahvai3d'],
  SDH: [],
  EDH: [],
};
// the steps of the end-to-end pipeline, in order
export const PIPELINE = [
  { key: 'headsup', page: 'headsup.html', name: 'Detect & classify', tool: 'HEADS-UP' },
  { key: 'web', page: 'index.html', name: 'Segment', tool: 'SAHVAI Web' },
  { key: 'sahvai3d', page: '3d.html', name: '3D view', tool: 'SAHVAI 3D-4D' },
  { key: 'mm', page: 'mm.html', name: 'Risk scores', tool: 'SAHVAI-MM' },
];

// open a tool with the hand-off: as a tab of the SAHVAI Calculator when embedded there, else as a page
export function openTarget(key, id) {
  const t = TARGETS[key] || (key === 'mm' ? STEP4 : null);
  if (window.parent !== window) {
    window.parent.postMessage({ type: 'sahvai-open-tab', tab: t.tab, page: t.page, handoff: id }, location.origin);
  } else location.href = `${t.page}?handoff=${encodeURIComponent(id)}`;
}

// on a receiving page: the hand-off named in the URL, if any (the parameter is removed so a reload does not re-run it)
export async function receivedHandoff() {
  const u = new URL(location.href), id = u.searchParams.get('handoff');
  if (!id) return null;
  u.searchParams.delete('handoff'); history.replaceState(null, '', u.pathname + (u.search || '') + u.hash);
  return getHandoff(id);
}

// a short banner describing what HEADS-UP found, for the receiving page
export function handoffBanner(h, toolName) {
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const found = (h.summary || []).filter(s => s.key !== 'any' && s.call !== 'not detected')
    .map(s => `${s.key} ${(s.max * 100).toFixed(0)}%${s.call === 'possible' ? ' (possible)' : ''}`);
  const div = document.createElement('div');
  div.className = 'note handoff';
  div.innerHTML = `<h2>Sent from HEADS-UP</h2><p>${found.length ? `HEADS-UP flagged <b>${esc(found.join(', '))}</b>` : 'HEADS-UP found no hemorrhage subtype above its thresholds'} on <b>${esc(h.label || 'this scan')}</b>.
    ${esc(toolName)} is now running on the same scan. Review the result against the images; neither tool is for clinical use.</p>`;
  return div;
}

// banner for a page reached through the pipeline: the three steps, what each found so far, and where we are.
// h: the hand-off entry ({summary} from HEADS-UP, {volumes} from SAHVAI Web); at: the current step's key;
// state: 'running' | 'done'
export function pipelineBanner(h, at, state = 'running') {
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const mL = v => v == null ? '–' : v < 10 ? v.toFixed(2) : v.toFixed(1);
  const k = PIPELINE.findIndex(p => p.key === at);
  const found = (h.summary || []).filter(s => s.key !== 'any' && s.call !== 'not detected')
    .map(s => `${s.key} ${(s.max * 100).toFixed(0)}%${s.call === 'possible' ? ' (possible)' : ''}`);
  const any = (h.summary || []).find(s => s.key === 'any');
  const note = {
    headsup: h.summary ? (found.length ? `found <b>${esc(found.join(', '))}</b>` : any && any.call !== 'not detected' ? `hemorrhage ${(any.max * 100).toFixed(0)}%, subtype unclear` : 'no hemorrhage above threshold') : 'not run on this scan',
    web: h.volumes ? `SAH ${mL(h.volumes.SAH)} · IPH ${mL(h.volumes.IPH)} · IVH ${mL(h.volumes.IVH)} mL` : '',
    sahvai3d: '',
    mm: '',
  };
  const div = document.createElement('div');
  div.className = 'note handoff pipeline';
  div.innerHTML = `<h2>End-to-end pipeline · ${esc(h.label || 'this scan')}</h2><ol class="steps">${PIPELINE.map((p, i) => {
    const st = p.key === 'headsup' && !h.summary ? 'skip' : i < k ? 'done' : i === k ? (state === 'done' ? 'done' : 'now') : 'todo';
    return `<li class="${st}"><b>${i + 1} · ${esc(p.name)}</b><span>${esc(p.tool)}${st === 'now' ? ' · running' : ''}</span>${note[p.key] && (st === 'done' || st === 'skip') ? `<em>${note[p.key]}</em>` : ''}</li>`;
  }).join('')}</ol><p class="small">Same scan throughout; nothing is uploaded. Research use only: review each result against the images.</p>`;
  return div;
}

// the scan of a hand-off as files (a demo case URL is fetched into a File)
export async function handoffFiles(h) {
  if (h.files && h.files.length) return [...h.files];
  if (h.demo) {
    const r = await fetch(new URL(h.demo, location.href)); if (!r.ok) throw new Error(`could not download ${h.demo}`);
    return [new File([await r.blob()], h.demo.split('/').pop())];
  }
  return [];
}
