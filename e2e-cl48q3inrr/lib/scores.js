// SAHVAI-MM risk scores for step 4 of the end-to-end pipeline (internal deployment package).
// The eSAH tables are the same as on the public SAHVAI Calculator (#esah, #mm), commit a0a7ade.

// eSAH score. Points: Sharma R, Mandl D, Föttinger F, ..., Freeman WD. Sci Rep 2024;14:30753, Table 3, and the
// external validation de Oliveira Souza NV, ..., Freeman WD. Sci Rep 2026;16:4218, Table 1:
//   GCS 12-15 = 0, 8-11 = 1, 3-7 = 2; cisternal SAHV < 10 mL = 0, 10-20 mL = 1, > 20 mL = 2; age <= 60 = 0, > 60 = 1.
// Observed outcomes by score (derivation cohort): Table 4 (unfavourable = discharge mRS 4-6; in-hospital mortality).
// DCI by DCI subscore (GCS points + SAHV points, 0-4): Table 5.
export const ESAH = {
  agePts: a => a > 60 ? 1 : 0,
  gcsPts: g => g <= 7 ? 2 : g <= 11 ? 1 : 0,
  sahvPts: ml => ml > 20 ? 2 : ml >= 10 ? 1 : 0,
  n: [55, 48, 33, 31, 13, 10],
  unfavorable: [7.3, 25.0, 51.5, 93.5, 92.3, 100.0],
  mortality: [0.0, 2.1, 15.2, 35.5, 53.8, 60.0],
  dciN: [68, 49, 29, 19, 15],
  dci: [7.4, 28.6, 37.9, 57.9, 53.3],
};

// CHESS (shunt dependency): Hunt & Hess IV-V 1, posterior circulation 1, acute hydrocephalus 4, IVH 1, early infarction 1 (0-8).
// Shunt-risk percentages per point as on the public SAHVAI-MM tab (not yet checked against the source papers).
export const CHESS_SHUNT = [5, 10, 15, 25, 40, 60, 80, 90, 95];

// NLR: cut-off 12.03 for DCI (Föttinger/Freeman, JAHA 2024). DCI percentages per band as on the public SAHVAI-MM tab
// (not yet checked against the source paper).
export function nlrDci(nlr) { return nlr >= 15 ? 70 : nlr >= 12 ? 50 : nlr >= 8 ? 30 : nlr >= 5 ? 15 : 8; }

// inputs: { age, gcs, sahv, hh, posterior, hydro, ivh, infarct, neut, lymph } (missing = null / false)
export function scoreAll(x) {
  const out = { esah: null, dci: null, chess: null, nlr: null };
  if (x.age != null && x.gcs != null && x.sahv != null) {
    const pts = { age: ESAH.agePts(x.age), gcs: ESAH.gcsPts(x.gcs), sahv: ESAH.sahvPts(x.sahv) };
    const s = pts.age + pts.gcs + pts.sahv;
    out.esah = { score: s, points: pts, unfavorable_pct: ESAH.unfavorable[s], mortality_pct: ESAH.mortality[s], n: ESAH.n[s] };
  }
  if (x.gcs != null && x.sahv != null) {
    const d = ESAH.gcsPts(x.gcs) + ESAH.sahvPts(x.sahv);
    out.dci = { subscore: d, dci_pct: ESAH.dci[d], n: ESAH.dciN[d] };
  }
  if (x.hh != null) {
    const c = (x.hh >= 4 ? 1 : 0) + (x.posterior ? 1 : 0) + (x.hydro ? 4 : 0) + (x.ivh ? 1 : 0) + (x.infarct ? 1 : 0);
    out.chess = { score: c, shunt_pct: CHESS_SHUNT[c] };
  }
  if (x.neut > 0 && x.lymph > 0) { const r = x.neut / x.lymph; out.nlr = { nlr: r, above_cutoff: r > 12.03, dci_pct: nlrDci(r) }; }
  const risks = [out.esah && out.esah.mortality_pct, out.dci && out.dci.dci_pct, out.chess && out.chess.shunt_pct, out.nlr && out.nlr.dci_pct].filter(v => v > 0);
  const max = risks.length ? Math.max(...risks) : 0;
  out.overall = max >= 50 ? 'HIGH' : max >= 30 ? 'MODERATE' : max > 0 ? 'LOW' : null;
  out.recommendation = max >= 50 ? 'Intensive neuro-monitoring recommended. Consider early shunt evaluation (CHESS) and prophylactic nimodipine. High DCI vigilance.'
    : max >= 30 ? 'Close neurological monitoring with frequent assessments. TCD monitoring for vasospasm. Prophylactic nimodipine recommended.'
    : max > 0 ? 'Standard monitoring protocol. Continue clinical assessments and routine TCD surveillance.' : null;
  return out;
}
