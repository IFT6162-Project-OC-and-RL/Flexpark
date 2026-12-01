/* Les chiffres de la page sont toujours issus de la même campagne que la démo. */
(() => {
  const d = window.FLEXPARK;
  if (!d) return;
  const m = d.meta;
  const en = document.documentElement.lang === 'en';
  const L = (fr, eng) => en ? eng : fr;
  const fmt = x => Number.isFinite(x) ? x.toLocaleString(en ? 'en-US' : 'fr-FR', {minimumFractionDigits: 2, maximumFractionDigits: 2}) : '—';
  const mean = rows => rows?.length ? rows.reduce((s, r) => s + r.J, 0) / rows.length : NaN;
  const rows = (p, o = 'none', n = 30) => d.summary[`${p}|${o}|${o === 'none' ? '-' : m.discount.toFixed(2)}|${n}`];
  const text = (id, value) => { const el = document.getElementById(id); if (el) el.textContent = value; };
  text('campaign-meta', L(`${m.config} · ${m.days} épisodes de ${m.episode_hours} h · ${m.n_ports} bornes · ${m.tr_limit_kw} kW · généré le ${m.generated}.`,
    `${m.config} · ${m.days} episodes of ${m.episode_hours} h · ${m.n_ports} chargers · ${m.tr_limit_kw} kW · generated on ${m.generated}.`));
  text('campaign-episodes', L(`Épisodes indépendants de ${m.episode_hours} h, espacés de ${m.start_spacing_days} jours. ${m.anim_days} épisodes animés par scénario principal.`,
    `Independent ${m.episode_hours}-h episodes, ${m.start_spacing_days} days apart. ${m.anim_days} animated episodes per main scenario.`));
  text('campaign-checks', L(`${d.checks.episodes} simulations validées : surcharge maximale ${fmt(d.checks.max_overload_kw)} kW ; bilan global recoupé avec les véhicules et le script d’évaluation.`,
    `${d.checks.episodes} validated simulations: maximum overload ${fmt(d.checks.max_overload_kw)} kW; overall balance cross-checked against the vehicles and the evaluation script.`));
  // Chiffres cités dans le résumé et la conclusion (absents si la campagne ne contient pas la politique).
  const avg = (rs, k) => rs?.length ? rs.reduce((s, r) => s + r[k], 0) / rs.length : NaN;
  const euro = x => fmt(x) + ' €';
  const pct = fmt(100 * mean(rows('MPC')) / mean(rows('Oracle'))) + (en ? '%' : ' %');
  const fill = {
    'k-mpc-pct': pct, 'k-mpc-pct2': pct,
    'k-all-mpc': euro(mean(rows('MPC')) - mean(rows('MPC', 'all'))),
    'k-rule-mpc': euro(mean(rows('MPC', 'rule26')) - mean(rows('MPC'))),
    'k-mpc-noise': euro(mean(rows('MPC', 'none', 0)) - mean(rows('MPC', 'none', 60))),
    'k-wear-none': euro(avg(rows('PriceAware'), 'wear')),
    'k-wear-all': euro(avg(rows('PriceAware', 'all'), 'wear')),
    'k-ppoh': euro(mean(rows('PPO-horizon'))), 'k-ppo': euro(mean(rows('PPO'))), 'k-afap': euro(mean(rows('AFAP'))),
  };
  for (const [id, value] of Object.entries(fill)) if (document.getElementById(id)) text(id, value);
  // ---- Tableaux détaillés : différences appariées par épisode (même graine) ----
  const bySeed = rs => [...(rs || [])].sort((a, b) => a.seed - b.seed);
  const paired = (a, b) => {
    a = bySeed(a); b = bySeed(b); const n = Math.min(a.length, b.length);
    if (!n) return null;
    const dl = a.slice(0, n).map((r, i) => r.J - b[i].J), mu = dl.reduce((s, x) => s + x, 0) / n;
    const sd = n > 1 ? Math.sqrt(dl.reduce((s, x) => s + (x - mu) ** 2, 0) / (n - 1)) : 0;
    return { mu, se: sd / Math.sqrt(n) };
  };
  const sgn = x => (x > 0 ? '+' : '') + fmt(x);
  const cellD = r => {
    const td = document.createElement('td');
    if (!r) { td.textContent = '—'; return td; }
    td.innerHTML = `${sgn(r.mu)} <small>± ${fmt(r.se)}</small>`;
    if (Math.abs(r.mu) > 2 * r.se && Math.abs(r.mu) > 0.05) td.className = r.mu > 0 ? 'pos' : 'neg';
    return td;
  };
  // ---- Mise en forme « article » : lignes groupées par famille, oracle grisé en dernier ----
  const GROUPS = [
    [L('Heuristiques', 'Heuristics'), ['AFAP', 'ALAP', 'PriceAware']],
    [L('Optimisation', 'Optimization'), ['MPC']],
    [L('Apprentissage par renforcement', 'Reinforcement learning'), ['PPO', 'PPO-horizon']],
  ];
  // Cellule numérique : on garde la valeur brute (data-v) pour repérer le meilleur et le deuxième.
  const numCell = x => { const td = document.createElement('td'); td.textContent = fmt(x); td.dataset.v = x; return td; };
  const addRow = (id, first, cells) => {
    const body = document.getElementById(id); if (!body) return;
    const tr = document.createElement('tr'), th = document.createElement('td');
    th.textContent = first; tr.append(th);
    for (const c of cells) tr.append(c instanceof Node ? c : Object.assign(document.createElement('td'), { textContent: c }));
    body.append(tr);
    return tr;
  };
  // Remplit un tableau famille par famille ; cellsOf(p) renvoie les cellules d'une politique.
  const fillGrouped = (id, policies, cellsOf) => {
    const body = document.getElementById(id); if (!body) return;
    const ncols = body.closest('table').querySelector('thead tr:last-child').children.length;
    for (const [label, members] of GROUPS) {
      const present = members.filter(p => policies.includes(p));
      if (!present.length) continue;
      const tr = document.createElement('tr'), td = document.createElement('td');
      tr.className = 'group'; td.colSpan = ncols; td.textContent = label; tr.append(td); body.append(tr);
      for (const p of present) addRow(id, p, cellsOf(p));
    }
    if (policies.includes('Oracle')) addRow(id, L('Oracle (clairvoyant)', 'Oracle (clairvoyant)'), cellsOf('Oracle')).className = 'ref';
  };
  // Gras = meilleur, souligné = deuxième, dans la colonne col (oracle exclu).
  const markBest = (id, col, higherIsBetter = true) => {
    const cells = [...document.querySelectorAll(`#${id} tr:not(.group):not(.ref)`)]
      .map(tr => tr.children[col]).filter(td => td && td.dataset.v !== undefined && Number.isFinite(+td.dataset.v));
    const r2 = td => Math.round(100 * td.dataset.v) / 100;          // ex æquo à l'affichage = ex æquo
    const vals = [...new Set(cells.map(r2))]
      .sort((x, y) => higherIsBetter ? y - x : x - y);
    for (const td of cells) {
      const v = r2(td);
      if (v === vals[0]) td.classList.add('best'); else if (v === vals[1]) td.classList.add('second');
    }
  };
  const key = (p, o, disc, n = 30) => `${p}|${o}|${o === 'none' ? '-' : disc.toFixed(2)}|${n}`;
  const contracted = m.policies.filter(p => !(m.none_only || []).includes(p));
  const hasRun = p => rows(p)?.length;

  // (a) Profit selon l'erreur sur le départ annoncé
  fillGrouped('campaign-profit', m.policies.filter(hasRun), p => [0, 30, 60].map(n => numCell(mean(rows(p, 'none', n)))));
  [1, 2, 3].forEach(c => markBest('campaign-profit', c));

  // (c) Décomposition du profit : composantes de J
  fillGrouped('campaign-breakdown', m.policies.filter(hasRun), p => {
    const r = rows(p);
    return [numCell(avg(r, 'payment')), numCell(avg(r, 'grid')), numCell(-avg(r, 'wear')), numCell(-avg(r, 'penalty')),
      numCell(avg(r, 'missing_kwh')), numCell(mean(r))];
  });
  [1, 2, 3, 4, 6].forEach(c => markBest('campaign-breakdown', c));
  markBest('campaign-breakdown', 5, false);           // kWh manquants : plus petit = meilleur

  // Offres, rabais et ablations : ΔJ appariés (vert / rouge = significatif)
  const accRate = rs => { const o = rs?.reduce((s, r) => s + r.offered, 0), a = rs?.reduce((s, r) => s + r.accepted, 0); return o ? fmt(100 * a / o) + (en ? '%' : ' %') : '—'; };
  fillGrouped('campaign-offers', contracted, p => {
    const base = rows(p), learned = d.summary[key(p, 'learned', m.discount)];
    return [cellD(paired(rows(p, 'all'), base)), accRate(rows(p, 'all')),
      cellD(paired(rows(p, 'rule26'), base)), cellD(learned ? paired(learned, base) : null)];
  });
  const dHead = document.getElementById('campaign-discount-head');
  if (dHead) for (const dc of m.discounts || []) dHead.append(Object.assign(document.createElement('th'), { textContent: `δ = ${Math.round(100 * dc)}${en ? '%' : ' %'}` }));
  fillGrouped('campaign-discount', contracted, p => (m.discounts || []).map(dc => cellD(paired(d.summary[key(p, 'all', dc)], rows(p)))));
  const abl = d.ablations || {};
  fillGrouped('campaign-ablation', contracted, p => {
    const all = d.summary[key(p, 'all', m.discount)];
    return [cellD(paired(abl.no_v2g?.[key(p, 'all', m.discount)], all)),
      cellD(paired(abl.full_guarantee?.[key(p, 'all', m.discount)], all)),
      cellD(paired(rows(p, 'none', 0), rows(p, 'none', 30)))];
  });
})();
