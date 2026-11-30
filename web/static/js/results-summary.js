/* Les chiffres de la page sont toujours issus de la même campagne que la démo. */
(() => {
  const d = window.FLEXPARK;
  if (!d) return;
  const m = d.meta;
  const fmt = x => Number.isFinite(x) ? x.toLocaleString('fr-FR', {minimumFractionDigits: 2, maximumFractionDigits: 2}) : '—';
  const mean = rows => rows?.length ? rows.reduce((s, r) => s + r.J, 0) / rows.length : NaN;
  const rows = (p, o = 'none', n = 30) => d.summary[`${p}|${o}|${o === 'none' ? '-' : m.discount.toFixed(2)}|${n}`];
  const text = (id, value) => { document.getElementById(id).textContent = value; };
  text('campaign-meta', `${m.config} · ${m.days} épisodes de ${m.episode_hours} h · ${m.n_ports} bornes · ${m.tr_limit_kw} kW · généré le ${m.generated}.`);
  text('campaign-episodes', `Épisodes indépendants de ${m.episode_hours} h, espacés de ${m.start_spacing_days} jours. ${m.anim_days} épisodes animés par scénario principal.`);
  text('campaign-checks', `${d.checks.episodes} simulations validées : surcharge maximale ${fmt(d.checks.max_overload_kw)} kW ; bilan global recoupé avec les véhicules et le script d’évaluation.`);
  const tiles = [
    [fmt(mean(rows('MPC'))) + ' €', 'profit net moyen du MPC'],
    [fmt(100 * mean(rows('MPC')) / mean(rows('Oracle'))) + ' %', 'du profit du contrôleur clairvoyant'],
    [fmt(mean(rows('MPC', 'all')) - mean(rows('MPC'))) + ' €', 'effet de l’offre à tous, MPC'],
    [fmt(mean(rows('MPC', 'rule26')) - mean(rows('MPC'))) + ' €', 'effet de la règle 26, MPC']
  ];
  for (const [value, label] of tiles) {
    const div = document.createElement('div'), b = document.createElement('b'), span = document.createElement('span');
    b.textContent = value; span.textContent = label; div.append(b, span);
    document.getElementById('campaign-tiles').append(div);
  }
  // Chiffres cités dans le résumé et la conclusion (absents si la campagne ne contient pas la politique).
  const avg = (rs, k) => rs?.length ? rs.reduce((s, r) => s + r[k], 0) / rs.length : NaN;
  const euro = x => fmt(x) + ' €';
  const pct = fmt(100 * mean(rows('MPC')) / mean(rows('Oracle'))) + ' %';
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
  for (const policy of m.policies) {
    const tr = document.createElement('tr');
    for (const value of [policy, ...[0, 30, 60].map(n => fmt(mean(rows(policy, 'none', n))))]) {
      const td = document.createElement('td'); td.textContent = value; tr.append(td);
    }
    document.getElementById('campaign-profit').append(tr);
  }
})();
