const themeToggle = document.getElementById('themeToggle');
if (themeToggle) {
  themeToggle.addEventListener('click', () => {
    const cur = document.documentElement.getAttribute('data-theme') === 'light' ? 'dark' : 'light';
    document.documentElement.setAttribute('data-theme', cur);
    try { localStorage.setItem('theme', cur); } catch (e) {}
  });
}

function computeEwma(signal, lam, mult, mu0, sigma0) {
  const ewma = [];
  const ucl = [];
  const lcl = [];
  const anomalies = [];
  let z = mu0;
  for (let i = 0; i < signal.length; i++) {
    z = lam * signal[i] + (1 - lam) * z;
    const factor = Math.sqrt((lam / (2 - lam)) * (1 - Math.pow(1 - lam, 2 * (i + 1))));
    const w = mult * sigma0 * factor;
    const hi = mu0 + w;
    const lo = mu0 - w;
    ewma.push(z);
    ucl.push(hi);
    lcl.push(lo);
    if (z > hi || z < lo) anomalies.push(i);
  }
  return { ewma, ucl, lcl, anomalies };
}

function renderKPIs(data, curEwma) {
  const cards = [
    { val: curEwma.anomalies.length, lbl: 'EWMA Out-of-Control Points' },
    { val: data.ar.test_rmse.toFixed(3), lbl: 'AR(3) Pre-Shift RMSE' },
    { val: `${data.pca.intrinsic_dim_variance} / ${data.pca.n_features}`, lbl: `PCA Dim (>=90% Var) · MLE ${data.mle_intrinsic_dim}` },
    { val: `${data.bootstrap.ci_low.toFixed(2)}–${data.bootstrap.ci_high.toFixed(2)}`, lbl: 'Bootstrap 95% CI (Baseline Mean)' },
  ];
  document.getElementById('kpiGrid').innerHTML = cards
    .map((c) => `<div class="kpi-card"><div class="kpi-val">${c.val}</div><div class="kpi-lbl">${c.lbl}</div></div>`)
    .join('');
}

function renderEwmaChart(data, curEwma, showAr) {
  const w = 960;
  const h = 320;
  const pad = 42;
  const n = data.signal.length;
  const allVals = [...data.signal, ...curEwma.ucl, ...curEwma.lcl];
  const minV = Math.min(...allVals) - 0.5;
  const maxV = Math.max(...allVals) + 0.5;
  const x = (i) => pad + (i / (n - 1)) * (w - pad * 2);
  const y = (v) => h - pad - ((v - minV) / (maxV - minV || 1)) * (h - pad * 2);

  const path = (arr) => arr.map((v, i) => `${i === 0 ? 'M' : 'L'}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(' ');
  const arPath = showAr
    ? data.ar.predictions
        .map((v, i) => (v === null ? '' : `${i === data.ar.order ? 'M' : 'L'}${x(i).toFixed(1)},${y(v).toFixed(1)}`))
        .filter(Boolean)
        .join(' ')
    : '';

  const anomCircles = curEwma.anomalies
    .map((i) => `<circle cx="${x(i).toFixed(1)}" cy="${y(curEwma.ewma[i]).toFixed(1)}" r="4.2" fill="#fbbf24" stroke="#0b1020" stroke-width="1" />`)
    .join('');

  document.getElementById('ewmaChart').innerHTML = `
    <svg viewBox="0 0 ${w} ${h}" role="img" aria-label="EWMA Control Chart">
      <rect x="${pad}" y="${pad}" width="${w - pad * 2}" height="${h - pad * 2}" fill="none" stroke="rgba(148,163,184,0.22)" />
      <path d="${path(data.signal)}" fill="none" stroke="#64748b" stroke-width="1.4" opacity="0.7" />
      ${showAr ? `<path d="${arPath}" fill="none" stroke="#34d399" stroke-width="1.5" opacity="0.8" />` : ''}
      <path d="${path(curEwma.ucl)}" fill="none" stroke="#f472b6" stroke-width="1.5" stroke-dasharray="5 3" />
      <path d="${path(curEwma.lcl)}" fill="none" stroke="#f472b6" stroke-width="1.5" stroke-dasharray="5 3" />
      <path d="${path(curEwma.ewma)}" fill="none" stroke="#38bdf8" stroke-width="2.6" />
      ${anomCircles}
      <text x="${w / 2}" y="${h - 10}" text-anchor="middle" fill="#94a3b8" font-size="12">Time Step t (0 – ${n - 1}) · Shift injected at t = 96..105 &amp; spike at t = 138</text>
    </svg>
  `;
}

function renderPca(pca, mleDim) {
  document.getElementById('pcaSubtitle').textContent =
    `Kaiser Dim = ${pca.intrinsic_dim_kaiser}, >=90% Variance Dim = ${pca.intrinsic_dim_variance}, Levina-Bickel k-NN MLE = ${mleDim}`;
  document.getElementById('pcaBars').innerHTML = pca.explained_ratio
    .map((r, i) => `
      <div>
        <div class="bar-row-top">
          <span><strong>PC${i + 1}</strong> (Cum ${(pca.cumulative_ratio[i] * 100).toFixed(1)}%)</span>
          <span>${(r * 100).toFixed(1)}%</span>
        </div>
        <div class="bar-track"><div class="bar-fill" style="width:${(r * 100).toFixed(1)}%"></div></div>
      </div>
    `)
    .join('');
}

function renderBootstrap(boot) {
  document.getElementById('bootSubtitle').textContent =
    `Sample mean ${boot.sample_mean.toFixed(3)} · 95% Percentile CI [${boot.ci_low.toFixed(3)}, ${boot.ci_high.toFixed(3)}]`;

  const w = 440;
  const h = 230;
  const pad = 32;
  const maxC = Math.max(...boot.histogram.map((b) => b.count));
  const bw = (w - pad * 2) / boot.histogram.length;

  const bars = boot.histogram
    .map((b, i) => {
      const barH = (b.count / (maxC || 1)) * (h - pad * 2);
      const bx = pad + i * bw + 1;
      const by = h - pad - barH;
      const mid = (b.bin_start + b.bin_end) / 2;
      const inside = mid >= boot.ci_low && mid <= boot.ci_high;
      return `<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${Math.max(2, bw - 2).toFixed(1)}" height="${barH.toFixed(1)}" fill="${inside ? '#38bdf8' : '#64748b'}" rx="2" />`;
    })
    .join('');

  document.getElementById('bootChart').innerHTML = `
    <svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Bootstrap Distribution Histogram">
      <rect x="${pad}" y="${pad}" width="${w - pad * 2}" height="${h - pad * 2}" fill="none" stroke="rgba(148,163,184,0.22)" />
      ${bars}
      <text x="${w / 2}" y="${h - 8}" text-anchor="middle" fill="#94a3b8" font-size="11">Blue bars lie inside the 95% Percentile Bootstrap CI</text>
    </svg>
  `;
}

async function boot() {
  const resp = await fetch('data/dashboard.json');
  const data = await resp.json();

  renderPca(data.pca, data.mle_intrinsic_dim);
  renderBootstrap(data.bootstrap);

  const update = () => {
    const lam = Number(document.getElementById('lamInput').value);
    const mult = Number(document.getElementById('multInput').value);
    const showAr = document.getElementById('toggleAr').checked;
    document.getElementById('lamVal').textContent = lam.toFixed(2);
    document.getElementById('multVal').textContent = mult.toFixed(1);

    const curEwma = computeEwma(data.signal, lam, mult, data.ewma.mu0, data.ewma.sigma0);
    renderKPIs(data, curEwma);
    renderEwmaChart(data, curEwma, showAr);
  };

  ['lamInput', 'multInput', 'toggleAr'].forEach((id) => {
    document.getElementById(id).addEventListener('input', update);
    document.getElementById(id).addEventListener('change', update);
  });
  update();
}

boot();
