import {
  Chart,
  LineController,
  LineElement,
  PointElement,
  LinearScale,
  Title,
  Tooltip,
  Legend,
  Filler,
} from 'chart.js';
import { fmtPt } from '../slides/hydrateData.js';

Chart.register(
  LineController,
  LineElement,
  PointElement,
  LinearScale,
  Title,
  Tooltip,
  Legend,
  Filler,
);

/**
 * Piece-wise linear interpolation on a sorted array of objects.
 * @param {Array<object>} rows - Sorted table rows.
 * @param {string} xKey - Key for independent variable.
 * @param {string} yKey - Key for dependent variable.
 * @param {number} xVal - Query value.
 * @returns {number} Interpolated value.
 */
function interpSeries(rows, xKey, yKey, xVal) {
  if (!rows || rows.length === 0) return 0;
  if (xVal <= rows[0][xKey]) return rows[0][yKey];
  if (xVal >= rows[rows.length - 1][xKey]) return rows[rows.length - 1][yKey];
  for (let i = 0; i < rows.length - 1; i += 1) {
    const a = rows[i];
    const b = rows[i + 1];
    if (a[xKey] <= xVal && xVal <= b[xKey]) {
      const t = (xVal - a[xKey]) / (b[xKey] - a[xKey]);
      return a[yKey] + t * (b[yKey] - a[yKey]);
    }
  }
  return rows[0][yKey];
}

/**
 * Compute thermodynamic Carnot and R-134a estimated COP metrics anchored to cycle_0d.json.
 * @param {number} tL_C - Cold reservoir temperature [°C].
 * @param {number} tH_C - Hot reservoir temperature [°C].
 * @param {object} cycleData - Parsed cycle_0d.json.
 * @returns {object} Computed KPIs.
 */
function computeOperatingPoint(tL_C, tH_C, cycleData) {
  const tL_K = tL_C + 273.15;
  const tH_K = tH_C + 273.15;
  const dT = Math.max(5.0, tH_K - tL_K);

  const copRCarnot = tL_K / dT;
  const copBCCarnot = copRCarnot + 1.0;

  // Coil approach DeltaT = 7 °C (external air -> refrigerant evaporation)
  const tEvap_C = tL_C - 7.0;
  const sweep = cycleData?.parametric_sweep_T_L || [];

  // Reference point at T_cond_ref = 31.31 °C from cycle_0d.json parametric sweep
  const tCondRef_C = 31.31;
  const tEvapClamped = Math.max(-25.0, Math.min(10.0, tEvap_C));
  const copR_ref = interpSeries(sweep, 'T_evap_C', 'COP_R_real_vc', tEvapClamped);
  const rho1 = interpSeries(sweep, 'T_evap_C', 'rho_suction_kg_m3', tEvapClamped);
  const rhoRef0 = interpSeries(sweep, 'T_evap_C', 'rho_suction_kg_m3', 0.0) || 13.76;

  // Adjust R-134a COP smoothly when T_H moves away from T_cond_ref via Carnot ratio scaling
  const tEvap_K = tEvapClamped + 273.15;
  const carnotAtRef = tEvap_K / Math.max(8.0, tCondRef_C + 273.15 - tEvap_K);
  const tCond_C = tH_C + 7.0;
  const carnotAtActual = tEvap_K / Math.max(8.0, tCond_C + 273.15 - tEvap_K);
  const scale = carnotAtRef > 0 ? carnotAtActual / carnotAtRef : 1.0;

  const copRReal = Math.max(0.4, Math.min(copRCarnot * 0.85, copR_ref * scale));
  const copBCReal = copRReal + 1.0;

  return {
    tL_C,
    tH_C,
    tEvap_C,
    copRCarnot,
    copBCCarnot,
    copRReal,
    copBCReal,
    rho1,
    mDotRatioPct: (rho1 / rhoRef0) * 100.0,
    frostRisk: tEvap_C < 0.0,
  };
}

/**
 * Interactive Widget 2: CopCalculator (Slide 8)
 * Live T_L and T_H sliders updating KPIs, frost/defrost alert, and Chart.js COP curve.
 */
export function initCopCalculator(container, cycleData) {
  if (!container) return;

  let tL = -5.0;
  let tH = 35.0;

  container.innerHTML = `
    <div class="grid-2-asym" style="height:100%;">
      <div class="stack" style="justify-content:space-between;">
        <div class="card" style="gap:10px;">
          <div class="chip-row" style="justify-content:space-between;">
            <span class="card-title">Condições Operacionais</span>
            <div class="chip-row">
              <button type="button" class="pill-btn" data-preset="-12,31" style="padding:3px 9px;font-size:11px;border:1px solid #CBD5E1;">Ex. 11-2</button>
              <button type="button" class="pill-btn" data-preset="-10,35" style="padding:3px 9px;font-size:11px;border:1px solid #CBD5E1;">Inverno -10°C</button>
              <button type="button" class="pill-btn" data-preset="4,22" style="padding:3px 9px;font-size:11px;border:1px solid #CBD5E1;">Clima 4°C</button>
            </div>
          </div>

          <div class="slider-row">
            <div class="slider-header">
              <span style="color:var(--color-cold);">Fonte Fria T<sub>L</sub></span>
              <span id="calc-tl-val" class="mono" style="color:var(--color-cold);"></span>
            </div>
            <input id="calc-tl-slider" type="range" class="thermal-slider" min="-25" max="15" step="0.5" value="${tL}" aria-label="Temperatura da fonte fria TL" />
          </div>

          <div class="slider-row">
            <div class="slider-header">
              <span style="color:var(--color-hot);">Espaço Quente T<sub>H</sub></span>
              <span id="calc-th-val" class="mono" style="color:var(--color-hot);"></span>
            </div>
            <input id="calc-th-slider" type="range" class="thermal-slider hot" min="25" max="55" step="0.5" value="${tH}" aria-label="Temperatura do reservatório quente TH" />
          </div>
        </div>

        <div class="grid-2" style="height:auto;gap:10px;">
          <div class="kpi-card card-cold" style="padding:10px 12px;">
            <span class="kpi-label">COP<sub>R</sub> (R-134a Est.)</span>
            <span id="calc-copr-real" class="kpi-value cold" style="font-size:25px;"></span>
            <span id="calc-copr-carnot" class="kpi-sub"></span>
          </div>
          <div class="kpi-card card-hot" style="padding:10px 12px;">
            <span class="kpi-label">COP<sub>BC</sub> (R-134a Est.)</span>
            <span id="calc-copbc-real" class="kpi-value hot" style="font-size:25px;"></span>
            <span id="calc-copbc-carnot" class="kpi-sub"></span>
          </div>
          <div class="kpi-card card-work" style="padding:10px 12px;">
            <span class="kpi-label">Densidade Sucção <span class="no-upper">ρ₁</span></span>
            <span id="calc-rho1" class="kpi-value work" style="font-size:22px;"></span>
            <span class="kpi-sub">Queda em P₁ reduz vazão ṁ</span>
          </div>
          <div class="kpi-card" style="padding:10px 12px;">
            <span class="kpi-label">Vazão Mássica Rel.</span>
            <span id="calc-mdot" class="kpi-value" style="font-size:22px;"></span>
            <span id="calc-tevap" class="kpi-sub"></span>
          </div>
        </div>

        <div id="calc-frost-alert" class="alert-banner"></div>
      </div>

      <div class="chart-box" style="display:flex;flex-direction:column;">
        <div style="font-size:12.5px;font-weight:800;color:var(--text-primary);margin-bottom:4px;display:flex;justify-content:space-between;">
          <span>Curva Dinâmica: COP vs. T<sub>L</sub> (R-134a &amp; Carnot)</span>
          <span class="mono" style="color:var(--text-muted);font-size:11px;">Ponto ativo destacado</span>
        </div>
        <div style="position:relative;flex:1;min-height:0;">
          <canvas id="calc-chart-canvas"></canvas>
        </div>
      </div>
    </div>
  `;

  const tlSlider = container.querySelector('#calc-tl-slider');
  const thSlider = container.querySelector('#calc-th-slider');
  const canvas = container.querySelector('#calc-chart-canvas');

  const tlDomain = [];
  for (let t = -25; t <= 15; t += 2.5) {
    tlDomain.push(t);
  }

  const chart = new Chart(canvas.getContext('2d'), {
    type: 'line',
    data: {
      datasets: [
        {
          label: 'COP BC Carnot',
          data: [],
          borderColor: '#94A3B8',
          borderDash: [5, 4],
          borderWidth: 2,
          pointRadius: 0,
          tension: 0.25,
        },
        {
          label: 'COP BC R-134a (Real)',
          data: [],
          borderColor: '#EA580C',
          backgroundColor: 'rgba(234, 88, 12, 0.10)',
          borderWidth: 3,
          pointRadius: 0,
          fill: false,
          tension: 0.25,
        },
        {
          label: 'COP R R-134a (Real)',
          data: [],
          borderColor: '#0284C7',
          borderWidth: 2.5,
          pointRadius: 0,
          tension: 0.25,
        },
        {
          label: 'Ponto Ativo (COP BC)',
          data: [],
          borderColor: '#0F172A',
          backgroundColor: '#EA580C',
          borderWidth: 2.5,
          pointRadius: 7,
          showLine: false,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      plugins: {
        legend: {
          position: 'top',
          labels: {
            boxWidth: 14,
            font: { family: 'Plus Jakarta Sans', size: 11, weight: '700' },
          },
        },
        tooltip: { enabled: true },
      },
      scales: {
        x: {
          type: 'linear',
          min: -25,
          max: 15,
          title: {
            display: true,
            text: 'Temperatura da Fonte Fria TL [°C]',
            font: { family: 'JetBrains Mono', size: 11, weight: '700' },
          },
          ticks: { font: { family: 'JetBrains Mono', size: 10 } },
        },
        y: {
          min: 1,
          max: 14,
          title: {
            display: true,
            text: 'COP [-]',
            font: { family: 'JetBrains Mono', size: 11, weight: '700' },
          },
          ticks: { font: { family: 'JetBrains Mono', size: 10 } },
        },
      },
    },
  });

  const update = () => {
    const op = computeOperatingPoint(tL, tH, cycleData);

    container.querySelector('#calc-tl-val').textContent = `${fmtPt(tL, 1)} °C`;
    container.querySelector('#calc-th-val').textContent = `${fmtPt(tH, 1)} °C`;
    container.querySelector('#calc-copr-real').textContent = fmtPt(op.copRReal, 2);
    container.querySelector('#calc-copr-carnot').textContent = `Carnot: ${fmtPt(op.copRCarnot, 2)}`;
    container.querySelector('#calc-copbc-real').textContent = fmtPt(op.copBCReal, 2);
    container.querySelector('#calc-copbc-carnot').textContent = `Carnot: ${fmtPt(op.copBCCarnot, 2)}`;
    container.querySelector('#calc-rho1').textContent = `${fmtPt(op.rho1, 2)} kg/m³`;
    container.querySelector('#calc-mdot').textContent = `${fmtPt(op.mDotRatioPct, 0)}%`;
    container.querySelector('#calc-tevap').innerHTML = `T<sub>evap</sub> ≈ ${fmtPt(op.tEvap_C, 1)} °C`;

    const alertEl = container.querySelector('#calc-frost-alert');
    if (op.frostRisk) {
      alertEl.className = 'alert-banner';
      alertEl.innerHTML = `❄️ Geada provável (T<sub>evap</sub> = ${fmtPt(op.tEvap_C, 1)} °C < 0 °C): requer degelo ou resistência auxiliar`;
    } else {
      alertEl.className = 'alert-banner ok';
      alertEl.innerHTML = `✓ Sem formação de geada (T<sub>evap</sub> = ${fmtPt(op.tEvap_C, 1)} °C ≥ 0 °C)`;
    }

    chart.data.datasets[0].data = tlDomain.map((x) => ({
      x,
      y: Math.min(14, computeOperatingPoint(x, tH, cycleData).copBCCarnot),
    }));
    chart.data.datasets[1].data = tlDomain.map((x) => ({
      x,
      y: Math.min(14, computeOperatingPoint(x, tH, cycleData).copBCReal),
    }));
    chart.data.datasets[2].data = tlDomain.map((x) => ({
      x,
      y: Math.min(14, computeOperatingPoint(x, tH, cycleData).copRReal),
    }));
    chart.data.datasets[3].data = [{ x: tL, y: Math.min(14, op.copBCReal) }];
    chart.update();
  };

  tlSlider.addEventListener('input', (e) => {
    tL = Number(e.target.value);
    update();
  });

  thSlider.addEventListener('input', (e) => {
    tH = Number(e.target.value);
    update();
  });

  container.querySelectorAll('button[data-preset]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const [newTl, newTh] = btn.getAttribute('data-preset').split(',').map(Number);
      tL = newTl;
      tH = newTh;
      tlSlider.value = String(tL);
      thSlider.value = String(tH);
      update();
    });
  });

  update();
}
