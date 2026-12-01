import {
  Chart,
  LineController,
  BarController,
  BarElement,
  LineElement,
  PointElement,
  LinearScale,
  LogarithmicScale,
  CategoryScale,
  Title,
  Tooltip,
  Legend,
} from 'chart.js';
import { fmtPt } from '../slides/hydrateData.js';

Chart.register(
  LineController,
  BarController,
  BarElement,
  LineElement,
  PointElement,
  LinearScale,
  LogarithmicScale,
  CategoryScale,
  Title,
  Tooltip,
  Legend,
);

/**
 * Interactive Widget 3: ValidationCharts (Slide 15)
 * Chart.js tabs for OpenFOAM residuals (140x30 vs 280x60), mesh independence,
 * and outlet boundary-layer profiles T(y)/U(y), paired with 0D vs 2D validation table.
 */
export function initValidationCharts(container, cfdData, residualsData) {
  if (!container) return;

  const cv = cfdData?.cross_validation || {};
  const fine = cfdData?.meshes?.fine_280x60 || {};
  const coarse = cfdData?.meshes?.coarse_140x30 || {};
  const mi = cfdData?.mesh_independence || {};
  const profiles = cfdData?.profiles || {};

  const resCoarse = residualsData?.coarse_140x30 || {};
  const resFine = residualsData?.fine_280x60 || {};

  let activeTab = 'residuals'; // 'residuals' | 'mesh' | 'outlet'
  let chartInstance = null;

  container.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;">
      <div class="pill-group" role="tablist" aria-label="Seleção de gráfico de validação CFD">
        <button type="button" class="pill-btn active work" data-tab="residuals">1. Resíduos (140×30 vs 280×60)</button>
        <button type="button" class="pill-btn" data-tab="mesh">2. Independência de Malha</button>
        <button type="button" class="pill-btn" data-tab="outlet">3. Perfil na Saída T(y) / U(y)</button>
      </div>
      <span class="chip mono">Malha Refinada: ${fine.n_cells ?? 16800} células</span>
    </div>

    <div class="grid-2-asym" style="flex:1;min-height:0;">
      <div class="chart-box" style="display:flex;flex-direction:column;">
        <div id="vc-chart-title" style="font-size:12.5px;font-weight:800;color:var(--text-primary);margin-bottom:4px;"></div>
        <div style="position:relative;flex:1;min-height:0;">
          <canvas id="vc-chart-canvas"></canvas>
        </div>
      </div>

      <div class="stack" style="justify-content:space-between;">
        <table class="compact-table">
          <thead>
            <tr>
              <th>Métrica</th>
              <th>0D (Ex. 11-2)</th>
              <th>OpenFOAM 2D</th>
              <th>Desvio</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><strong>Q̇<sub>evap</sub></strong></td>
              <td>${fmtPt(cv.Q_0D_W ?? 7926.5, 2)} W</td>
              <td>${fmtPt(cv.Q_ent_CFD_W ?? 7924.13, 2)} W</td>
              <td style="color:var(--color-ok);font-weight:800;">${fmtPt(cv.eps_Q_pct ?? 0.0299, 3)}%</td>
            </tr>
            <tr>
              <td><strong>Q̇<sub>parede</sub></strong></td>
              <td>${fmtPt(cv.Q_0D_W ?? 7926.5, 2)} W</td>
              <td>${fmtPt(cv.Q_wall_CFD_W ?? 7926.5, 2)} W</td>
              <td style="color:var(--color-ok);font-weight:800;">&lt; 0,001%</td>
            </tr>
            <tr>
              <td><strong>T<sub>out</sub> (bulk)</strong></td>
              <td>${fmtPt((cv.T_out_0D_K ?? 286.0311) - 273.15, 3)} °C</td>
              <td>${fmtPt((cv.T_out_CFD_K ?? 286.0347) - 273.15, 3)} °C</td>
              <td style="color:var(--color-ok);font-weight:800;">+${fmtPt(cv.DeltaT_out_K ?? 0.0036, 3)} K</td>
            </tr>
            <tr class="row-highlight">
              <td><strong>T<sub>parede,min</sub></strong></td>
              <td>Invisível (0D)</td>
              <td style="color:var(--color-danger);font-weight:800;">${fmtPt(cv.T_wall_min_C ?? -4.4335, 2)} °C</td>
              <td style="color:var(--color-cold);font-weight:800;">Geada!</td>
            </tr>
            <tr>
              <td><strong>ΔP canal</strong></td>
              <td>${fmtPt(coarse.DeltaP_Pa ?? 9.87, 2)} Pa (140×30)</td>
              <td>${fmtPt(fine.DeltaP_Pa ?? 9.92, 2)} Pa (280×60)</td>
              <td>${fmtPt(mi.rel_diff_DeltaP_pct ?? 0.43, 2)}%</td>
            </tr>
          </tbody>
        </table>

        <div class="grid-2" style="height:auto;gap:8px;">
          <div class="kpi-card card-ok" style="padding:8px 12px;">
            <span class="kpi-label">Erro Térmico <span class="no-upper">ε<sub>Q</sub></span></span>
            <span class="kpi-value ok" style="font-size:22px;">${fmtPt(cv.eps_Q_pct ?? 0.0299, 3)}%</span>
            <span class="kpi-sub">Meta: &lt; 1,0% ✓</span>
          </div>
          <div class="kpi-card card-cold" style="padding:8px 12px;">
            <span class="kpi-label">2ª Lei Local</span>
            <span class="kpi-value cold" style="font-size:19px;">T<sub>ar</sub> &gt; T<sub>w</sub> &gt; T<sub>4</sub></span>
            <span class="kpi-sub">12,9 &gt; -4,4 &gt; -17,2 °C</span>
          </div>
        </div>
      </div>
    </div>
  `;

  const canvas = container.querySelector('#vc-chart-canvas');
  const titleEl = container.querySelector('#vc-chart-title');

  const renderChart = () => {
    if (chartInstance) {
      chartInstance.destroy();
      chartInstance = null;
    }

    const ctx = canvas.getContext('2d');

    if (activeTab === 'residuals') {
      titleEl.textContent = 'Histórico de Convergência SIMPLE (escala log, alvo < 10⁻⁵)';
      const stepDownsample = (arr, stride = 5) =>
        arr.filter((_, idx) => idx % stride === 0 || idx === arr.length - 1);

      const coarseIters = stepDownsample(resCoarse.iterations || [], 3);
      const coarseH = stepDownsample(resCoarse.h || [], 3);
      const fineIters = stepDownsample(resFine.iterations || [], 10);
      const fineH = stepDownsample(resFine.h || [], 10);
      const fineUx = stepDownsample(resFine.Ux || [], 10);

      const maxIter = Math.max(...coarseIters, ...fineIters, 775);

      chartInstance = new Chart(ctx, {
        type: 'line',
        data: {
          datasets: [
            {
              label: 'h (140×30)',
              data: coarseIters.map((x, i) => ({ x, y: coarseH[i] })),
              borderColor: '#0284C7',
              borderDash: [5, 4],
              borderWidth: 2,
              pointRadius: 0,
            },
            {
              label: 'h (280×60)',
              data: fineIters.map((x, i) => ({ x, y: fineH[i] })),
              borderColor: '#EA580C',
              borderWidth: 2.5,
              pointRadius: 0,
            },
            {
              label: 'Ux (280×60)',
              data: fineIters.map((x, i) => ({ x, y: fineUx[i] })),
              borderColor: '#4F46E5',
              borderWidth: 2,
              pointRadius: 0,
            },
            {
              label: 'Critério 10⁻⁵',
              data: [
                { x: 1, y: 1e-5 },
                { x: maxIter, y: 1e-5 },
              ],
              borderColor: '#059669',
              borderDash: [4, 4],
              borderWidth: 2,
              pointRadius: 0,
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
              labels: { boxWidth: 14, font: { family: 'Plus Jakarta Sans', size: 11, weight: '700' } },
            },
          },
          scales: {
            x: {
              type: 'linear',
              title: { display: true, text: 'Iteração SIMPLE', font: { family: 'JetBrains Mono', size: 11 } },
              ticks: { font: { family: 'JetBrains Mono', size: 10 } },
            },
            y: {
              type: 'logarithmic',
              min: 1e-9,
              max: 1,
              title: { display: true, text: 'Resíduo Inicial', font: { family: 'JetBrains Mono', size: 11 } },
              ticks: {
                font: { family: 'JetBrains Mono', size: 10 },
                callback: (val) => {
                  const exp = Math.log10(val);
                  return Number.isInteger(exp) ? `1e${exp}` : '';
                },
              },
            },
          },
        },
      });
    } else if (activeTab === 'mesh') {
      titleEl.textContent = 'Independência de Malha: Desvio Relativo (140×30 vs. 280×60)';
      chartInstance = new Chart(ctx, {
        type: 'bar',
        data: {
          labels: ['T saída (bulk)', 'Q̇ entálpico', 'ΔP canal', 'T parede,min'],
          datasets: [
            {
              label: 'Diferença Relativa (%)',
              data: [
                mi.rel_diff_T_out_pct ?? 0.0216,
                mi.rel_diff_Q_ent_pct ?? 0.023,
                mi.rel_diff_DeltaP_pct ?? 0.4336,
                mi.rel_diff_T_wall_min_pct ?? 0.6272,
              ],
              backgroundColor: ['#0284C7', '#059669', '#4F46E5', '#EA580C'],
              borderRadius: 6,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          animation: false,
          plugins: {
            legend: { display: false },
          },
          scales: {
            y: {
              min: 0,
              max: 1.0,
              title: { display: true, text: 'Desvio Relativo [%] (Meta < 2%)', font: { family: 'JetBrains Mono', size: 11 } },
              ticks: { font: { family: 'JetBrains Mono', size: 10 } },
            },
            x: {
              ticks: { font: { family: 'JetBrains Mono', size: 11, weight: '700' } },
            },
          },
        },
      });
    } else {
      titleEl.textContent = 'Perfil Transversal na Saída (x = 350 mm): Camada-Limite Térmica & Poiseuille';
      const yArr = profiles.outlet_y_mm || [];
      const tArr = profiles.T_outlet_y_C || [];
      const uArr = profiles.U_outlet_y_m_s || [];

      chartInstance = new Chart(ctx, {
        type: 'line',
        data: {
          datasets: [
            {
              label: 'T(y) [°C]',
              yAxisID: 'yT',
              data: yArr.map((y, i) => ({ x: y, y: tArr[i] })),
              borderColor: '#0284C7',
              borderWidth: 2.5,
              pointRadius: 0,
            },
            {
              label: '|U(y)| [m/s]',
              yAxisID: 'yU',
              data: yArr.map((y, i) => ({ x: y, y: uArr[i] })),
              borderColor: '#4F46E5',
              borderDash: [5, 3],
              borderWidth: 2.5,
              pointRadius: 0,
            },
            {
              label: 'Geada (0 °C)',
              yAxisID: 'yT',
              data: [
                { x: 0, y: 0 },
                { x: 4, y: 0 },
              ],
              borderColor: '#DC2626',
              borderDash: [4, 4],
              borderWidth: 1.5,
              pointRadius: 0,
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
              labels: { boxWidth: 14, font: { family: 'Plus Jakarta Sans', size: 11, weight: '700' } },
            },
          },
          scales: {
            x: {
              type: 'linear',
              min: 0,
              max: 4,
              title: { display: true, text: 'Altura transversal y [mm]', font: { family: 'JetBrains Mono', size: 11 } },
              ticks: { font: { family: 'JetBrains Mono', size: 10 } },
            },
            yT: {
              type: 'linear',
              position: 'left',
              title: { display: true, text: 'T(y) [°C]', color: '#0284C7', font: { family: 'JetBrains Mono', size: 11 } },
              ticks: { font: { family: 'JetBrains Mono', size: 10 } },
            },
            yU: {
              type: 'linear',
              position: 'right',
              min: 0,
              max: 3.0,
              grid: { drawOnChartArea: false },
              title: { display: true, text: '|U(y)| [m/s]', color: '#4F46E5', font: { family: 'JetBrains Mono', size: 11 } },
              ticks: { font: { family: 'JetBrains Mono', size: 10 } },
            },
          },
        },
      });
    }
  };

  container.querySelectorAll('button[data-tab]').forEach((btn) => {
    btn.addEventListener('click', () => {
      activeTab = btn.getAttribute('data-tab');
      container.querySelectorAll('button[data-tab]').forEach((b) => {
        b.classList.remove('active', 'work');
      });
      btn.classList.add('active', 'work');
      renderChart();
    });
  });

  renderChart();
}
