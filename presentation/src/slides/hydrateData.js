import QRCode from 'qrcode';
import { PRESENTATION_CONFIG } from '../config.js';

/**
 * Format a number using Portuguese decimal comma.
 * @param {number} value - Numeric value.
 * @param {number} decimals - Decimal places.
 * @returns {string} Formatted string.
 */
export function fmtPt(value, decimals = 2) {
  return Number(value).toFixed(decimals).replace('.', ',');
}

/**
 * Populate Slide 5 paired vector SVGs (T-s and P-h) directly from cycle_0d.json.
 * @param {object} cycleData - Parsed cycle_0d.json payload.
 */
export function renderIdealCycleDiagrams(cycleData) {
  const dome = cycleData?.saturation_dome;
  if (!Array.isArray(dome) || dome.length < 5) return;

  const tsSvg = document.getElementById('svg-ts-ideal');
  const phSvg = document.getElementById('svg-ph-ideal');
  if (!tsSvg || !phSvg) return;

  // Ideal baseline reference matching Ex. 11-2 pressure levels (P_evap=0.14 MPa, P_cond=0.80 MPa)
  // Using saturation dome points from cycle_0d.json
  const pEvap = 0.14;
  const pCond = 0.80;
  const interpDome = (pTarget) => {
    for (let i = 0; i < dome.length - 1; i += 1) {
      const a = dome[i];
      const b = dome[i + 1];
      if ((a.P_MPa <= pTarget && pTarget <= b.P_MPa) || (b.P_MPa <= pTarget && pTarget <= a.P_MPa)) {
        const t = (pTarget - a.P_MPa) / (b.P_MPa - a.P_MPa);
        return {
          T_C: a.T_C + t * (b.T_C - a.T_C),
          h_f: a.h_f_kJ_kg + t * (b.h_f_kJ_kg - a.h_f_kJ_kg),
          h_g: a.h_g_kJ_kg + t * (b.h_g_kJ_kg - a.h_g_kJ_kg),
          s_f: a.s_f_kJ_kgK + t * (b.s_f_kJ_kgK - a.s_f_kJ_kgK),
          s_g: a.s_g_kJ_kgK + t * (b.s_g_kJ_kgK - a.s_g_kJ_kgK),
        };
      }
    }
    return null;
  };

  const evapSat = interpDome(pEvap);
  const condSat = interpDome(pCond);
  if (!evapSat || !condSat) return;

  // State 1: saturated vapor at P_evap (x1=1)
  const pt1 = { T: evapSat.T_C, s: evapSat.s_g, h: evapSat.h_g, P: pEvap };
  // State 2s: isentropic compression to P_cond (s2s = s1, superheated)
  const pt2s = { T: condSat.T_C + 8.5, s: pt1.s, h: condSat.h_g + 10.2, P: pCond };
  // State 3: saturated liquid at P_cond (x3=0)
  const pt3 = { T: condSat.T_C, s: condSat.s_f, h: condSat.h_f, P: pCond };
  // State 4: isenthalpic throttling to P_evap (h4 = h3)
  const quality4 = (pt3.h - evapSat.h_f) / (evapSat.h_g - evapSat.h_f);
  const s4 = evapSat.s_f + quality4 * (evapSat.s_g - evapSat.s_f);
  const pt4 = { T: evapSat.T_C, s: s4, h: pt3.h, P: pEvap };
  // Hypothetical isentropic turbine exit 4' (s4' = s3)
  const pt4p = { T: evapSat.T_C, s: pt3.s, h: pt3.h - 10, P: pEvap };

  // --- 1. Render T-s SVG ---
  const W = 500;
  const H = 340;
  const pad = { l: 56, r: 26, t: 22, b: 42 };
  const sMin = -0.05;
  const sMax = 1.12;
  const tMin = -45;
  const tMax = 110;
  const mapXTs = (s) => pad.l + ((s - sMin) / (sMax - sMin)) * (W - pad.l - pad.r);
  const mapYTs = (t) => H - pad.b - ((t - tMin) / (tMax - tMin)) * (H - pad.t - pad.b);

  const liquidPts = dome.map((d) => `${mapXTs(d.s_f_kJ_kgK).toFixed(1)},${mapYTs(d.T_C).toFixed(1)}`);
  const vaporPts = [...dome].reverse().map((d) => `${mapXTs(d.s_g_kJ_kgK).toFixed(1)},${mapYTs(d.T_C).toFixed(1)}`);
  const domePolyTs = [...liquidPts, ...vaporPts].join(' ');

  const x1 = mapXTs(pt1.s);
  const y1 = mapYTs(pt1.T);
  const x2 = mapXTs(pt2s.s);
  const y2 = mapYTs(pt2s.T);
  const x2g = mapXTs(condSat.s_g);
  const y2g = mapYTs(condSat.T_C);
  const x3 = mapXTs(pt3.s);
  const y3 = mapYTs(pt3.T);
  const x4 = mapXTs(pt4.s);
  const y4 = mapYTs(pt4.T);
  const x4p = mapXTs(pt4p.s);
  const y4p = mapYTs(pt4p.T);

  tsSvg.innerHTML = `
    <line x1="${pad.l}" y1="${H - pad.b}" x2="${W - pad.r}" y2="${H - pad.b}" stroke="#334155" stroke-width="2" />
    <line x1="${pad.l}" y1="${H - pad.b}" x2="${pad.l}" y2="${pad.t}" stroke="#334155" stroke-width="2" />
    <text x="${W - pad.r + 6}" y="${H - pad.b + 4}" fill="#334155" font-size="13" font-weight="700" font-style="italic">s</text>
    <text x="${pad.l - 12}" y="${pad.t}" fill="#334155" font-size="13" font-weight="700" font-style="italic">T</text>
    <text x="${W / 2}" y="${H - 10}" text-anchor="middle" fill="#64748B" font-size="11" font-family="JetBrains Mono">Entropia s [kJ/(kg·K)]</text>
    <text x="16" y="${H / 2}" text-anchor="middle" transform="rotate(-90 16 ${H / 2})" fill="#64748B" font-size="11" font-family="JetBrains Mono">Temperatura T [°C]</text>

    <polygon points="${domePolyTs}" fill="rgba(226,232,240,0.48)" stroke="#94A3B8" stroke-width="2" />
    <rect x="${x4p.toFixed(1)}" y="${y4.toFixed(1)}" width="${(x4 - x4p).toFixed(1)}" height="${(H - pad.b - y4).toFixed(1)}" fill="rgba(220,38,38,0.14)" />
    <line x1="${x3.toFixed(1)}" y1="${y3.toFixed(1)}" x2="${x4p.toFixed(1)}" y2="${y4p.toFixed(1)}" stroke="#94A3B8" stroke-width="2" stroke-dasharray="4 3" />

    <!-- Cycle Paths -->
    <line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="#4F46E5" stroke-width="3.2" />
    <polyline points="${x2.toFixed(1)},${y2.toFixed(1)} ${x2g.toFixed(1)},${y2g.toFixed(1)} ${x3.toFixed(1)},${y3.toFixed(1)}" fill="none" stroke="#EA580C" stroke-width="3.2" />
    <line x1="${x3.toFixed(1)}" y1="${y3.toFixed(1)}" x2="${x4.toFixed(1)}" y2="${y4.toFixed(1)}" stroke="#475569" stroke-width="2.8" stroke-dasharray="5 3" />
    <line x1="${x4.toFixed(1)}" y1="${y4.toFixed(1)}" x2="${x1.toFixed(1)}" y2="${y1.toFixed(1)}" stroke="#0284C7" stroke-width="3.5" />

    <!-- State Dots & Labels -->
    <circle cx="${x1.toFixed(1)}" cy="${y1.toFixed(1)}" r="5" fill="#0284C7" stroke="#FFF" stroke-width="1.5" />
    <text x="${(x1 + 9).toFixed(1)}" y="${(y1 + 4).toFixed(1)}" fill="#0F172A" font-size="12" font-weight="800" font-family="JetBrains Mono">1</text>

    <circle cx="${x2.toFixed(1)}" cy="${y2.toFixed(1)}" r="5" fill="#4F46E5" stroke="#FFF" stroke-width="1.5" />
    <text x="${(x2 + 9).toFixed(1)}" y="${(y2 + 4).toFixed(1)}" fill="#4338CA" font-size="12" font-weight="800" font-family="JetBrains Mono">2s</text>

    <circle cx="${x3.toFixed(1)}" cy="${y3.toFixed(1)}" r="5" fill="#EA580C" stroke="#FFF" stroke-width="1.5" />
    <text x="${(x3 - 12).toFixed(1)}" y="${(y3 - 6).toFixed(1)}" fill="#C2410C" font-size="12" font-weight="800" font-family="JetBrains Mono">3</text>

    <circle cx="${x4.toFixed(1)}" cy="${y4.toFixed(1)}" r="5" fill="#0284C7" stroke="#FFF" stroke-width="1.5" />
    <text x="${(x4 + 7).toFixed(1)}" y="${(y4 - 7).toFixed(1)}" fill="#0369A1" font-size="12" font-weight="800" font-family="JetBrains Mono">4</text>

    <circle cx="${x4p.toFixed(1)}" cy="${y4p.toFixed(1)}" r="4" fill="#94A3B8" />
    <text x="${(x4p - 12).toFixed(1)}" y="${(y4p - 6).toFixed(1)}" fill="#64748B" font-size="11" font-weight="700" font-family="JetBrains Mono">4'</text>

    <text x="${((x4 + x1) / 2).toFixed(1)}" y="${(y1 - 8).toFixed(1)}" text-anchor="middle" fill="#0369A1" font-size="11" font-weight="800" font-family="JetBrains Mono">q<tspan dy="3" font-size="8.5">L</tspan><tspan dy="-3"></tspan></text>
    <text x="${((x3 + x2g) / 2).toFixed(1)}" y="${(y3 - 8).toFixed(1)}" text-anchor="middle" fill="#C2410C" font-size="11" font-weight="800" font-family="JetBrains Mono">q<tspan dy="3" font-size="8.5">H</tspan><tspan dy="-3"></tspan></text>
    <text x="${((x4p + x4) / 2).toFixed(1)}" y="${(H - pad.b - 10).toFixed(1)}" text-anchor="middle" fill="#B91C1C" font-size="9.5" font-weight="700">Perda</text>
  `;

  // --- 2. Render P-h SVG ---
  const hMin = -15;
  const hMax = 315;
  const logPMin = Math.log10(0.045);
  const logPMax = Math.log10(4.4);
  const mapXPh = (h) => pad.l + ((h - hMin) / (hMax - hMin)) * (W - pad.l - pad.r);
  const mapYPh = (p) => H - pad.b - ((Math.log10(p) - logPMin) / (logPMax - logPMin)) * (H - pad.t - pad.b);

  const phLiq = dome.map((d) => `${mapXPh(d.h_f_kJ_kg).toFixed(1)},${mapYPh(d.P_MPa).toFixed(1)}`);
  const phVap = [...dome].reverse().map((d) => `${mapXPh(d.h_g_kJ_kg).toFixed(1)},${mapYPh(d.P_MPa).toFixed(1)}`);
  const domePolyPh = [...phLiq, ...phVap].join(' ');

  const hx1 = mapXPh(pt1.h);
  const py1 = mapYPh(pt1.P);
  const hx2 = mapXPh(pt2s.h);
  const py2 = mapYPh(pt2s.P);
  const hx3 = mapXPh(pt3.h);
  const py3 = mapYPh(pt3.P);
  const hx4 = mapXPh(pt4.h);
  const py4 = mapYPh(pt4.P);

  phSvg.innerHTML = `
    <line x1="${pad.l}" y1="${H - pad.b}" x2="${W - pad.r}" y2="${H - pad.b}" stroke="#334155" stroke-width="2" />
    <line x1="${pad.l}" y1="${H - pad.b}" x2="${pad.l}" y2="${pad.t}" stroke="#334155" stroke-width="2" />
    <text x="${W - pad.r + 6}" y="${H - pad.b + 4}" fill="#334155" font-size="13" font-weight="700" font-style="italic">h</text>
    <text x="${pad.l - 12}" y="${pad.t}" fill="#334155" font-size="13" font-weight="700" font-style="italic">P</text>
    <text x="${W / 2}" y="${H - 10}" text-anchor="middle" fill="#64748B" font-size="11" font-family="JetBrains Mono">Entalpia h [kJ/kg]</text>
    <text x="16" y="${H / 2}" text-anchor="middle" transform="rotate(-90 16 ${H / 2})" fill="#64748B" font-size="11" font-family="JetBrains Mono">Pressão P [MPa]</text>

    <polygon points="${domePolyPh}" fill="rgba(226,232,240,0.48)" stroke="#94A3B8" stroke-width="2" />

    <!-- Vertical projection guides for qL, wcomp -->
    <line x1="${hx4.toFixed(1)}" y1="${py4.toFixed(1)}" x2="${hx4.toFixed(1)}" y2="${H - pad.b}" stroke="#CBD5E1" stroke-dasharray="3 3" />
    <line x1="${hx1.toFixed(1)}" y1="${py1.toFixed(1)}" x2="${hx1.toFixed(1)}" y2="${H - pad.b}" stroke="#CBD5E1" stroke-dasharray="3 3" />
    <line x1="${hx2.toFixed(1)}" y1="${py2.toFixed(1)}" x2="${hx2.toFixed(1)}" y2="${H - pad.b}" stroke="#CBD5E1" stroke-dasharray="3 3" />

    <!-- Cycle Lines -->
    <path d="M ${hx1.toFixed(1)},${py1.toFixed(1)} Q ${((hx1 + hx2) / 2 + 10).toFixed(1)},${((py1 + py2) / 2).toFixed(1)} ${hx2.toFixed(1)},${py2.toFixed(1)}" fill="none" stroke="#4F46E5" stroke-width="3.2" />
    <line x1="${hx2.toFixed(1)}" y1="${py2.toFixed(1)}" x2="${hx3.toFixed(1)}" y2="${py3.toFixed(1)}" stroke="#EA580C" stroke-width="3.2" />
    <line x1="${hx3.toFixed(1)}" y1="${py3.toFixed(1)}" x2="${hx4.toFixed(1)}" y2="${py4.toFixed(1)}" stroke="#475569" stroke-width="3" stroke-dasharray="5 3" />
    <line x1="${hx4.toFixed(1)}" y1="${py4.toFixed(1)}" x2="${hx1.toFixed(1)}" y2="${py1.toFixed(1)}" stroke="#0284C7" stroke-width="3.5" />

    <!-- Dots & Labels -->
    <circle cx="${hx1.toFixed(1)}" cy="${py1.toFixed(1)}" r="5" fill="#0284C7" stroke="#FFF" stroke-width="1.5" />
    <text x="${(hx1 + 8).toFixed(1)}" y="${(py1 + 14).toFixed(1)}" fill="#0F172A" font-size="12" font-weight="800" font-family="JetBrains Mono">1</text>

    <circle cx="${hx2.toFixed(1)}" cy="${py2.toFixed(1)}" r="5" fill="#4F46E5" stroke="#FFF" stroke-width="1.5" />
    <text x="${(hx2 + 8).toFixed(1)}" y="${(py2 + 4).toFixed(1)}" fill="#4338CA" font-size="12" font-weight="800" font-family="JetBrains Mono">2s</text>

    <circle cx="${hx3.toFixed(1)}" cy="${py3.toFixed(1)}" r="5" fill="#EA580C" stroke="#FFF" stroke-width="1.5" />
    <text x="${(hx3 - 12).toFixed(1)}" y="${(py3 - 6).toFixed(1)}" fill="#C2410C" font-size="12" font-weight="800" font-family="JetBrains Mono">3</text>

    <circle cx="${hx4.toFixed(1)}" cy="${py4.toFixed(1)}" r="5" fill="#0284C7" stroke="#FFF" stroke-width="1.5" />
    <text x="${(hx4 - 12).toFixed(1)}" y="${(py4 + 14).toFixed(1)}" fill="#0369A1" font-size="12" font-weight="800" font-family="JetBrains Mono">4</text>

    <!-- Segment Spans -->
    <text x="${((hx4 + hx1) / 2).toFixed(1)}" y="${(py4 - 8).toFixed(1)}" text-anchor="middle" fill="#0369A1" font-size="11" font-weight="800" font-family="JetBrains Mono">q<tspan dy="3" font-size="8.5">L</tspan><tspan dy="-3"> = h₁−h₄</tspan></text>
    <text x="${((hx3 + hx2) / 2).toFixed(1)}" y="${(py3 - 8).toFixed(1)}" text-anchor="middle" fill="#C2410C" font-size="11" font-weight="800" font-family="JetBrains Mono">q<tspan dy="3" font-size="8.5">H</tspan><tspan dy="-3"> = h₂−h₃</tspan></text>
    <text x="${((hx1 + hx2) / 2).toFixed(1)}" y="${(H - pad.b - 8).toFixed(1)}" text-anchor="middle" fill="#4338CA" font-size="10.5" font-weight="800" font-family="JetBrains Mono">w<tspan dy="3" font-size="8.5">comp</tspan><tspan dy="-3"></tspan></text>
  `;
}

/**
 * Hydrate Slides 10, 11, 12, 14, 15 elements directly from cycle_0d.json and cfd_validation.json.
 * @param {object} cycleData - Parsed cycle_0d.json.
 * @param {object} cfdData - Parsed cfd_validation.json.
 */
export function hydrateSlideMetrics(cycleData, cfdData) {
  const states = cycleData?.states || {};
  const perf = cycleData?.performance || {};
  const meta = cycleData?.metadata || {};
  const cv = cfdData?.cross_validation || {};

  // Slide 10 states table
  const tbody = document.getElementById('ex112-states-tbody');
  if (tbody && states['1']) {
    const phaseLabels = {
      '1': 'Superaq.',
      '2s': 'Isentróp.',
      '2': 'Superaq.',
      '3': 'Sub-resf.',
      '4': `x = ${fmtPt((states['4']?.quality ?? 0.2781) * 100, 1)}%`,
    };
    const order = ['1', '2s', '2', '3', '4'];
    tbody.innerHTML = order
      .map((id) => {
        const st = states[id];
        const cls = id === '4' ? ' class="row-highlight"' : '';
        return `<tr${cls}><td><strong>${st.state_id}</strong></td><td>${fmtPt(st.P_MPa, 2)}</td><td>${fmtPt(st.T_C, 2)}</td><td>${fmtPt(st.h_kJ_kg, 2)}</td><td>${fmtPt(st.s_kJ_kgK, 4)}</td><td>${phaseLabels[id]}</td></tr>`;
      })
      .join('');
  }

  const bindings = {
    delta_t_sup: `${fmtPt(states['1']?.DeltaT_sup_C ?? 8.77, 2)} °C`,
    delta_t_sub: `${fmtPt(states['3']?.DeltaT_sub_C ?? 1.64, 2)} °C`,
    x4_pct: `${fmtPt((states['4']?.quality ?? 0.2781) * 100, 1)}%`,
    q_l_round: `${fmtPt(perf.Q_dot_L_kW ?? 7.9265, 2)} kW`,
    q_l_exact: `${fmtPt(perf.Q_dot_L_kW ?? 7.9265, 4)} kW`,
    w_comp_round: `${fmtPt(perf.W_dot_comp_kW ?? 2.0165, 2)} kW`,
    w_comp_exact: `${fmtPt(perf.W_dot_comp_kW ?? 2.0165, 4)} kW`,
    q_h_round: `${fmtPt(perf.Q_dot_H_kW ?? 9.943, 2)} kW`,
    q_h_exact: `${fmtPt(perf.Q_dot_H_kW ?? 9.943, 4)} kW`,
    eta_c_round: `${fmtPt((perf.eta_C ?? 0.9385) * 100, 1)}%`,
    eta_c_exact: `${fmtPt((perf.eta_C ?? 0.9385) * 100, 2)}%`,
    cop_r: fmtPt(perf.COP_R ?? 3.9308, 2),
    cop_bc: fmtPt(perf.COP_BC ?? 4.9308, 2),
    tr_badge: `${fmtPt(meta.tons_of_refrigeration ?? 2.25, 2)} TR`,
  };

  document.querySelectorAll('[data-cycle0d]').forEach((el) => {
    const key = el.getAttribute('data-cycle0d');
    if (key in bindings) {
      el.textContent = bindings[key];
    }
  });

  const cfdBindings = {
    t_wall_min_pill: `T<sub>parede,min</sub> = ${fmtPt(cv.T_wall_min_C ?? -4.4335, 2)} °C < 0 °C`,
    eps_q_pill: `ε<sub>Q</sub> = ${fmtPt(cv.eps_Q_pct ?? 0.0299, 3)}% < 1,0% ✓`,
  };

  document.querySelectorAll('[data-cfd]').forEach((el) => {
    const key = el.getAttribute('data-cfd');
    if (key in cfdBindings) {
      el.innerHTML = cfdBindings[key]; // app-generated strings with <sub> markup
    }
  });
}

/**
 * Initialize Slide 14 interactive CFD media viewer tabs.
 */
export function initMediaViewer() {
  const activeImg = document.getElementById('media-active-img');
  const video = document.getElementById('media-active-video');
  const buttons = document.querySelectorAll('#media-viewer .media-thumb-btn');
  if (!activeImg || !buttons.length) return;

  buttons.forEach((btn) => {
    btn.addEventListener('click', () => {
      const isVideo = btn.getAttribute('data-media-kind') === 'video';
      activeImg.hidden = isVideo;
      if (video) {
        video.hidden = !isVideo;
        if (isVideo) video.play().catch(() => {}); // autoplay may be blocked; controls remain
        else video.pause();
      }
      const src = btn.getAttribute('data-media-src');
      const alt = btn.getAttribute('data-media-alt');
      if (src) activeImg.src = src;
      if (alt) activeImg.alt = alt;
      buttons.forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
    });
  });
}

/**
 * Generate offline SVG QR Code on Slide 16 from PRESENTATION_CONFIG.githubPagesUrl.
 */
export async function renderSlide16QrCode() {
  const qrWrap = document.getElementById('slide16-qr');
  const qrUrlEl = document.getElementById('slide16-qr-url');
  if (!qrWrap) return;

  const targetUrl = PRESENTATION_CONFIG.githubPagesUrl;
  if (qrUrlEl) {
    qrUrlEl.textContent = targetUrl;
  }

  const svgStr = await QRCode.toString(targetUrl, {
    type: 'svg',
    margin: 1,
    color: {
      dark: '#0F172A',
      light: '#FFFFFF',
    },
  });
  qrWrap.innerHTML = svgStr;
}
