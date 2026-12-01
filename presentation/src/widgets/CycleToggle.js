/**
 * Interactive Widget 1: CycleToggle (Slide 7)
 * Live 4-way reversing valve switch between Cooling (Modo Refrigeração — Verão)
 * and Heating (Modo Bomba de Calor — Inverno) with animated SVG flow & coil role swap.
 */
export function initCycleToggle(container) {
  if (!container) return;

  let mode = 'cooling'; // 'cooling' | 'heating'

  const render = () => {
    const isCooling = mode === 'cooling';
    const extRole = isCooling ? 'CONDENSADOR' : 'EVAPORADOR';
    const intRole = isCooling ? 'EVAPORADOR' : 'CONDENSADOR';
    const extColor = isCooling ? '#EA580C' : '#0284C7';
    const extBg = isCooling ? '#FFEDD5' : '#E0F2FE';
    const intColor = isCooling ? '#0284C7' : '#EA580C';
    const intBg = isCooling ? '#E0F2FE' : '#FFEDD5';
    const extHeatLabel = isCooling ? '← Rejeita Q̇H (35 °C)' : '→ Absorve Q̇L (4 °C)';
    const intHeatLabel = isCooling ? 'Absorve Q̇L (23 °C) ←' : 'Entrega Q̇H (22 °C) →';

    // Flow animation class reverses when coil direction flips
    const loopFlowClass = isCooling ? 'flow-animated' : 'flow-animated-reverse';

    container.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;">
        <div class="pill-group" role="tablist" aria-label="Modo de operação da válvula de 4 vias">
          <button type="button" class="pill-btn ${isCooling ? 'active cold' : ''}" data-mode="cooling">
            ❄️ Modo Refrigeração (Verão)
          </button>
          <button type="button" class="pill-btn ${!isCooling ? 'active hot' : ''}" data-mode="heating">
            🔥 Modo Bomba de Calor (Inverno)
          </button>
        </div>
        <div class="chip-row">
          <span class="chip work">Compressor unidirecional (S → D)</span>
          <span class="chip ${isCooling ? 'cold' : 'hot'}">${isCooling ? 'Alvo: Q̇<sub>L</sub> interno' : 'Alvo: Q̇<sub>H</sub> interno'}</span>
        </div>
      </div>

      <div class="svg-panel" style="flex:1;padding:8px;">
        <svg viewBox="0 0 860 335" aria-label="Diagrama animado da válvula reversora de 4 vias">
          <defs>
            <marker id="ct-hot" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto">
              <path d="M0,1 L8,5 L0,9 z" fill="#EA580C" />
            </marker>
            <marker id="ct-cold" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto">
              <path d="M0,1 L8,5 L0,9 z" fill="#0284C7" />
            </marker>
          </defs>

          <!-- Outdoor Unit Box (Left) -->
          <rect x="26" y="34" width="180" height="240" rx="14" fill="${extBg}" stroke="${extColor}" stroke-width="2.5" />
          <text x="116" y="60" text-anchor="middle" fill="#0F172A" font-size="13" font-weight="800">Serpentina Externa</text>
          <rect x="46" y="70" width="140" height="24" rx="6" fill="#FFFFFF" stroke="${extColor}" stroke-width="1.5" />
          <text x="116" y="86" text-anchor="middle" fill="${extColor}" font-size="12" font-weight="800" font-family="JetBrains Mono">${extRole}</text>
          <path d="M74,116 L158,116 L74,146 L158,146 L74,176 L158,176 L74,206 L158,206" fill="none" stroke="${extColor}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round" />
          <text x="116" y="252" text-anchor="middle" fill="${extColor}" font-size="12" font-weight="800" font-family="JetBrains Mono">${isCooling ? '← Rejeita Q̇<tspan dy="3" font-size="9">H</tspan><tspan dy="-3"> (35 °C)</tspan>' : '→ Absorve Q̇<tspan dy="3" font-size="9">L</tspan><tspan dy="-3"> (4 °C)</tspan>'}</text>

          <!-- Indoor Unit Box (Right) -->
          <rect x="654" y="34" width="180" height="240" rx="14" fill="${intBg}" stroke="${intColor}" stroke-width="2.5" />
          <text x="744" y="60" text-anchor="middle" fill="#0F172A" font-size="13" font-weight="800">Serpentina Interna</text>
          <rect x="674" y="70" width="140" height="24" rx="6" fill="#FFFFFF" stroke="${intColor}" stroke-width="1.5" />
          <text x="744" y="86" text-anchor="middle" fill="${intColor}" font-size="12" font-weight="800" font-family="JetBrains Mono">${intRole}</text>
          <path d="M702,116 L786,116 L702,146 L786,146 L702,176 L786,176 L702,206 L786,206" fill="none" stroke="${intColor}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round" />
          <text x="744" y="252" text-anchor="middle" fill="${intColor}" font-size="12" font-weight="800" font-family="JetBrains Mono">${isCooling ? 'Absorve Q̇<tspan dy="3" font-size="9">L</tspan><tspan dy="-3"> (23 °C) ←</tspan>' : 'Entrega Q̇<tspan dy="3" font-size="9">H</tspan><tspan dy="-3"> (22 °C) →</tspan>'}</text>

          <!-- 4-Way Reversing Valve (Center Top) -->
          <text x="430" y="16" text-anchor="middle" fill="#0F172A" font-size="12.5" font-weight="800">Válvula Reversora (4 Vias)</text>
          <rect x="335" y="44" width="190" height="84" rx="14" fill="#FFFFFF" stroke="#0F172A" stroke-width="2.5" />
          <rect x="${isCooling ? 350 : 462}" y="52" width="48" height="14" rx="7" fill="${isCooling ? '#0284C7' : '#EA580C'}" />
          <text x="430" y="118" text-anchor="middle" fill="#475569" font-size="10.5" font-weight="700" font-family="JetBrains Mono">${isCooling ? 'D → Ext | Int → S' : 'D → Int | Ext → S'}</text>

          ${
            isCooling
              ? `
              <path d="M430,66 Q390,84 335,84" fill="none" stroke="#EA580C" stroke-width="4.5" />
              <path d="M525,84 Q470,84 430,104" fill="none" stroke="#0284C7" stroke-width="4.5" />
            `
              : `
              <path d="M430,66 Q470,84 525,84" fill="none" stroke="#EA580C" stroke-width="4.5" />
              <path d="M335,84 Q390,84 430,104" fill="none" stroke="#0284C7" stroke-width="4.5" />
            `
          }

          <!-- Compressor -->
          <circle cx="430" cy="198" r="32" fill="#EEF2FF" stroke="#4F46E5" stroke-width="3" />
          <text x="430" y="195" text-anchor="middle" fill="#4338CA" font-size="11.5" font-weight="800">Comp.</text>
          <text x="430" y="211" text-anchor="middle" fill="#4F46E5" font-size="11" font-weight="700" font-family="JetBrains Mono">Ẇ<tspan dy="3" font-size="8.5">comp</tspan></text>

          <!-- Suction Line -->
          <path d="M430,128 L430,166" stroke="#0284C7" stroke-width="4" />
          <path d="M430,128 L430,166" stroke="#BAE6FD" stroke-width="2" class="flow-animated" />
          <text x="444" y="150" fill="#0369A1" font-size="11" font-weight="800" font-family="JetBrains Mono">S</text>

          <!-- Discharge Line -->
          <path d="M462,198 L548,198 L548,28 L430,28 L430,44" fill="none" stroke="#EA580C" stroke-width="4" />
          <path d="M462,198 L548,198 L548,28 L430,28 L430,44" fill="none" stroke="#FED7AA" stroke-width="2" class="flow-animated" />
          <text x="556" y="114" fill="#C2410C" font-size="11" font-weight="800" font-family="JetBrains Mono">D (Descarga)</text>

          <!-- Left Vapor Pipe -->
          <path d="M335,84 L206,84" fill="none" stroke="${extColor}" stroke-width="4.5" />
          <path d="M335,84 L206,84" fill="none" stroke="#FFFFFF" stroke-width="2" class="${loopFlowClass}" />

          <!-- Right Vapor Pipe -->
          <path d="M525,84 L654,84" fill="none" stroke="${intColor}" stroke-width="4.5" />
          <path d="M525,84 L654,84" fill="none" stroke="#FFFFFF" stroke-width="2" class="${loopFlowClass}" />

          <!-- Liquid Line + Expansion Valve -->
          <path d="M206,246 L206,294 L654,294 L654,246" fill="none" stroke="#475569" stroke-width="4" />
          <path d="M206,294 L654,294" fill="none" stroke="#FFFFFF" stroke-width="2" class="${loopFlowClass}" />
          <polygon points="414,280 446,294 414,308" fill="#FFFFFF" stroke="#0F172A" stroke-width="2" />
          <polygon points="446,280 414,294 446,308" fill="#FFFFFF" stroke="#0F172A" stroke-width="2" />
          <text x="430" y="322" text-anchor="middle" fill="#334155" font-size="11.5" font-weight="800" font-family="JetBrains Mono">Válvula de Expansão (h₄ = h₃)</text>
        </svg>
      </div>

      <div class="grid-3" style="height:auto;">
        <div class="kpi-card ${isCooling ? 'card-cold' : 'card-hot'}" style="padding:8px 12px;">
          <span class="kpi-label">Efeito Útil Desejado</span>
          <span class="kpi-value ${isCooling ? 'cold' : 'hot'}" style="font-size:18px;">${isCooling ? 'Q̇<sub>L</sub> (Resfriar Sala)' : 'Q̇<sub>H</sub> (Aquecer Sala)'}</span>
        </div>
        <div class="kpi-card card-work" style="padding:8px 12px;">
          <span class="kpi-label">Indicador Ativo</span>
          <span class="kpi-value work" style="font-size:18px;">${isCooling ? 'COP<sub>R</sub> = Q̇<sub>L</sub> / Ẇ<sub>comp</sub>' : 'COP<sub>BC</sub> = COP<sub>R</sub> + 1'}</span>
        </div>
        <div class="kpi-card card-ok" style="padding:8px 12px;">
          <span class="kpi-label">Sentido na Serpentina</span>
          <span class="kpi-value ok" style="font-size:18px;">${isCooling ? 'Int: Evap · Ext: Cond' : 'Int: Cond · Ext: Evap'}</span>
        </div>
      </div>
    `;

    container.querySelectorAll('button[data-mode]').forEach((btn) => {
      btn.addEventListener('click', () => {
        mode = btn.getAttribute('data-mode');
        render();
      });
    });
  };

  render();
}
