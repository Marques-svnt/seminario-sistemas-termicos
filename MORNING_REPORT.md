# Relatório Matinal Consolidado — Seminário de Sistemas Térmicos de Potência

**Tema:** Ciclo de Refrigeração e Bomba de Calor (Análise 0D R-134a + Simulação OpenFOAM 2D + Apresentação Interativa Offline)  
**Apresentação:** 02/12/2026 — Integrantes: Vinícius Paiva, Kauan Teixeira da Hora, Guilherme Meira e Gabriel Marques  
**Data de geração do relatório:** 2026-12-01  

---

## 1. Resumo de Status dos Gates (F0, F1, F2, F3 e E2E)

| Gate / Fase | Escopo | Status | Evidência & Contagem Exata |
|---|---|---|---|
| **F0 — Núcleo 0D** | `analysis/cycle_0d.py`, `tests/test_cycle_0d.py`, `presentation/public/data/cycle_0d.json` | **APROVADO** | `11 passed` (`pytest tests/test_cycle_0d.py -v`: 8 unitários + 3 baseados em propriedades `hypothesis`); resíduos de 1ª Lei e `COP_BC - COP_R - 1` iguais a `0,0`; AST hygiene 100% (`_interp_isobar` e `_interp_isobar_s` documentados). |
| **F1 — OpenFOAM 2D & Mídia** | `openfoam/evaporator_channel_2d/`, `analysis/extract_cfd_validation.py`, `tests/test_cfd_validation.py`, `paraview/render_fields.py` | **APROVADO** | `7 passed` (`pytest tests/test_cfd_validation.py -v`: 5 unitários + 2 `hypothesis`); Docker OpenFOAM v2512 (`buoyantSimpleFoam`) convergido `< 1e-5` em `140×30` (222 it.) e `280×60` (775 it.); `eps_Q = 0,0299%`; 3 PNGs `2400×1350` em `presentation/public/media/`. |
| **F2 — Apresentação Web Offline** | `presentation/` (Reveal.js 5.1 + Vite 5.4, 16 slides, 3 widgets, `@fontsource`, KaTeX, Chart.js, QRCode) | **APROVADO** | `npm run build` com exit code `0`; zero referências a `"Caderno"` ou termos proibidos em `presentation/dist/`; zero CDNs externas em `dist/` (exceto URL configurável do QR Code no Slide 16); notas bibliográficas nos Slides 2–15 e consolidadas no Slide 16. |
| **F3 — Deploy & Relatório** | `.gitignore`, `.github/workflows/deploy-pages.yml`, `MORNING_REPORT.md` | **APROVADO** | Workflow GitHub Actions validado com `yaml.safe_load` (`actions/checkout@v4`, `setup-node@v4` Node 22, `npm ci && npm run build` em `presentation`, `upload-pages-artifact@v3`, `deploy-pages@v4`); `MORNING_REPORT.md` sincronizado com JSONs reais. |
| **E2E — Suíte Caixa-Opaca & Qualidade** | `tests/e2e/test_seminar_e2e.py`, `ruff`, `black` | **APROVADO** | `43 passed` no total (`pytest -v`: `11` F0 + `7` F1 + `25` E2E Tiers 1–4); `ruff check analysis/ paraview/ tests/` (`0` erros); `black --check analysis/ paraview/ tests/` (`9 files would be left unchanged`). |

---

## 2. Tabela Numérica Consolidada: Ciclo 0D (Ex. 11-2) e Validação Cruzada 0D vs. OpenFOAM 2D

### 2.1 Ciclo de Compressão a Vapor 0D (R-134a, $\dot{m} = 0,05\text{ kg/s}$, Çengel Ex. 11-2)

| Parâmetro | Valor Computado (`cycle_0d.json`) | Referência Analítica / Observação |
|---|---|---|
| Estado 1 (entrada compressor) | $P_1 = 0,14\text{ MPa},\; T_1 = -10,00\,^\circ\text{C}$ | $h_1 = 246,36\text{ kJ/kg},\; s_1 = 0,9724\text{ kJ/(kg}\cdot\text{K)},\; \Delta T_{\text{sup}} = 8,77\,^\circ\text{C}$ |
| Estado 2s (compressão isentrópica) | $P_{2s} = 0,80\text{ MPa},\; T_{2s} = 47,58\,^\circ\text{C}$ | $h_{2s} = 284,21\text{ kJ/kg}$ ($284,2095\text{ kJ/kg}$), $s_{2s} = 0,9724\text{ kJ/(kg}\cdot\text{K)}$ |
| Estado 2 (saída compressor real) | $P_2 = 0,80\text{ MPa},\; T_2 = 50,00\,^\circ\text{C}$ | $h_2 = 286,69\text{ kJ/kg},\; s_2 = 0,9802\text{ kJ/(kg}\cdot\text{K)}$ |
| Estado 3 (saída condensador) | $P_3 = 0,72\text{ MPa},\; T_3 = 26,00\,^\circ\text{C}$ | $h_3 = 87,83\text{ kJ/kg},\; T_{\text{sat},3} = 27,638\,^\circ\text{C},\; \Delta T_{\text{sub}} = 1,638\,^\circ\text{C}$ |
| Estado 4 (saída válvula de expansão) | $P_4 = 0,15\text{ MPa},\; T_4 = -17,19\,^\circ\text{C}$ ($-17,185\,^\circ\text{C}$) | $h_4 = 87,83\text{ kJ/kg},\; x_4 = 27,81\%$ ($0,27814$) |
| Capacidade de Refrigeração ($\dot{Q}_L$) | **7,9265 kW** (`7926,50 W`) | $2,2538\text{ TR}$ ($1\text{ TR} = 3,517\text{ kW}$) |
| Potência do Compressor ($\dot{W}_{\text{comp}}$) | **2,0165 kW** | $\eta_C = 93,85\%$ |
| Rejeição de Calor no Condensador ($\dot{Q}_H$) | **9,9430 kW** | Fechamento 1ª Lei: $|\dot{Q}_L + \dot{W}_{\text{comp}} - \dot{Q}_H| = 0,0\text{ kW}$ |
| Coeficientes de Desempenho | **$\text{COP}_R = 3,93$** (`3,9308`) / **$\text{COP}_{\text{BC}} = 4,93$** (`4,9308`) | Identidade exata: $\text{COP}_{\text{BC}} - \text{COP}_R = 1,0$ (resíduo $0,0$) |
| Acoplamento Evaporador 0D $\rightarrow$ 2D | $N = 150$ canais, $H = 4\text{ mm}$, $W = 0,50\text{ m}$, $L = 0,35\text{ m}$ | $U_{\text{in}} = 1,80\text{ m/s}$, $T_{\text{in}} = 25,00\,^\circ\text{C}$, $Re_{D_h} = 957,88 < 1500$, $q''_{\text{wall}} = -301,9619\text{ W/m}^2$ |

### 2.2 Validação Cruzada 0D vs. OpenFOAM 2D (`cfd_validation.json`) e Independência de Malha

| Métrica | Modelo 0D / Analítico | OpenFOAM 2D Grossa (`140×30`, 4.200 cél.) | OpenFOAM 2D Refinada (`280×60`, 16.800 cél.) | Desvio / Critério |
|---|---|---|---|---|
| Fluxo Térmico Total na Parede ($\dot{Q}_{\text{wall}}$) | `7926,50 W` (`7,9265 kW`) | `7926,50 W` | `7926,50 W` | $\varepsilon_{\text{wall}} = 3{,}15\times 10^{-7}\%$ |
| Balanço Entálpico Total ($\dot{Q}_{\text{ent}}$) | `7926,50 W` (`7,9265 kW`) | `7925,95 W` | `7924,13 W` | **$\varepsilon_Q = 0,0299\%$** ($< 1{,}0\%$) |
| Temperatura Bulk de Saída ($T_{\text{out}}$) | `12,88 °C` (`286,0311 K`) | `12,8819 °C` (`286,0319 K`) | `12,8847 °C` (`286,0347 K`) | **$\Delta T_{\text{out}} = +0,0036\text{ K}$** ($|\Delta T_{\text{out}}| < 0{,}2\text{ K}$) |
| Temperatura Mínima da Parede ($T_{\text{wall,min}}$) | `-4,6848 °C` (analítico $Nu_{fd}$) | `-4,4613 °C` (`268,6887 K`) | **`-4,4335 °C`** (`268,7165 K`) | $< 0\,^\circ\text{C}$ (risco de geada) e $> T_4 = -17,185\,^\circ\text{C}$ (2ª Lei OK) |
| Perda de Carga ($\Delta P$) | `8,5523 Pa` (desenvolvido) | `9,8730 Pa` | `9,9160 Pa` | Inclui região de entrada hidrodinâmica ($L_h = 84,3\text{ mm}$) |
| Iterações e Resíduo Máximo Final | — | `222` it. (`h = 9,36e-7 < 1e-5`) | `775` it. (`h = 9,97e-7 < 1e-5`) | Convergência $< 10^{-5}$ em todos os campos (`Ux`, `Uy`, `p_rgh`, `h`) |

**Independência de Malha (`140×30` vs. `280×60`):**
- Diferença relativa em $T_{\text{out}}$ (`°C`): `0,0216%`
- Diferença relativa em $\dot{Q}_{\text{ent}}$: `0,0230%`
- Diferença relativa em $T_{\text{wall,min}}$ (`°C`): `0,6272%`
- Diferença relativa em $\Delta P$: `0,4336%`

---

## 3. Configuração do QR Code (Slide 16)

Para apontar o QR Code do Slide 16 para a URL definitiva do GitHub Pages:

1. Edite a propriedade `PRESENTATION_CONFIG.githubPagesUrl` no arquivo **`presentation/src/config.js`** (atualmente configurada como `'https://gabrielmarques-uesc.github.io/seminario-sistemas-termicos/'`).
2. Recompile o bundle estático:
   ```bash
   cd presentation && npm run build
   ```

---

## 4. Comandos Rápidos (1 Linha)

- **Abrir a apresentação 100% offline:**
  ```bash
  python3 -m http.server 4173 -d presentation/dist
  ```
  *(Em seguida, abrir `http://localhost:4173` no navegador.)*

- **Exportar PDF dos slides (via Chrome/Chromium):**
  Abrir `http://localhost:4173/?print-pdf` no Chrome/Chromium e imprimir para PDF (layout paisagem 16:9, margens **Nenhuma**, opção **Gráficos de segundo plano** ativada).

- **Re-executar a simulação OpenFOAM 2D via Docker:**
  ```bash
  ./openfoam/evaporator_channel_2d/Allrun
  ```

- **Re-executar toda a suíte de testes e qualidade:**
  ```bash
  ./.venv/bin/pytest -v && ./.venv/bin/ruff check analysis/ paraview/ tests/ && ./.venv/bin/black --check analysis/ paraview/ tests/
  ```

---

## 5. Verificações de Conformidade & Ressalvas

- **Zero referências a `"Caderno"`:** Verificado em `presentation/dist/`, `presentation/src/`, `presentation/index.html`, `analysis/`, `paraview/` e `openfoam/` (`0` ocorrências; zero ocorrências de termos proibidos como `"Rankine Inverso"` ou `"COP_HP"`).
- **Zero CDNs externas em `presentation/dist/`:** Fontes (`@fontsource/plus-jakarta-sans`, `@fontsource/jetbrains-mono`), KaTeX, Chart.js, Reveal.js e QRCode estão integralmente empacotados no bundle local (`base: './'`). A única URL externa presente é a string configurável de destino do QR Code no Slide 16 (`presentation/src/config.js`).
- **Notas bibliográficas obrigatórias:** Presentes no rodapé dos Slides 2 a 15 e consolidadas no Slide 16 (citando Çengel & Boles 7ª ed., Van Wylen et al. 4ª ed., Incropera et al., White, ASHRAE Fundamentals e OpenCFD OpenFOAM User Guide).
- **Ressalvas operacionais para o deploy matinal:**
  1. **URL placeholder do QR Code:** `presentation/src/config.js` contém a URL provisória `https://gabrielmarques-uesc.github.io/seminario-sistemas-termicos/`. Caso o nome de usuário ou repositório no GitHub seja diferente, atualize `presentation/src/config.js` e execute `cd presentation && npm run build` antes do commit/push.
  2. **Repositório Git remoto:** O diretório de trabalho ainda não está inicializado como repositório Git (`.git` ausente). Antes de acionar o deploy automático via `.github/workflows/deploy-pages.yml`, execute `git init`, adicione o remoto do GitHub, faça `git push -u origin main` e habilite **Settings → Pages → Source: GitHub Actions** no repositório.
