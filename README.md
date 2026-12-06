# Vapor-Compression Refrigeration & Heat-Pump Cycle: 0D Thermodynamic Modeling & 2D OpenFOAM CFD Cross-Validation

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![OpenFOAM v2512](https://img.shields.io/badge/CFD-OpenFOAM%20v2512%20(buoyantSimpleFoam)-orange.svg)](https://www.openfoam.com/)
[![Presentation](https://img.shields.io/badge/Slides-GitHub%20Pages-brightgreen.svg)](https://marques-svnt.github.io/seminario-sistemas-termicos/)
[![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

Reproducible thermodynamic modeling, 2D OpenFOAM laminar conjugate-style evaporator channel CFD cross-validation, ParaView field rendering, and an offline interactive Reveal.js presentation for a real **R-134a vapor-compression refrigeration and heat-pump cycle** (Power Thermal Systems — Mechanical Engineering, UESC).

**Live Interactive Slides:** [marques-svnt.github.io/seminario-sistemas-termicos](https://marques-svnt.github.io/seminario-sistemas-termicos/)

---

## Overview & Key Results

### 1. 0D Real Vapor-Compression Cycle (R-134a, $\dot{m} = 0.05\text{ kg/s}$)

Modeled in [`analysis/cycle_0d.py`](analysis/cycle_0d.py) with strict `pydantic` / `pandera` schema validation and verified via unit + `hypothesis` property-based tests (First Law closure residual $= 0.0\text{ kW}$, exact identity $\mathrm{COP}_{\mathrm{HP}} - \mathrm{COP}_R = 1.0$).

| Parameter | Computed Value | Reference / Remark |
| :--- | :---: | :--- |
| **State 1** (compressor inlet) | $P_1 = 0.14\text{ MPa},\; T_1 = -10.00\,^\circ\text{C}$ | $h_1 = 246.36\text{ kJ/kg},\; \Delta T_{\text{sup}} = 8.77\,^\circ\text{C}$ |
| **State 2s** (isentropic outlet) | $P_{2s} = 0.80\text{ MPa},\; T_{2s} = 47.58\,^\circ\text{C}$ | $h_{2s} = 284.21\text{ kJ/kg}$ |
| **State 2** (actual compressor outlet) | $P_2 = 0.80\text{ MPa},\; T_2 = 50.00\,^\circ\text{C}$ | $h_2 = 286.69\text{ kJ/kg},\; \eta_C = 93.85\%$ |
| **State 3** (condenser outlet) | $P_3 = 0.72\text{ MPa},\; T_3 = 26.00\,^\circ\text{C}$ | $h_3 = 87.83\text{ kJ/kg},\; \Delta T_{\text{sub}} = 1.64\,^\circ\text{C}$ |
| **State 4** (expansion valve outlet) | $P_4 = 0.15\text{ MPa},\; T_4 = -17.19\,^\circ\text{C}$ | $h_4 = 87.83\text{ kJ/kg},\; x_4 = 27.81\%$ |
| **Cooling Capacity ($\dot{Q}_L$)** | **7.9265 kW** (`7926.50 W`) | $2.2538\text{ TR}$ |
| **Compressor Power ($\dot{W}_{\text{comp}}$)** | **2.0165 kW** | — |
| **Condenser Rejection ($\dot{Q}_H$)** | **9.9430 kW** | $|\dot{Q}_L + \dot{W}_{\text{comp}} - \dot{Q}_H| = 0.0\text{ kW}$ |
| **Performance Coefficients** | **$\mathrm{COP}_R = 3.93$** / **$\mathrm{COP}_{\mathrm{BC}} = 4.93$** | Exact $\mathrm{COP}_{\mathrm{BC}} - \mathrm{COP}_R = 1.0$ |

### 2. 0D vs. 2D OpenFOAM Evaporator Cross-Validation & Mesh Independence

The 0D cooling load ($\dot{Q}_L = 7.9265\text{ kW}$) is coupled to an air-side laminar parallel-plate evaporator array ($N = 150$ channels, $H = 4\text{ mm}$, $W = 0.50\text{ m}$, $L = 0.35\text{ m}$, $U_{\text{in}} = 1.80\text{ m/s}$, $T_{\text{in}} = 25.00\,^\circ\text{C}$, $Re_{D_h} = 957.88$, $q''_{\text{wall}} = -301.96\text{ W/m}^2$) and solved with **`buoyantSimpleFoam`** (OpenFOAM v2512) on two structured meshes (`140×30` and `280×60`, residuals $< 10^{-5}$ in all fields):

| Metric | 0D / Analytical | Coarse (`140×30`, 4.2k cells) | Fine (`280×60`, 16.8k cells) | Error / Check |
| :--- | :---: | :---: | :---: | :--- |
| Wall Heat Load ($\dot{Q}_{\text{wall}}$) | `7926.50 W` | `7926.50 W` | `7926.50 W` | $\varepsilon_{\text{wall}} = 3.15 \times 10^{-7}\%$ |
| Enthalpy Balance ($\dot{Q}_{\text{ent}}$) | `7926.50 W` | `7925.95 W` | `7924.13 W` | **$\varepsilon_Q = 0.0299\%$** ($< 1\%$) |
| Outlet Bulk Temperature ($T_{\text{out}}$) | `12.88 °C` | `12.8819 °C` | `12.8847 °C` | **$\Delta T_{\text{out}} = +0.0036\text{ K}$** |
| Minimum Wall Temperature ($T_{\text{wall,min}}$) | `-4.6848 °C` | `-4.4613 °C` | **`-4.4335 °C`** | Frost risk ($< 0\,^\circ\text{C}$), satisfies 2nd Law ($> T_4$) |
| Pressure Drop ($\Delta P$) | `8.5523 Pa` (FD) | `9.8730 Pa` | `9.9160 Pa` | Includes hydrodynamic entrance region ($L_h = 84.3\text{ mm}$) |
| Iterations (final residual) | — | `222` (`9.36e-7`) | `775` (`9.97e-7`) | Mesh diff.: $0.02\%$ in $T_{\text{out}}$, $0.43\%$ in $\Delta P$ |

### CFD Field Visualizations

| Temperature Field ($T$) | Velocity Magnitude Field ($U$) |
| :---: | :---: |
| ![Temperature Field](presentation/public/media/field_T.png) | ![Velocity Field](presentation/public/media/field_U.png) |

![Thermal Boundary Layer](presentation/public/media/thermal_boundary_layer.png)

---

## Repository Structure

```text
.
├── analysis/
│   ├── cycle_0d.py                  # 0D R-134a cycle solver (Pydantic + Pandera contracts)
│   └── extract_cfd_validation.py    # OpenFOAM post-processing & 0D-vs-2D cross-validation
├── openfoam/
│   └── evaporator_channel_2d/       # OpenFOAM v2512 case template, coarse/fine runs, Allrun/Allclean
├── paraview/
│   └── render_fields.py             # Automated 2D/3D field & animation rendering scripts
├── presentation/                    # Self-contained offline Reveal.js 5.1 + Vite 5.4 slide deck (KaTeX, Chart.js)
├── tests/                           # Unit, Hypothesis property-based, and E2E test suites
├── .github/workflows/
│   └── deploy-pages.yml             # Automated GitHub Pages build & deployment
├── MORNING_REPORT.md                # Detailed verification gate log (PT-BR)
└── pyproject.toml                   # Python 3.12+ dependencies, Ruff & Black configuration
```

---

## Quick Start & Reproducibility

### 1. Python Environment & Tests

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Run unit, Hypothesis property-based, and E2E tests + linting
pytest -v
ruff check analysis/ paraview/ tests/
black --check analysis/ paraview/ tests/
```

### 2. Re-run 2D OpenFOAM CFD Simulation (Docker)

```bash
./openfoam/evaporator_channel_2d/Allrun
```

### 3. Run Interactive Presentation Locally

```bash
cd presentation
npm ci
npm run dev
# Or build and serve the fully offline static bundle:
npm run build
python3 -m http.server 4173 -d dist
```

---

## Authors

Developed for **Power Thermal Systems (Sistemas Térmicos de Potência)** — Mechanical Engineering, Universidade Estadual de Santa Cruz (UESC), Dec 2026:

- Gabriel Marques de Andrade
- Guilherme de Jesus Meira
- Kauan Teixeira da Hora
- Vinícius Paiva de Oliveira
