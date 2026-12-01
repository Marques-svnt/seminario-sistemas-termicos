"""High-resolution scientific visualization renderer for OpenFOAM 2D evaporator results.

Reads genuine fine-mesh (280x60) OpenFOAM v2512 ASCII field outputs (C, T, U, and
boundary patches) plus cfd_validation.json and cycle_0d.json, then renders three
publication-grade, light-background PNG figures (>= 1920 px wide) into
presentation/public/media/:
  1. field_T.png — 2D temperature field T(x, y) highlighting the thermal boundary layer
     and frost-risk zone (T < 0 degC).
  2. field_U.png — 2D velocity magnitude |U(x, y)| highlighting laminar Poiseuille
     hydrodynamic development (Re_Dh = 958).
  3. thermal_boundary_layer.png — Axial T_bulk(x) & T_wall(x) evolution + outlet
     transverse profiles T(y) and U(y).
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import FancyArrowPatch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from analysis.extract_cfd_validation import (  # noqa: E402
    KELVIN_OFFSET,
    _extract_patch_block,
    parse_block_mesh_dict,
    parse_openfoam_scalar_list,
    parse_openfoam_vector_list,
)

logger = logging.getLogger(__name__)

# Semantic Thermal Editorial Palette (aligned with presentation tokens.css & Okabe-Ito)
COLOR_BG = "#FFFFFF"
COLOR_TEXT = "#0F172A"
COLOR_MUTED = "#475569"
COLOR_BORDER = "#CBD5E1"
COLOR_COLD = "#0284C7"
COLOR_HOT = "#EA580C"
COLOR_WORK = "#4F46E5"
COLOR_OK = "#059669"
COLOR_FROST_FILL = "#E0F2FE"


@dataclass(frozen=True, slots=True)
class FineMeshField2D:
    """Structured 2D fine-mesh OpenFOAM field arrays padded to channel boundaries."""

    x_nodes_mm: np.ndarray
    y_nodes_mm: np.ndarray
    t_grid_c: np.ndarray
    u_mag_grid: np.ndarray
    ux_grid: np.ndarray
    t_bottom_wall_c: np.ndarray
    x_wall_mm: np.ndarray


def configure_matplotlib_style() -> None:
    """Configures publication-grade Matplotlib typography and light editorial styling."""
    plt.rcParams.update(
        {
            "figure.facecolor": COLOR_BG,
            "axes.facecolor": COLOR_BG,
            "savefig.facecolor": COLOR_BG,
            "text.color": COLOR_TEXT,
            "axes.labelcolor": COLOR_TEXT,
            "axes.edgecolor": COLOR_MUTED,
            "xtick.color": COLOR_TEXT,
            "ytick.color": COLOR_TEXT,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
            "font.size": 10.5,
            "axes.titlesize": 12.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 11.0,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
            "figure.titlesize": 13.5,
            "figure.titleweight": "bold",
            "axes.linewidth": 0.9,
            "grid.linewidth": 0.5,
            "grid.alpha": 0.35,
        }
    )


def load_fine_mesh_field_2d(case_dir: Path, latest_time: int) -> FineMeshField2D:
    """Loads genuine fine-mesh OpenFOAM 2D fields and pads to exact wall/inlet edges.

    Args:
        case_dir: Path to ``openfoam/evaporator_channel_2d/mesh_fine_280x60``.
        latest_time: Converged iteration directory integer.

    Returns:
        FineMeshField2D instance ready for contour/pcolormesh plotting.
    """
    mesh_meta = parse_block_mesh_dict(case_dir / "system" / "blockMeshDict")
    nx, ny = mesh_meta.nx, mesh_meta.ny
    time_dir = case_dir / str(latest_time)

    c_text = (time_dir / "C").read_text(encoding="utf-8")
    t_text = (time_dir / "T").read_text(encoding="utf-8")
    u_text = (time_dir / "U").read_text(encoding="utf-8")

    coords = parse_openfoam_vector_list(c_text.split("boundaryField", maxsplit=1)[0])
    temp_k = parse_openfoam_scalar_list(t_text.split("boundaryField", maxsplit=1)[0])
    vel = parse_openfoam_vector_list(u_text.split("boundaryField", maxsplit=1)[0])

    order = np.lexsort((coords[:, 0], coords[:, 1]))
    x_cell_mm = coords[order, 0].reshape((ny, nx))[0, :] * 1000.0
    y_cell_mm = coords[order, 1].reshape((ny, nx))[:, 0] * 1000.0
    t_cell_c = temp_k[order].reshape((ny, nx)) - KELVIN_OFFSET
    ux_cell = vel[order, 0].reshape((ny, nx))
    uy_cell = vel[order, 1].reshape((ny, nx))
    u_mag_cell = np.sqrt(ux_cell**2 + uy_cell**2)

    t_bottom_c = parse_openfoam_scalar_list(_extract_patch_block(t_text, "bottomWall")) - (
        KELVIN_OFFSET
    )
    t_top_c = t_cell_c[-1, :]  # adiabatic zeroGradient boundary
    t_inlet_c = np.full(ny, 298.15 - KELVIN_OFFSET, dtype=np.float64)
    t_outlet_c = t_cell_c[:, -1]  # outflow zeroGradient via inletOutlet

    # Pad interior cell centers with exact boundary patch values at y=0, y=H, x=0, x=L
    y_nodes = np.concatenate(([0.0], y_cell_mm, [mesh_meta.H_m * 1000.0]))
    x_nodes = np.concatenate(([0.0], x_cell_mm, [mesh_meta.L_m * 1000.0]))

    t_pad = np.empty((ny + 2, nx + 2), dtype=np.float64)
    t_pad[1:-1, 1:-1] = t_cell_c
    t_pad[0, 1:-1] = t_bottom_c
    t_pad[-1, 1:-1] = t_top_c
    t_pad[1:-1, 0] = t_inlet_c
    t_pad[1:-1, -1] = t_outlet_c
    t_pad[0, 0] = 0.5 * (t_bottom_c[0] + t_inlet_c[0])
    t_pad[-1, 0] = 0.5 * (t_top_c[0] + t_inlet_c[-1])
    t_pad[0, -1] = t_bottom_c[-1]
    t_pad[-1, -1] = t_top_c[-1]

    ux_pad = np.zeros((ny + 2, nx + 2), dtype=np.float64)
    ux_pad[1:-1, 1:-1] = ux_cell
    ux_pad[1:-1, 0] = 1.80
    ux_pad[1:-1, -1] = ux_cell[:, -1]

    u_mag_pad = np.zeros((ny + 2, nx + 2), dtype=np.float64)
    u_mag_pad[1:-1, 1:-1] = u_mag_cell
    u_mag_pad[1:-1, 0] = 1.80
    u_mag_pad[1:-1, -1] = u_mag_cell[:, -1]

    return FineMeshField2D(
        x_nodes_mm=x_nodes,
        y_nodes_mm=y_nodes,
        t_grid_c=t_pad,
        u_mag_grid=u_mag_pad,
        ux_grid=ux_pad,
        t_bottom_wall_c=t_bottom_c,
        x_wall_mm=x_cell_mm,
    )


def render_temperature_field(
    field: FineMeshField2D,
    cfd_data: dict[str, object],
    cycle_data: dict[str, object],
    output_path: Path,
) -> None:
    """Renders 2D temperature field field_T.png (>= 1920 px wide) with frost-risk isotherm."""
    coupling = cycle_data["coupling_2d"]  # type: ignore[index]
    cv = cfd_data["cross_validation"]  # type: ignore[index]
    l_t_mm = float(coupling["L_t_m"]) * 1000.0  # type: ignore[index]
    t_wall_min_c = float(cv["T_wall_min_C"])  # type: ignore[index]
    t_out_cfd_c = float(cv["T_out_CFD_K"]) - KELVIN_OFFSET  # type: ignore[index]
    q_wall = float(coupling["q_wall_W_m2"])  # type: ignore[index]

    # Locate exact axial position where bottomWall crosses 0 degC
    idx_zero = np.where(field.t_bottom_wall_c <= 0.0)[0]
    x_frost_mm = float(field.x_wall_mm[idx_zero[0]]) if idx_zero.size > 0 else 150.0

    fig, ax = plt.subplots(figsize=(8.0, 4.5), dpi=300)
    fig.subplots_adjust(left=0.09, right=0.87, top=0.79, bottom=0.22)

    x_mesh, y_mesh = np.meshgrid(field.x_nodes_mm, field.y_nodes_mm)
    norm = TwoSlopeNorm(vmin=-5.0, vcenter=11.0, vmax=25.0)
    mesh_plot = ax.pcolormesh(
        x_mesh,
        y_mesh,
        field.t_grid_c,
        cmap="RdBu_r",
        norm=norm,
        shading="gouraud",
        rasterized=True,
    )

    # Highlight 0 degC isotherm (frost threshold) cleanly
    contour_zero = ax.contour(
        x_mesh,
        y_mesh,
        field.t_grid_c,
        levels=[0.0],
        colors=["#0F172A"],
        linewidths=[1.8],
        linestyles=["--"],
    )
    ax.clabel(contour_zero, fmt={0.0: "Isoterma 0 °C"}, inline=True, fontsize=8.5)

    # Mark thermal entrance length L_t
    ax.axvline(l_t_mm, color="#334155", linestyle=":", linewidth=1.2, alpha=0.85)
    ax.text(
        l_t_mm,
        4.14,
        f"$L_t = {l_t_mm:.0f}$ mm",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color=COLOR_TEXT,
        fontweight="bold",
    )

    # Top adiabatic wall label above channel bounds (zero overlap with field)
    ax.text(
        95.0,
        4.14,
        "Parede superior adiabática ($\\partial T / \\partial y = 0$)",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color=COLOR_MUTED,
    )

    # Callout for T_wall_min in open area above bottom wall, anchored to (349, 0.0)
    ax.annotate(
        f"$T_{{parede,min}} = {t_wall_min_c:.2f}\\,^\\circ\\mathrm{{C}}$\n(risco de geada)",
        xy=(348.0, 0.08),
        xytext=(276.0, 1.85),
        fontsize=8.5,
        fontweight="bold",
        color=COLOR_TEXT,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFFFF", edgecolor=COLOR_COLD, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color="#0F172A", lw=1.2, connectionstyle="arc3,rad=0.15"),
    )

    # Callout for frost onset on bottomWall
    ax.annotate(
        f"Início $T < 0\\,^\\circ\\mathrm{{C}}$\n($x \\approx {x_frost_mm:.0f}$ mm)",
        xy=(x_frost_mm, 0.05),
        xytext=(128.0, 1.35),
        fontsize=8.0,
        color=COLOR_TEXT,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFFFFF", edgecolor=COLOR_MUTED, alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="#334155", lw=1.0),
    )

    # Colorbar on the right
    cax = fig.add_axes([0.89, 0.22, 0.018, 0.57])
    cbar = fig.colorbar(mesh_plot, cax=cax)
    cbar.set_label("Temperatura $T$ (°C)", fontsize=9.5, fontweight="bold", labelpad=8)
    cbar.set_ticks([-5, 0, 5, 10, 15, 20, 25])

    ax.set_xlim(0.0, 350.0)
    ax.set_ylim(0.0, 4.0)
    ax.set_xlabel(
        f"Comprimento axial $x$ (mm)   |   Parede inferior: $q''_{{wall}} = {q_wall:.1f}$ W/m²",
        fontsize=10.0,
        labelpad=6,
    )
    ax.set_ylabel("Altura do canal $y$ (mm)", fontsize=10.0, labelpad=6)
    ax.set_xticks([0, 50, 100, 150, 200, 250, 300, 350])
    ax.set_yticks([0.0, 1.0, 2.0, 3.0, 4.0])

    fig.suptitle(
        "Campo 2D de Temperatura $T(x, y)$ — Canal do Evaporador (280×60)",
        x=0.50,
        y=0.955,
        fontsize=11.5,
    )
    fig.text(
        0.50,
        0.898,
        (
            f"$T_{{in}} = 25{{,}}00\\,^\\circ\\mathrm{{C}}$  |  "
            f"$T_{{out,bulk}} = {t_out_cfd_c:.2f}\\,^\\circ\\mathrm{{C}}$  |  "
            "Escala vertical ampliada (~25×)"
        ),
        ha="center",
        va="center",
        fontsize=9.2,
        color=COLOR_MUTED,
    )
    fig.text(
        0.09,
        0.035,
        (
            "Fonte: OpenFOAM v2512 (buoyantSimpleFoam laminar) acoplado ao "
            "Ex. 11-2 (Çengel & Boles, 7ª ed.)."
        ),
        ha="left",
        va="bottom",
        fontsize=8.0,
        color=COLOR_MUTED,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    logger.info("Rendered 2D temperature field to %s", output_path)


def render_velocity_field(
    field: FineMeshField2D,
    cfd_data: dict[str, object],
    cycle_data: dict[str, object],
    output_path: Path,
) -> None:
    """Renders 2D velocity magnitude field field_U.png (>= 1920 px wide)."""
    coupling = cycle_data["coupling_2d"]  # type: ignore[index]
    fine = cfd_data["meshes"]["fine_280x60"]  # type: ignore[index]
    l_h_mm = float(coupling["L_h_m"]) * 1000.0  # type: ignore[index]
    re_dh = float(coupling["Re_Dh"])  # type: ignore[index]
    u_in = float(coupling["U_in_m_s"])  # type: ignore[index]
    delta_p = float(fine["DeltaP_Pa"])  # type: ignore[index]

    fig, ax = plt.subplots(figsize=(8.0, 4.5), dpi=300)
    fig.subplots_adjust(left=0.09, right=0.87, top=0.79, bottom=0.22)

    x_mesh, y_mesh = np.meshgrid(field.x_nodes_mm, field.y_nodes_mm)
    mesh_plot = ax.pcolormesh(
        x_mesh,
        y_mesh,
        field.u_mag_grid,
        cmap="viridis",
        vmin=0.0,
        vmax=2.72,
        shading="gouraud",
        rasterized=True,
    )

    # Mark hydrodynamic entrance length L_h cleanly without colliding with station labels
    ax.axvline(l_h_mm, color="#FFFFFF", linestyle="--", linewidth=1.6, alpha=0.92)
    ax.text(
        l_h_mm + 2.5,
        4.14,
        f"$L_h = {l_h_mm:.1f}$ mm",
        ha="left",
        va="bottom",
        fontsize=8.5,
        color=COLOR_TEXT,
        fontweight="bold",
    )

    # Overlay crisp normalized velocity profile vectors & profile envelope at x=30 mm and x=280 mm
    for x_station_mm, label_str, label_ha in (
        (30.0, "Perfil $x = 30$ mm", "center"),
        (280.0, "Poiseuille pleno ($x = 280$ mm)", "center"),
    ):
        col_idx = int(np.argmin(np.abs(field.x_nodes_mm - x_station_mm)))
        u_slice = field.ux_grid[:, col_idx]
        x_curve = x_station_mm + 18.0 * (u_slice / 2.70)
        ax.plot(x_curve, field.y_nodes_mm, color="#FFFFFF", linewidth=1.3, alpha=0.9)
        ax.axvline(x_station_mm, color="#E2E8F0", linestyle=":", linewidth=1.0, alpha=0.85)
        y_sample_idx = np.linspace(2, len(field.y_nodes_mm) - 3, 9, dtype=int)
        for yi in y_sample_idx:
            y_val = float(field.y_nodes_mm[yi])
            u_val = float(u_slice[yi])
            arrow_len = 18.0 * (u_val / 2.70)
            if arrow_len > 1.8:
                arrow = FancyArrowPatch(
                    (x_station_mm, y_val),
                    (x_station_mm + arrow_len, y_val),
                    arrowstyle="-|>",
                    mutation_scale=7.5,
                    linewidth=1.0,
                    color="#FFFFFF",
                    alpha=0.95,
                )
                ax.add_patch(arrow)
        ax.text(
            x_station_mm,
            4.14,
            label_str,
            ha=label_ha,
            va="bottom",
            fontsize=8.2,
            color=COLOR_MUTED,
        )

    # Callout for Poiseuille centerline peak placed cleanly in high-velocity core
    u_peak = float(np.max(field.u_mag_grid[:, -2]))
    ax.annotate(
        f"$U_{{máx}} = {u_peak:.2f}$ m/s ($1{{,}}50\\,\\bar{{U}}_{{in}}$)",
        xy=(260.0, 2.0),
        xytext=(182.0, 2.0),
        fontsize=8.5,
        fontweight="bold",
        color=COLOR_TEXT,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFFFFF", edgecolor=COLOR_WORK, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color="#FFFFFF", lw=1.4),
    )

    cax = fig.add_axes([0.89, 0.22, 0.018, 0.57])
    cbar = fig.colorbar(mesh_plot, cax=cax)
    cbar.set_label("Velocidade $|\\mathbf{U}|$ (m/s)", fontsize=9.5, fontweight="bold", labelpad=8)
    cbar.set_ticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])

    ax.set_xlim(0.0, 350.0)
    ax.set_ylim(0.0, 4.0)
    ax.set_xlabel(
        "Comprimento axial $x$ (mm)   |   Condição de não-deslizamento nas paredes",
        fontsize=10.0,
        labelpad=6,
    )
    ax.set_ylabel("Altura do canal $y$ (mm)", fontsize=10.0, labelpad=6)
    ax.set_xticks([0, 50, 100, 150, 200, 250, 300, 350])
    ax.set_yticks([0.0, 1.0, 2.0, 3.0, 4.0])

    fig.suptitle(
        "Campo 2D de Velocidade Laminar $|\\mathbf{U}(x, y)|$ — Canal do Evaporador (280×60)",
        x=0.50,
        y=0.955,
        fontsize=11.5,
    )
    fig.text(
        0.50,
        0.898,
        (
            f"$U_{{in}} = {u_in:.2f}$ m/s  |  $Re_{{D_h}} = {re_dh:.0f} < 1500$  |  "
            f"$\\Delta P_{{CFD}} = {delta_p:.2f}$ Pa  |  Escala vertical ampliada (~25×)"
        ),
        ha="center",
        va="center",
        fontsize=9.2,
        color=COLOR_MUTED,
    )
    fig.text(
        0.09,
        0.035,
        (
            "Fonte: OpenFOAM v2512 (buoyantSimpleFoam, modelo laminar de Stokes) "
            "e White, Mecânica dos Fluidos."
        ),
        ha="left",
        va="bottom",
        fontsize=8.0,
        color=COLOR_MUTED,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    logger.info("Rendered 2D velocity field to %s", output_path)


def render_thermal_boundary_layer(
    cfd_data: dict[str, object],
    cycle_data: dict[str, object],
    output_path: Path,
) -> None:
    """Renders 2-panel axial cooling & outlet thermal boundary layer profile (>= 1920 px)."""
    profiles = cfd_data["profiles"]  # type: ignore[index]
    cv = cfd_data["cross_validation"]  # type: ignore[index]
    t_evap_c = float(cycle_data["states"]["4"]["T_C"])  # type: ignore[index]

    x_mm = np.asarray(profiles["axial_x_m"], dtype=np.float64) * 1000.0  # type: ignore[index]
    t_wall_c = np.asarray(profiles["T_wall_C"], dtype=np.float64)  # type: ignore[index]
    t_bulk_c = np.asarray(profiles["T_bulk_C"], dtype=np.float64)  # type: ignore[index]

    y_mm = np.asarray(profiles["outlet_y_mm"], dtype=np.float64)  # type: ignore[index]
    t_out_y_c = np.asarray(profiles["T_outlet_y_C"], dtype=np.float64)  # type: ignore[index]
    u_out_y = np.asarray(profiles["U_outlet_y_m_s"], dtype=np.float64)  # type: ignore[index]

    t_out_0d_c = float(cv["T_out_0D_K"]) - KELVIN_OFFSET  # type: ignore[index]
    t_wall_min_c = float(cv["T_wall_min_C"])  # type: ignore[index]

    fig, (ax_ax, ax_out) = plt.subplots(1, 2, figsize=(8.0, 4.5), dpi=300)
    fig.subplots_adjust(left=0.08, right=0.96, top=0.71, bottom=0.17, wspace=0.28)

    # --- Panel A: Axial evolution ---
    ax_ax.axhspan(-20.0, 0.0, color=COLOR_FROST_FILL, alpha=0.65, zorder=0)
    ax_ax.plot(
        x_mm,
        t_bulk_c,
        color=COLOR_COLD,
        linewidth=2.0,
        linestyle="-",
        label="$T_{bulk}(x)$ — CFD",
        zorder=3,
    )
    ax_ax.plot(
        x_mm,
        t_wall_c,
        color=COLOR_HOT,
        linewidth=2.0,
        linestyle="-",
        label="$T_{wall}(x)$ — Parede inferior",
        zorder=3,
    )
    ax_ax.axhline(
        0.0,
        color=COLOR_TEXT,
        linewidth=1.2,
        linestyle="--",
        label="Geada ($0\\,^\\circ\\mathrm{C}$)",
        zorder=2,
    )
    ax_ax.axhline(
        t_evap_c,
        color=COLOR_OK,
        linewidth=1.3,
        linestyle="-.",
        label=f"$T_{{evap,4}} = {t_evap_c:.2f}\\,^\\circ\\mathrm{{C}}$",
        zorder=2,
    )
    ax_ax.scatter(
        [350.0],
        [t_out_0d_c],
        color=COLOR_OK,
        marker="D",
        s=36,
        zorder=5,
        label=f"$T_{{out,0D}} = {t_out_0d_c:.2f}\\,^\\circ\\mathrm{{C}}$",
    )

    # Place callout in clean open space between T_bulk and T_wall
    ax_ax.annotate(
        f"$T_{{wall,min}} = {t_wall_min_c:.2f}\\,^\\circ\\mathrm{{C}}$",
        xy=(348.0, t_wall_min_c),
        xytext=(272.0, 5.2),
        fontsize=8.0,
        fontweight="bold",
        color=COLOR_TEXT,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFFFF", edgecolor=COLOR_HOT, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=COLOR_HOT, lw=1.1),
    )

    ax_ax.set_xlim(0.0, 355.0)
    ax_ax.set_ylim(-19.5, 27.0)
    ax_ax.set_xlabel("Posição axial $x$ (mm)", fontsize=10.0)
    ax_ax.set_ylabel("Temperatura (°C)", fontsize=10.0)
    ax_ax.set_title("(a) Evolução Axial e Risco de Geada", fontsize=10.5, y=1.16)
    ax_ax.grid(True, linestyle="--", alpha=0.35)
    ax_ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.02, 0.08),
        fontsize=7.4,
        framealpha=0.95,
        edgecolor=COLOR_BORDER,
        facecolor="#FFFFFF",
    )

    # --- Panel B: Outlet transverse T(y) & U(y) ---
    line_t = ax_out.plot(
        t_out_y_c,
        y_mm,
        color=COLOR_COLD,
        linewidth=2.0,
        linestyle="-",
        marker="o",
        markevery=12,
        markersize=4.0,
        label="$T(y)$ na saída",
    )
    ax_out.axvline(
        0.0,
        color=COLOR_TEXT,
        linewidth=1.2,
        linestyle="--",
        label="Limite $0\\,^\\circ\\mathrm{C}$",
    )
    ax_out.axvspan(-6.0, 0.0, color=COLOR_FROST_FILL, alpha=0.65, zorder=0)

    ax_out_u = ax_out.twiny()
    line_u = ax_out_u.plot(
        u_out_y,
        y_mm,
        color=COLOR_WORK,
        linewidth=1.8,
        linestyle="-.",
        marker="s",
        markevery=12,
        markersize=3.6,
        label="$|\\mathbf{U}(y)|$ (Poiseuille)",
    )

    ax_out.set_xlim(-6.0, 21.0)
    ax_out.set_ylim(0.0, 4.0)
    ax_out_u.set_xlim(0.0, 3.0)
    ax_out.set_xlabel("Temperatura na saída $T(y)$ (°C)", fontsize=10.0, color=COLOR_COLD)
    ax_out.set_ylabel("Altura transversal $y$ (mm)", fontsize=10.0)
    ax_out_u.set_xlabel(
        "Velocidade axial $U_x(y)$ (m/s)",
        fontsize=9.5,
        color=COLOR_WORK,
        labelpad=5,
    )
    ax_out.tick_params(axis="x", colors=COLOR_COLD)
    ax_out_u.tick_params(axis="x", colors=COLOR_WORK)
    ax_out.set_title("(b) Camada-Limite na Saída ($x = 350$ mm)", fontsize=10.5, y=1.16)
    ax_out.grid(True, linestyle="--", alpha=0.35)

    handles = line_t + line_u
    labels = [h.get_label() for h in handles]
    ax_out.legend(
        handles,
        labels,
        loc="center left",
        bbox_to_anchor=(0.02, 0.54),
        fontsize=7.6,
        framealpha=0.95,
        edgecolor=COLOR_BORDER,
        facecolor="#FFFFFF",
    )

    fig.suptitle(
        "Camada-Limite Térmica e Verificação da 2ª Lei ($T_{ar} > T_{parede} > T_{R-134a}$)",
        x=0.50,
        y=0.96,
        fontsize=11.5,
    )
    fig.text(
        0.08,
        0.025,
        (
            "Fonte: OpenFOAM v2512 (malha 280×60) e Incropera et al., "
            "Fundamentos de Transferência de Calor e de Massa."
        ),
        ha="left",
        va="bottom",
        fontsize=8.0,
        color=COLOR_MUTED,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    logger.info("Rendered thermal boundary layer profile figure to %s", output_path)


def render_all_media(repo_root: Path) -> list[Path]:
    """Loads fine-mesh OpenFOAM outputs and generates all three high-res media PNGs.

    Args:
        repo_root: Repository root path.

    Returns:
        List of generated PNG file paths.
    """
    configure_matplotlib_style()
    cfd_path = repo_root / "presentation" / "public" / "data" / "cfd_validation.json"
    cycle_path = repo_root / "presentation" / "public" / "data" / "cycle_0d.json"
    media_dir = repo_root / "presentation" / "public" / "media"

    cfd_data = json.loads(cfd_path.read_text(encoding="utf-8"))
    cycle_data = json.loads(cycle_path.read_text(encoding="utf-8"))
    latest_time = int(cfd_data["meshes"]["fine_280x60"]["latest_time"])
    fine_dir = repo_root / "openfoam" / "evaporator_channel_2d" / "mesh_fine_280x60"

    field = load_fine_mesh_field_2d(case_dir=fine_dir, latest_time=latest_time)

    out_t = media_dir / "field_T.png"
    out_u = media_dir / "field_U.png"
    out_bl = media_dir / "thermal_boundary_layer.png"

    render_temperature_field(field, cfd_data, cycle_data, out_t)
    render_velocity_field(field, cfd_data, cycle_data, out_u)
    render_thermal_boundary_layer(cfd_data, cycle_data, out_bl)
    return [out_t, out_u, out_bl]


def main() -> None:
    """CLI entrypoint generating all CFD presentation media PNGs."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    repo_root = Path(__file__).resolve().parent.parent
    render_all_media(repo_root=repo_root)


if __name__ == "__main__":
    main()
