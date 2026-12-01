"""3D animation of the evaporator channel bank with tracer particles in the OpenFOAM field.

The OpenFOAM case is steady (buoyantSimpleFoam), so the "fluid motion" shown here is
tracer particles advected through the converged fine-mesh (280x60) velocity field u(y, x)
and coloured by the converged temperature field T(x, y). No transient is implied.

Scene 1: overview of the 150-channel bank (L x W = 0.35 x 0.50 m), plates coloured by
the simulated wall temperature. Scene 2: one channel extruded along the span, side face
showing T(x, y) and tracers moving in slow motion.

Output: presentation/public/media/evaporator_3d.mp4 (+ evaporator_3d_poster.png).
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import imageio_ffmpeg
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import animation, cm  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from scipy.interpolate import RegularGridInterpolator  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from paraview.render_fields import (  # noqa: E402
    COLOR_MUTED,
    COLOR_TEXT,
    FineMeshField2D,
    configure_matplotlib_style,
    load_fine_mesh_field_2d,
)

logger = logging.getLogger(__name__)

FPS = 30
OVERVIEW_FRAMES = 150  # 5 s
CHANNEL_FRAMES = 300  # 10 s
VIDEO_TRANSIT_S = 4.0  # on-screen time for a mean-velocity tracer to cross L
N_PLATES_SHOWN = 16  # 150 channels drawn as 16 plates (each ~ 10 channels)
NORM = TwoSlopeNorm(vmin=-5.0, vcenter=11.0, vmax=25.0)  # same scale as field_T.png
CMAP = plt.get_cmap("RdBu_r")


def advect_particles(
    pos: np.ndarray,
    u_interp: RegularGridInterpolator,
    dt_s: float,
    l_mm: float,
    h_mm: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Advances tracers (x_mm, y_mm) one explicit Euler step in u_x(y, x).

    Tracers leaving the outlet are re-injected at the inlet with flux-weighted height,
    so the on-screen density matches the mass flux profile.

    Args:
        pos: Array (n, 2) with columns x_mm, y_mm.
        u_interp: Interpolator of u_x [m/s] on (y_mm, x_mm).
        dt_s: Physical time step [s].
        l_mm: Channel length [mm].
        h_mm: Channel height [mm].
        rng: Random generator for re-injection.

    Returns:
        New array (n, 2) with every tracer inside [0, L] x [0, H].
    """
    # shortcut: u_y ~ 1e-3 u_x (developed laminar flow) is neglected; add it for 3D pathlines.
    ux = u_interp(np.column_stack((pos[:, 1], pos[:, 0])))
    new = pos.copy()
    new[:, 0] += np.maximum(ux, 0.0) * dt_s * 1000.0
    out = new[:, 0] > l_mm
    if out.any():
        new[out, 0] -= l_mm
        new[out, 1] = _flux_weighted_heights(int(out.sum()), h_mm, rng)
    new[:, 0] = np.clip(new[:, 0], 0.0, l_mm)
    return new


def _flux_weighted_heights(n: int, h_mm: float, rng: np.random.Generator) -> np.ndarray:
    """Samples heights from the parabolic Poiseuille flux profile 6 eta (1 - eta)."""
    eta = rng.beta(2.0, 2.0, size=n)  # Beta(2,2) pdf = 6 eta (1 - eta)
    return np.clip(eta, 0.02, 0.98) * h_mm


def _interpolators(
    field: FineMeshField2D,
) -> tuple[RegularGridInterpolator, RegularGridInterpolator]:
    """Builds u_x and T interpolators on (y_mm, x_mm) from the padded OpenFOAM grid."""
    pts = (field.y_nodes_mm, field.x_nodes_mm)
    u = RegularGridInterpolator(pts, field.ux_grid, bounds_error=False, fill_value=None)
    t = RegularGridInterpolator(pts, field.t_grid_c, bounds_error=False, fill_value=None)
    return u, t


def render_animation(repo_root: Path) -> tuple[Path, Path]:
    """Renders the 3D evaporator animation MP4 and its poster PNG.

    Args:
        repo_root: Repository root path.

    Returns:
        Paths of the MP4 and of the poster PNG.
    """
    configure_matplotlib_style()
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()

    data_dir = repo_root / "presentation" / "public" / "data"
    media_dir = repo_root / "presentation" / "public" / "media"
    cfd = json.loads((data_dir / "cfd_validation.json").read_text(encoding="utf-8"))
    cycle = json.loads((data_dir / "cycle_0d.json").read_text(encoding="utf-8"))
    coupling = cycle["coupling_2d"]
    latest_time = int(cfd["meshes"]["fine_280x60"]["latest_time"])
    field = load_fine_mesh_field_2d(
        repo_root / "openfoam" / "evaporator_channel_2d" / "mesh_fine_280x60", latest_time
    )

    l_mm = float(field.x_nodes_mm[-1])
    h_mm = float(field.y_nodes_mm[-1])
    w_mm = float(coupling["W_m"]) * 1000.0
    n_channels = int(coupling["N_channels"])
    u_in = float(coupling["U_in_m_s"])
    slow_motion = VIDEO_TRANSIT_S / (l_mm / 1000.0 / u_in)
    dt_s = 1.0 / FPS / slow_motion
    u_interp, t_interp = _interpolators(field)
    rng = np.random.default_rng(42)

    # Tracers: overview (gap index k) and single-channel (span z) populations
    n_ov, n_ch = 900, 700
    ov = np.column_stack((rng.uniform(0, l_mm, n_ov), _flux_weighted_heights(n_ov, h_mm, rng)))
    ov_gap = rng.integers(0, N_PLATES_SHOWN - 1, n_ov)
    ov_z = rng.uniform(0.03, 0.97, n_ov) * w_mm
    ch = np.column_stack((rng.uniform(0, l_mm, n_ch), _flux_weighted_heights(n_ch, h_mm, rng)))
    ch_z_span = 120.0  # mm of span shown in the channel close-up
    ch_z = rng.uniform(0.0, ch_z_span, n_ch)

    t_wall = field.t_grid_c[0, :]
    stack_h = 600.0  # drawn bank height [mm] (150 x 4 mm)
    plate_y = np.linspace(0.0, stack_h, N_PLATES_SHOWN)
    gap_vis = plate_y[1] - plate_y[0]

    fig = plt.figure(figsize=(16.0, 9.0), dpi=120)  # 1920 x 1080
    ax = fig.add_axes((0.0, 0.0, 0.86, 0.88), projection="3d")
    cax = fig.add_axes((0.89, 0.18, 0.016, 0.58))
    sm = cm.ScalarMappable(norm=NORM, cmap=CMAP)
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("Temperatura do ar T [°C]")
    cbar.ax.axhline(0.0, color=COLOR_TEXT, lw=1.4, ls="--")
    title = fig.text(0.03, 0.95, "", fontsize=20, weight="bold", color=COLOR_TEXT)
    subtitle = fig.text(0.03, 0.91, "", fontsize=13, color=COLOR_MUTED)
    fig.text(
        0.03,
        0.025,
        f"OpenFOAM v2512 · buoyantSimpleFoam · malha 280×60 (regime permanente) · "
        f"traçadores no campo U convergido · câmera lenta ≈ {slow_motion:.0f}×",
        fontsize=11,
        color=COLOR_MUTED,
    )

    xs = np.linspace(0.0, l_mm, 60)
    t_wall_xs = np.interp(xs, field.x_nodes_mm, t_wall)

    def draw_overview(i: int) -> None:
        nonlocal ov
        ax.computed_zorder = True
        ov = advect_particles(ov, u_interp, dt_s, l_mm, h_mm, rng)
        ax.view_init(elev=22.0 + 6.0 * np.sin(i / 50.0), azim=-60.0 + 40.0 * i / OVERVIEW_FRAMES)
        xx, zz = np.meshgrid(xs, [0.0, w_mm])
        face = CMAP(NORM(np.tile(t_wall_xs, (2, 1))))
        face[..., 3] = 0.45
        for y in plate_y:
            ax.plot_surface(xx, zz, np.full_like(xx, y), facecolors=face, shade=False, lw=0)
        t_ov = t_interp(np.column_stack((ov[:, 1], ov[:, 0])))
        ax.scatter(
            ov[:, 0], ov_z, plate_y[ov_gap] + ov[:, 1] / h_mm * gap_vis,
            c=t_ov, cmap=CMAP, norm=NORM, s=7, depthshade=False,
        )  # fmt: skip
        ax.quiver(-90, w_mm / 2, stack_h / 2, 70, 0, 0, color=COLOR_TEXT, lw=2.5)
        ax.text(-110, w_mm / 2, stack_h / 2 + 40, f"ar {coupling['T_in_C']:.0f} °C", fontsize=12)
        ax.set_xlim(-120, l_mm + 20)
        ax.set_ylim(0, w_mm)
        ax.set_zlim(0, stack_h)
        ax.set_box_aspect((l_mm + 140, w_mm, stack_h))
        title.set_text("Evaporador: banco de canais de placas paralelas")
        subtitle.set_text(
            f"{n_channels} canais · L = {l_mm:.0f} mm · W = {w_mm:.0f} mm · H = {h_mm:.0f} mm "
            f"(desenhados {N_PLATES_SHOWN} planos, ~1:10) · placas coloridas por T_parede(x)"
        )

    yy_s, xx_s = np.meshgrid(field.y_nodes_mm[::2], field.x_nodes_mm[::2], indexing="ij")
    face_side = CMAP(NORM(field.t_grid_c[::2, ::2]))
    face_bot = CMAP(NORM(np.tile(t_wall_xs, (2, 1))))

    def draw_channel(i: int) -> None:
        nonlocal ch
        ch = advect_particles(ch, u_interp, dt_s, l_mm, h_mm, rng)
        p = i / CHANNEL_FRAMES
        ax.view_init(elev=18.0 + 10.0 * p, azim=-75.0 + 35.0 * p)
        ax.computed_zorder = False  # back wall < bottom wall < tracers, camera in front
        back = np.full_like(xx_s, ch_z_span)
        ax.plot_surface(xx_s, back, yy_s, facecolors=face_side, shade=False, lw=0, zorder=1)
        xb, zb = np.meshgrid(xs, [0.0, ch_z_span])
        ax.plot_surface(xb, zb, np.zeros_like(xb), facecolors=face_bot, shade=False, lw=0, zorder=2)
        t_ch = t_interp(np.column_stack((ch[:, 1], ch[:, 0])))
        ax.scatter(
            ch[:, 0], ch_z, ch[:, 1], c=t_ch, cmap=CMAP, norm=NORM, s=10, depthshade=False, zorder=3
        )
        idx = np.where(t_wall <= 0.0)[0]
        if idx.size:
            x0 = float(field.x_nodes_mm[idx[0]])
            ax.plot([x0, l_mm], [0.0, 0.0], [0, 0], color=COLOR_TEXT, lw=4, zorder=4)
            ax.text2D(
                0.60, 0.16, f"x ≥ {x0:.0f} mm: T_parede < 0 °C → risco de geada",
                transform=ax.transAxes, fontsize=13, weight="bold", color=COLOR_TEXT,
            )  # fmt: skip
        ax.set_xlim(0, l_mm)
        ax.set_ylim(0, ch_z_span)
        ax.set_zlim(0, h_mm)
        ax.set_box_aspect((l_mm, ch_z_span, 60.0))  # height exaggerated ~4.3x vs span
        ax.set_xlabel("x [mm]", labelpad=14)
        ax.set_ylabel("z [mm]", labelpad=10)
        ax.set_zlabel("y [mm]", labelpad=8)
        title.set_text("Um canal (corte): campo T(x, y) do OpenFOAM e partículas de ar")
        subtitle.set_text(
            f"U_in = {u_in:.2f} m/s · Re_Dh = {coupling['Re_Dh']:.0f} (laminar) · "
            f"parede inferior com q'' = {coupling['q_wall_W_m2']:.1f} W/m² · "
            "escala vertical exagerada"
        )

    for _ in range(int(FPS * VIDEO_TRANSIT_S)):  # pre-fill channels with tracers
        ov = advect_particles(ov, u_interp, dt_s, l_mm, h_mm, rng)
        ch = advect_particles(ch, u_interp, dt_s, l_mm, h_mm, rng)

    def update(frame: int) -> None:
        ax.cla()
        if frame < OVERVIEW_FRAMES:
            draw_overview(frame)
            ax.set_axis_off()
        else:
            draw_channel(frame - OVERVIEW_FRAMES)

    out_mp4 = media_dir / "evaporator_3d.mp4"
    out_png = media_dir / "evaporator_3d_poster.png"
    writer = animation.FFMpegWriter(
        fps=FPS,
        codec="libx264",
        extra_args=["-pix_fmt", "yuv420p", "-crf", "28", "-preset", "slow", "-movflags",
                    "+faststart"],
    )  # fmt: skip
    total = OVERVIEW_FRAMES + CHANNEL_FRAMES
    with writer.saving(fig, str(out_mp4), dpi=120):
        for frame in range(total):
            update(frame)
            writer.grab_frame()
            if frame == OVERVIEW_FRAMES + CHANNEL_FRAMES // 2:
                fig.savefig(out_png, dpi=120)
            if frame % 50 == 0:
                logger.info("frame %d/%d", frame, total)
    plt.close(fig)
    logger.info("wrote %s (%.1f MB)", out_mp4, out_mp4.stat().st_size / 1e6)
    return out_mp4, out_png


def main() -> None:
    """CLI entrypoint rendering the 3D evaporator animation."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    render_animation(_REPO_ROOT)


if __name__ == "__main__":
    main()
