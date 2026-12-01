"""Stylised 3D loop animation of the vapour-compression machine (cover slide).

Compressor, finned condenser and evaporator coils with fans, and the expansion valve,
connected by translucent tubing in which R-134a "packets" circulate. Packet colour follows
the Example 11-2 state temperatures (T1..T4 from cycle_0d.json) along the loop. The
geometry is illustrative (not to scale); only the colours carry data.

Run with ParaView's interpreter (ships VTK + NumPy), passing the ffmpeg binary:

    pvpython paraview/render_machine_3d.py "$(.venv/bin/python -c \
        'import imageio_ffmpeg as i; print(i.get_ffmpeg_exe())')"

Output: presentation/public/media/machine_3d.mp4 (+ machine_3d_poster.png), seamless loop.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
WIDTH, HEIGHT = 1200, 900
FPS = 30
N_FRAMES = 360  # 12 s, one camera orbit and an integer number of packet spacings
N_PACKETS = 140
LAPS_PER_LOOP = 1  # packets travel this many full loops per clip (keeps the loop seamless)
BG_RGB = (15 / 255, 23 / 255, 42 / 255)  # cover background #0F172A
ROWS = 5  # serpentine passes per heat exchanger
X_COIL = 1.2


def _serpentine(y_top: float, y_bottom: float, start_left: bool) -> list[np.ndarray]:
    """Polyline of a vertical serpentine coil in the z = 0 plane with round U-bends."""
    ys = np.linspace(y_top, y_bottom, ROWS)
    pts: list[np.ndarray] = []
    left = start_left
    r = abs(ys[1] - ys[0]) / 2.0
    for k, y in enumerate(ys):
        x0, x1 = (-X_COIL, X_COIL) if left else (X_COIL, -X_COIL)
        pts += [np.array([x0, y, 0.0]), np.array([x1, y, 0.0])]
        if k < ROWS - 1:
            side = np.sign(x1)
            yc = y - np.sign(y_top - y_bottom) * r
            for a in np.linspace(np.pi / 2, -np.pi / 2, 9)[1:-1]:
                pts.append(np.array([x1 + side * r * np.cos(a), yc + r * np.sin(a), 0.0]))
        left = not left
    return pts


def build_loop() -> tuple[np.ndarray, dict[str, tuple[int, int]]]:
    """Builds the closed refrigerant path and the vertex range of each component.

    Returns:
        (points (n, 3), {component: (first_index, last_index)}) with points[0] the
        compressor discharge and the path closing back on it.
    """
    segs: dict[str, list[np.ndarray]] = {
        "discharge": [np.array([2.3, 0.75, 0.0]), np.array([2.3, 2.0, 0.0])],
        "condenser": _serpentine(2.0, 1.2, start_left=False),
        "liquid_line": [np.array([-2.3, 1.2, 0.0]), np.array([-2.3, 0.25, 0.0])],
        "valve": [np.array([-2.3, 0.0, 0.0]), np.array([-2.3, -0.25, 0.0])],
        "two_phase_line": [np.array([-2.3, -1.2, 0.0])],
        "evaporator": _serpentine(-1.2, -2.0, start_left=True),
        "suction": [np.array([2.3, -2.0, 0.0]), np.array([2.3, -0.75, 0.0])],
        "compressor": [np.array([2.3, 0.0, 0.0])],
    }
    pts: list[np.ndarray] = []
    ranges: dict[str, tuple[int, int]] = {}
    for name, seg in segs.items():
        ranges[name] = (len(pts), len(pts) + len(seg) - 1)
        pts += seg
    return np.asarray(pts), ranges


def loop_temperature_profile(
    pts: np.ndarray, ranges: dict[str, tuple[int, int]], states: dict[str, dict[str, float]]
) -> tuple[np.ndarray, np.ndarray]:
    """Temperature [degC] at each vertex, following the Example 11-2 states.

    Discharge at T2; condenser desuperheats to T_sat(P2) in its first fifth, then condenses
    and subcools to T3; valve drops to T4; evaporator stays at T4 until its last fifth,
    then superheats to T1; the compressor raises T1 back to T2.

    Returns:
        (arclength s of each vertex, closed-loop total length appended last; T at each vertex)
    """
    t1, t2, t3, t4 = (states[k]["T_C"] for k in ("1", "2", "3", "4"))
    t_sat_h = states["2"]["T_sat_C"]
    seg = np.linalg.norm(np.diff(np.vstack((pts, pts[:1])), axis=0), axis=1)
    s = np.concatenate(([0.0], np.cumsum(seg)))
    knots: list[tuple[float, float]] = [(s[0], t2)]

    def frac(name: str, f: float) -> float:
        a, b = ranges[name]
        return s[a] + f * (s[b] - s[a])

    knots += [
        (frac("condenser", 0.0), t2),
        (frac("condenser", 0.2), t_sat_h),
        (frac("condenser", 0.9), t_sat_h),
        (frac("condenser", 1.0), t3),
        (frac("valve", 0.0), t3),
        (frac("valve", 1.0), t4),
        (frac("evaporator", 0.8), t4),
        (frac("evaporator", 1.0), t1),
        (frac("compressor", 0.0) - 1e-9, t1),
        (s[-1], t2),
    ]
    ks, kt = np.array(knots).T
    return s, np.interp(s[:-1], ks, kt)


def _rgb(t_c: np.ndarray, t_min: float, t_max: float) -> np.ndarray:
    """Cold (sky) -> neutral -> hot (orange) colours matching the slide palette."""
    cold, mid, hot = np.array([56, 189, 248]), np.array([226, 232, 240]), np.array([251, 146, 60])
    u = np.clip((np.asarray(t_c) - t_min) / (t_max - t_min), 0.0, 1.0)[:, None]
    lo = cold + (mid - cold) * np.clip(u * 2.0, 0, 1)
    return np.where(u < 0.5, lo, mid + (hot - mid) * np.clip(u * 2.0 - 1.0, 0, 1)).astype(np.uint8)


def render(ffmpeg: str) -> tuple[Path, Path]:  # noqa: PLR0915 - linear scene script
    """Renders the seamless 3D machine loop to MP4 and a poster PNG.

    Args:
        ffmpeg: Path of the ffmpeg executable.

    Returns:
        Paths of the MP4 and of the poster PNG.
    """
    import vtkmodules.vtkRenderingOpenGL2  # noqa: F401 - registers the OpenGL backend
    from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
    from vtkmodules.vtkCommonCore import vtkPoints, vtkUnsignedCharArray
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData, vtkPolyLine
    from vtkmodules.vtkCommonTransforms import vtkTransform
    from vtkmodules.vtkFiltersCore import vtkAppendPolyData, vtkGlyph3D, vtkTubeFilter
    from vtkmodules.vtkFiltersGeneral import vtkTransformPolyDataFilter
    from vtkmodules.vtkFiltersSources import (
        vtkConeSource,
        vtkCubeSource,
        vtkCylinderSource,
        vtkSphereSource,
    )
    from vtkmodules.vtkRenderingCore import (
        vtkActor,
        vtkPolyDataMapper,
        vtkRenderer,
        vtkRenderWindow,
        vtkWindowToImageFilter,
    )

    states = json.loads(
        (REPO_ROOT / "presentation" / "public" / "data" / "cycle_0d.json").read_text("utf-8")
    )["states"]
    pts, ranges = build_loop()
    s, temps = loop_temperature_profile(pts, ranges, states)
    t_min, t_max = states["4"]["T_C"], states["2"]["T_C"]
    loop_len = s[-1]

    ren = vtkRenderer()
    ren.SetBackground(*BG_RGB)
    ren.SetUseDepthPeeling(True)
    ren.SetMaximumNumberOfPeels(8)
    win = vtkRenderWindow()
    win.SetOffScreenRendering(True)
    win.SetSize(WIDTH, HEIGHT)
    win.SetMultiSamples(0)
    win.SetAlphaBitPlanes(True)
    win.AddRenderer(ren)

    def add(poly_port: object, rgb: tuple[float, float, float], opacity: float = 1.0,
            spec: float = 0.4) -> vtkActor:  # fmt: skip
        mapper = vtkPolyDataMapper()
        mapper.SetInputConnection(poly_port)
        actor = vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetColor(*rgb)
        prop.SetOpacity(opacity)
        prop.SetSpecular(spec)
        prop.SetSpecularPower(30)
        ren.AddActor(actor)
        return actor

    def shaped(src: object, scale: tuple[float, float, float], rot_y: float,
               move: tuple[float, float, float]) -> vtkTransformPolyDataFilter:  # fmt: skip
        tr = vtkTransform()
        tr.Translate(*move)
        tr.RotateY(rot_y)
        tr.Scale(*scale)
        filt = vtkTransformPolyDataFilter()
        filt.SetTransform(tr)
        filt.SetInputConnection(src.GetOutputPort())
        return filt

    unit_sphere = vtkSphereSource()
    unit_sphere.SetRadius(1.0)
    unit_sphere.SetThetaResolution(48)
    unit_sphere.SetPhiResolution(24)

    # Tubing, coloured by local refrigerant temperature (closed polyline)
    vpts = vtkPoints()
    vpts.SetData(numpy_to_vtk(pts.astype(np.float64), deep=True))
    line = vtkPolyLine()
    line.GetPointIds().SetNumberOfIds(len(pts) + 1)
    for i in range(len(pts)):
        line.GetPointIds().SetId(i, i)
    line.GetPointIds().SetId(len(pts), 0)
    cells = vtkCellArray()
    cells.InsertNextCell(line)
    path = vtkPolyData()
    path.SetPoints(vpts)
    path.SetLines(cells)
    colors = numpy_to_vtk(_rgb(temps, t_min, t_max), deep=True,
                          array_type=vtkUnsignedCharArray().GetDataType())  # fmt: skip
    colors.SetName("rgb")
    path.GetPointData().SetScalars(colors)
    tube = vtkTubeFilter()
    tube.SetInputData(path)
    tube.SetRadius(0.055)
    tube.SetNumberOfSides(20)
    tube_actor = add(tube.GetOutputPort(), (1, 1, 1), opacity=0.28)
    tube_actor.GetMapper().SetScalarModeToUsePointData()

    # Heat-exchanger fins (aluminium), merged into one mesh per coil
    for y_c, tint in ((1.6, (0.98, 0.80, 0.68)), (-1.6, (0.72, 0.86, 0.98))):
        fins = vtkAppendPolyData()
        for x in np.linspace(-X_COIL + 0.05, X_COIL - 0.05, 26):
            cube = vtkCubeSource()
            cube.SetCenter(x, y_c, 0.0)
            cube.SetXLength(0.012)
            cube.SetYLength(1.05)
            cube.SetZLength(0.42)
            fins.AddInputConnection(cube.GetOutputPort())
        add(fins.GetOutputPort(), tint, opacity=0.33, spec=0.8)
        frame = vtkCubeSource()
        frame.SetCenter(0.0, y_c, 0.0)
        frame.SetXLength(2 * X_COIL + 0.5)
        frame.SetYLength(1.12)
        frame.SetZLength(0.46)
        add(frame.GetOutputPort(), (0.58, 0.64, 0.72), opacity=0.08)

    # Fans behind each coil (hub + 5 ellipsoidal blades in the x-z plane), spun per frame
    fans: list[vtkActor] = []
    for y_c in (1.6, -1.6):
        blades = vtkAppendPolyData()
        hub = vtkCylinderSource()
        hub.SetRadius(0.09)
        hub.SetHeight(0.1)
        hub.SetResolution(32)
        blades.AddInputConnection(hub.GetOutputPort())
        for k in range(5):
            a = 360.0 * k / 5
            blade = shaped(unit_sphere, (0.26, 0.02, 0.085), 0.0, (0.3, 0.0, 0.0))
            spin = vtkTransform()
            spin.RotateY(a)
            rot = vtkTransformPolyDataFilter()
            rot.SetTransform(spin)
            rot.SetInputConnection(blade.GetOutputPort())
            blades.AddInputConnection(rot.GetOutputPort())
        fan = add(blades.GetOutputPort(), (0.62, 0.68, 0.76), spec=0.7)
        fan.SetPosition(0.0, y_c, -0.45)
        fans.append(fan)

    # Hermetic compressor: shell + domes + discharge/suction stubs + base
    shell = vtkCylinderSource()
    shell.SetRadius(0.5)
    shell.SetHeight(1.1)
    shell.SetResolution(64)
    shell.SetCenter(2.3, 0.0, 0.0)
    add(shell.GetOutputPort(), (0.31, 0.27, 0.90), spec=0.9)
    for yc in (0.55, -0.55):
        dome = shaped(unit_sphere, (0.5, 0.22, 0.5), 0.0, (2.3, yc, 0.0))
        add(dome.GetOutputPort(), (0.31, 0.27, 0.90), spec=0.9)
    base = vtkCubeSource()
    base.SetCenter(2.3, -0.85, 0.0)
    base.SetXLength(1.3)
    base.SetYLength(0.08)
    base.SetZLength(1.0)
    add(base.GetOutputPort(), (0.28, 0.33, 0.42))

    # Expansion valve: brass body + needle cone
    body = vtkCylinderSource()
    body.SetRadius(0.16)
    body.SetHeight(0.5)
    body.SetResolution(48)
    body.SetCenter(-2.3, 0.0, 0.0)
    add(body.GetOutputPort(), (0.85, 0.68, 0.30), spec=0.9)
    cap = vtkConeSource()
    cap.SetCenter(-2.3, 0.0, 0.24)
    cap.SetDirection(0.0, 0.0, -1.0)
    cap.SetHeight(0.16)
    cap.SetRadius(0.1)
    cap.SetResolution(48)
    add(cap.GetOutputPort(), (0.70, 0.74, 0.80), spec=0.9)

    # Refrigerant packets: glyph spheres at arclength positions, coloured by T(s)
    packet_pts = vtkPoints()
    packet_poly = vtkPolyData()
    packet_poly.SetPoints(packet_pts)
    sphere = vtkSphereSource()
    sphere.SetRadius(0.04)
    sphere.SetThetaResolution(16)
    sphere.SetPhiResolution(12)
    glyph = vtkGlyph3D()
    glyph.SetInputData(packet_poly)
    glyph.SetSourceConnection(sphere.GetOutputPort())
    glyph.SetColorModeToColorByScalar()
    glyph.SetScaleModeToDataScalingOff()
    packets = add(glyph.GetOutputPort(), (1, 1, 1), spec=0.2)
    packets.GetMapper().SetScalarModeToUsePointData()
    closed = np.vstack((pts, pts[:1]))

    cam = ren.GetActiveCamera()
    cam.SetFocalPoint(0.0, -0.05, 0.0)
    cam.SetViewUp(0.0, 1.0, 0.0)
    grab = vtkWindowToImageFilter()
    grab.SetInput(win)
    grab.SetInputBufferTypeToRGB()
    grab.ReadFrontBufferOff()

    media = REPO_ROOT / "presentation" / "public" / "media"
    out_mp4, out_png = media / "machine_3d.mp4", media / "machine_3d_poster.png"
    proc = subprocess.Popen(
        [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-crf", "24", "-preset", "slow", "-movflags", "+faststart",
         str(out_mp4)],
        stdin=subprocess.PIPE,
    )  # fmt: skip
    assert proc.stdin is not None
    spacing = loop_len / N_PACKETS
    for f in range(N_FRAMES):
        p = f / N_FRAMES
        az = 2 * np.pi * p
        r_cam = 11.0
        cam.SetPosition(r_cam * np.sin(az) * 0.9, 2.4 + 0.6 * np.sin(az), r_cam * np.cos(az))
        ren.ResetCameraClippingRange()
        for k, fan in enumerate(fans):
            fan.SetOrientation(90.0, 0.0, (720.0 if k == 0 else -720.0) * p)
        s_now = (np.arange(N_PACKETS) * spacing + p * LAPS_PER_LOOP * loop_len) % loop_len
        xyz = np.column_stack([np.interp(s_now, s, closed[:, j]) for j in range(3)])
        packet_pts.SetData(numpy_to_vtk(xyz, deep=True))
        t_now = np.interp(s_now, s, np.append(temps, temps[0]))
        pc = numpy_to_vtk(_rgb(t_now, t_min, t_max), deep=True,
                          array_type=vtkUnsignedCharArray().GetDataType())  # fmt: skip
        packet_poly.GetPointData().SetScalars(pc)
        packet_poly.Modified()
        win.Render()
        grab.Modified()
        grab.Update()
        img = grab.GetOutput()
        arr = vtk_to_numpy(img.GetPointData().GetScalars()).reshape(HEIGHT, WIDTH, 3)[::-1]
        proc.stdin.write(np.ascontiguousarray(arr).tobytes())
        if f == 0:
            from vtkmodules.vtkIOImage import vtkPNGWriter

            png = vtkPNGWriter()
            png.SetFileName(str(out_png))
            png.SetInputConnection(grab.GetOutputPort())
            png.Write()
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed with code {proc.returncode}")
    logger.info("wrote %s (%.1f MB)", out_mp4, out_mp4.stat().st_size / 1e6)
    return out_mp4, out_png


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    if len(sys.argv) != 2:
        raise SystemExit("usage: pvpython paraview/render_machine_3d.py <ffmpeg-path>")
    render(sys.argv[1])
