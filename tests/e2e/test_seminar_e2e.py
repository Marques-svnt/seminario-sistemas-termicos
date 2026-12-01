"""Opaque-box End-to-End (E2E) test suite for the Thermal Power Systems seminar package.

Covers Acceptance Criteria F0, F1, F2, F3 and Mandatory Follow-up Rules 1-3 across
Tiers 1-4 (Feature Coverage, Boundary/Corner, Cross-Feature Consistency, and Pipeline/Hygiene).
"""

from __future__ import annotations

import ast
import json
import math
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

import pytest
import yaml

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from conftest import (  # noqa: E402
    KNOWN_CDN_DOMAINS,
    W3C_XML_PREFIXES,
    analyze_png_visual,
    extract_openfoam_final_residuals,
    extract_qr_target_url,
    extract_slides_from_presentation,
    extract_visible_slide_metrics,
    find_openfoam_solver_logs,
    normalize_pt_numbers,
    normalize_states,
    read_png_dimensions,
    strip_js_license_comments,
)


def _get_mesh_entries(cfd_data: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (coarse_mesh_dict, fine_mesh_dict) sorted by cell count from cfd_validation.json."""
    meshes = cfd_data.get("meshes", {})
    assert (
        isinstance(meshes, dict) and len(meshes) >= 2
    ), f"Expected at least 2 mesh entries in cfd_validation.json, got: {list(meshes.keys())}"
    ordered = sorted(meshes.values(), key=lambda m: int(m["n_cells"]))
    return ordered[0], ordered[-1]


# =============================================================================
# TIER 1: FEATURE COVERAGE (F0, F1, F2, F3 + Follow-up Rules 1-3)
# =============================================================================


class TestTier1FeatureCoverage:
    """Tier 1 opaque-box tests verifying every F0-F3 requirement and Follow-up rule."""

    def test_f0_cycle_0d_exact_cengel_ex_11_2_values(self, cycle_0d_data: dict[str, Any]) -> None:
        """F0: cycle_0d.json reproduces exact Çengel Ex. 11-2 states and performance."""
        meta = cycle_0d_data["metadata"]
        assert "134a" in str(meta["refrigerant"]).lower()
        assert meta["mass_flow_kg_s"] == pytest.approx(0.05, abs=1e-9)

        states = normalize_states(cycle_0d_data["states"])
        for key in ("1", "2s", "2", "3", "4"):
            assert key in states, f"Missing canonical state '{key}' in cycle_0d.json"

        assert states["1"]["P_MPa"] == pytest.approx(0.14, abs=1e-4)
        assert states["1"]["T_C"] == pytest.approx(-10.0, abs=0.05)
        assert states["1"]["h_kJ_kg"] == pytest.approx(246.36, abs=0.02)
        assert states["1"]["s_kJ_kgK"] == pytest.approx(0.9724, abs=5e-4)

        assert states["2s"]["P_MPa"] == pytest.approx(0.80, abs=1e-4)
        assert states["2s"]["h_kJ_kg"] == pytest.approx(284.21, abs=0.05)
        assert states["2s"]["s_kJ_kgK"] == pytest.approx(states["1"]["s_kJ_kgK"], abs=1e-4)

        assert states["2"]["P_MPa"] == pytest.approx(0.80, abs=1e-4)
        assert states["2"]["T_C"] == pytest.approx(50.0, abs=0.05)
        assert states["2"]["h_kJ_kg"] == pytest.approx(286.69, abs=0.02)
        assert states["2"]["s_kJ_kgK"] == pytest.approx(0.9802, abs=5e-4)

        assert states["3"]["P_MPa"] == pytest.approx(0.72, abs=1e-4)
        assert states["3"]["T_C"] == pytest.approx(26.0, abs=0.05)
        assert states["3"]["h_kJ_kg"] == pytest.approx(87.83, abs=0.02)
        assert states["3"]["T_sat_C"] > states["3"]["T_C"]

        assert states["4"]["P_MPa"] == pytest.approx(0.15, abs=1e-4)
        assert states["4"]["h_kJ_kg"] == pytest.approx(states["3"]["h_kJ_kg"], abs=1e-6)
        assert states["4"]["T_C"] == pytest.approx(-17.19, abs=0.1)
        assert states["4"]["quality"] == pytest.approx(0.2781, abs=0.005)

        perf = cycle_0d_data["performance"]
        assert perf["Q_dot_L_kW"] == pytest.approx(7.9265, abs=1e-3)
        assert perf["W_dot_comp_kW"] == pytest.approx(2.0165, abs=1e-3)
        assert perf["Q_dot_H_kW"] == pytest.approx(9.9430, abs=1e-3)
        assert perf["eta_C"] == pytest.approx(0.9385, abs=1e-3)
        assert perf["COP_R"] == pytest.approx(3.9308, abs=2e-3)
        assert perf["COP_BC"] == pytest.approx(4.9308, abs=2e-3)

    def test_f0_cycle_0d_coupling_parameters(self, cycle_0d_data: dict[str, Any]) -> None:
        """F0: 0D-to-2D evaporator coupling enforces laminar Re_Dh < 1500 and frost-risk wall T."""
        coupling = cycle_0d_data["coupling_2d"]
        perf = cycle_0d_data["performance"]

        assert coupling["N_channels"] >= 1
        assert coupling["H_m"] > 0.0
        assert coupling["W_m"] > 0.0
        assert coupling["L_m"] > 0.0
        assert coupling["U_in_m_s"] > 0.0
        assert coupling["Re_Dh"] < 1500.0
        assert coupling["Re_H"] < 1500.0
        assert 8.0 <= coupling["DeltaT_air_0D_K"] <= 20.0
        assert coupling["q_wall_W_m2"] < 0.0
        assert coupling["T_wall_min_analytical_C"] < 0.0

        expected_a_total = coupling["N_channels"] * coupling["W_m"] * coupling["L_m"]
        expected_q_wall = -(perf["Q_dot_L_kW"] * 1000.0) / expected_a_total
        assert coupling["q_wall_W_m2"] == pytest.approx(expected_q_wall, rel=1e-6)

    def test_f1_openfoam_allrun_and_two_mesh_solver_logs(self, repo_root: Path) -> None:
        """F1: Allrun exists and real OpenFOAM logs for 2 meshes converge < 1e-5."""
        of_root = repo_root / "openfoam" / "evaporator_channel_2d"
        allrun = of_root / "Allrun"
        assert allrun.is_file(), f"Missing OpenFOAM Allrun script: {allrun}"
        allrun_text = allrun.read_text(encoding="utf-8")
        assert "docker" in allrun_text.lower()
        assert "blockMesh" in allrun_text
        assert "buoyantSimpleFoam" in allrun_text

        solver_logs = find_openfoam_solver_logs(of_root)
        assert (
            len(solver_logs) >= 2
        ), f"Expected >= 2 OpenFOAM solver logs (coarse & fine), found: {solver_logs}"
        for log_path in solver_logs:
            raw_log = log_path.read_text(encoding="utf-8", errors="replace")
            assert "buoyantSimpleFoam" in raw_log, f"Missing buoyantSimpleFoam header in {log_path}"
            assert "ExecutionTime" in raw_log, f"Incomplete OpenFOAM run in {log_path}"
            finals = extract_openfoam_final_residuals(log_path)
            for field in ("Ux", "Uy", "p_rgh", "h"):
                assert field in finals, f"Missing '{field}' residual in {log_path}"
                assert (
                    finals[field] < 1e-5
                ), f"Residual for {field} in {log_path} did not converge < 1e-5: {finals[field]}"

    def test_f1_residuals_json_two_meshes_converged(self, residuals_data: dict[str, Any]) -> None:
        """F1: residuals.json provides converged residual histories (< 1e-5) for 2 meshes."""
        mesh_keys = [
            k for k, v in residuals_data.items() if isinstance(v, dict) and "iterations" in v
        ]
        assert (
            len(mesh_keys) >= 2
        ), f"Expected 2 mesh residual histories, got keys: {list(residuals_data.keys())}"

        for key in mesh_keys:
            entry = residuals_data[key]
            iters = entry["iterations"]
            assert len(iters) >= 10, f"Too few iterations in residuals.json[{key!r}]"
            for field in ("Ux", "Uy", "p_rgh", "h"):
                series = entry[field]
                assert len(series) == len(iters), f"Length mismatch for {key}.{field}"
                assert series[-1] < 1e-5, f"Final {key}.{field} residual >= 1e-5: {series[-1]}"

    def test_f1_cfd_validation_cross_validation_and_profiles(
        self, cfd_validation_data: dict[str, Any]
    ) -> None:
        """F1: cfd_validation.json satisfies eps_Q < 1%, |DeltaT_out| < 0.2 K, T_wall_min < 0 C."""
        coarse, fine = _get_mesh_entries(cfd_validation_data)
        assert fine["nx"] > coarse["nx"]
        assert fine["ny"] > coarse["ny"]
        assert fine["n_cells"] == fine["nx"] * fine["ny"]
        assert coarse["n_cells"] == coarse["nx"] * coarse["ny"]

        cv = cfd_validation_data["cross_validation"]
        recomputed_eps_q = abs(cv["Q_ent_CFD_W"] - cv["Q_0D_W"]) / abs(cv["Q_0D_W"]) * 100.0
        recomputed_dt_out = cv["T_out_CFD_K"] - cv["T_out_0D_K"]

        assert (
            recomputed_eps_q < 1.0
        ), f"Thermal enthalpy balance error >= 1%: {recomputed_eps_q:.4f}%"
        assert cv["eps_Q_pct"] == pytest.approx(recomputed_eps_q, abs=0.05)
        assert abs(recomputed_dt_out) < 0.2, f"|DeltaT_out| >= 0.2 K: {recomputed_dt_out:.4f} K"
        assert abs(cv["DeltaT_out_K"]) < 0.2
        assert -10.0 < cv["T_wall_min_C"] < 0.0
        assert cv["frost_risk"] is True
        assert cv["second_law_consistent"] is True

        mi = cfd_validation_data["mesh_independence"]
        assert mi["rel_diff_T_out_pct"] < 2.0
        assert mi["rel_diff_Q_ent_pct"] < 2.0
        assert mi["rel_diff_T_wall_min_pct"] < 5.0

        profiles = cfd_validation_data["profiles"]
        assert len(profiles["axial_x_m"]) >= 10
        assert len(profiles["axial_x_m"]) == len(profiles["T_wall_C"]) == len(profiles["T_bulk_C"])
        assert len(profiles["outlet_y_mm"]) >= 10
        assert (
            len(profiles["outlet_y_mm"])
            == len(profiles["T_outlet_y_C"])
            == len(profiles["U_outlet_y_m_s"])
        )

    def test_f1_high_res_light_background_media_pngs(self, repo_root: Path) -> None:
        """F1: Media PNGs exist, are valid >= 1920 px PNGs, non-blank, and light-background."""
        media_dir = repo_root / "presentation" / "public" / "media"
        required_files = ("field_T.png", "field_U.png", "thermal_boundary_layer.png")
        for filename in required_files:
            png_path = media_dir / filename
            assert png_path.is_file(), f"Missing CFD media PNG: {png_path}"
            width, height = read_png_dimensions(png_path)
            assert width >= 1920, f"{filename} width {width} < 1920 px"
            assert height >= 720, f"{filename} height {height} < 720 px"

            stats = analyze_png_visual(png_path)
            assert (
                stats["std_rgb"] > 0.02
            ), f"{filename} appears blank/flat (std={stats['std_rgb']})"
            assert (
                stats["mean_luminance"] > 0.65
            ), f"{filename} background is too dark (mean_luminance={stats['mean_luminance']:.3f})"
            assert (
                stats["light_corners_count"] >= 3
            ), f"{filename} corners are not light-themed ({stats['light_corners_count']}/4)"

    def test_f2_vite_config_offline_bundle_and_assets(
        self, presentation_dir: Path, dist_dir: Path
    ) -> None:
        """F2: Vite base './', offline dependencies, design tokens, and built dist/ completeness."""
        vite_cfg = (presentation_dir / "vite.config.js").read_text(encoding="utf-8")
        assert re.search(
            r"""base\s*:\s*['"]\./['"]""", vite_cfg
        ), "presentation/vite.config.js must configure base: './'"

        pkg = json.loads((presentation_dir / "package.json").read_text(encoding="utf-8"))
        deps = {**pkg.get("dependencies", {}), **pkg.get("devDependencies", {})}
        for required_dep in ("reveal.js", "katex", "chart.js", "qrcode"):
            assert required_dep in deps, f"Missing offline npm dependency: {required_dep}"
        assert any(
            k.startswith("@fontsource/") for k in deps
        ), "Missing @fontsource/* local font package"

        tokens_css = (presentation_dir / "src" / "styles" / "tokens.css").read_text(
            encoding="utf-8"
        )
        for hex_color in ("#0F172A", "#0284C7", "#EA580C", "#4F46E5", "#059669"):
            assert (
                hex_color.lower() in tokens_css.lower()
            ), f"Missing Editorial Thermal token {hex_color} in tokens.css"

        assert (dist_dir / "index.html").is_file()
        assets_dir = dist_dir / "assets"
        assert assets_dir.is_dir()
        assert list(assets_dir.glob("*.js")), "No compiled JS bundle in presentation/dist/assets/"
        assert list(assets_dir.glob("*.css")), "No compiled CSS bundle in presentation/dist/assets/"

        for rel_path in (
            "data/cycle_0d.json",
            "data/cfd_validation.json",
            "data/residuals.json",
            "media/field_T.png",
            "media/field_U.png",
            "media/thermal_boundary_layer.png",
            "media/evaporator_3d.mp4",
            "media/evaporator_3d_poster.png",
            "media/machine_3d.mp4",
            "media/machine_3d_poster.png",
        ):
            assert (dist_dir / rel_path).is_file(), f"Missing bundled asset in dist/: {rel_path}"

    def test_f2_zero_external_cdn_urls_in_dist(
        self, presentation_dir: Path, dist_dir: Path
    ) -> None:
        """F2: Zero external CDN URLs in dist/ HTML/CSS/JS except the single configured QR URL."""
        qr_url = extract_qr_target_url(presentation_dir / "src" / "config.js")
        url_pattern = re.compile(r"https?://[^\s'\"`<>\\)]+")
        js_loader_pattern = re.compile(
            r"""(?:(?:src|href)\s*[:=]\s*|fetch\s*\(\s*|import\s*\(\s*|@?import\s+url\s*\(\s*|url\s*\(\s*)['"]?(https?://[^\s'\"`<>\\)]+)"""
        )

        # 1. Authored source + HTML/CSS in dist: strictly zero http(s)
        # except W3C XML namespaces and qr_url
        strict_files: list[Path] = []
        if (presentation_dir / "index.html").is_file():
            strict_files.append(presentation_dir / "index.html")
        if (presentation_dir / "src").is_dir():
            strict_files.extend(
                p
                for p in sorted((presentation_dir / "src").rglob("*"))
                if p.is_file() and p.suffix.lower() in {".html", ".css", ".js"}
            )
        strict_files.extend(
            p
            for p in sorted(dist_dir.rglob("*"))
            if p.is_file() and p.suffix.lower() in {".html", ".css"}
        )

        for file_path in strict_files:
            raw_text = file_path.read_text(encoding="utf-8", errors="replace")
            for found_url in url_pattern.findall(raw_text):
                if found_url.startswith(W3C_XML_PREFIXES):
                    continue
                assert found_url == qr_url or found_url.rstrip("/") == qr_url.rstrip("/"), (
                    f"Disallowed external URL '{found_url}' in {file_path} "
                    f"(only QR URL '{qr_url}' allowed)"
                )

        # 2. Compiled JS bundles in dist/: zero CDN domains and zero external asset loaders
        for js_path in sorted(dist_dir.rglob("*.js")):
            raw_text = strip_js_license_comments(
                js_path.read_text(encoding="utf-8", errors="replace")
            )
            lower_text = raw_text.lower()
            for cdn_domain in KNOWN_CDN_DOMAINS:
                assert (
                    cdn_domain not in lower_text
                ), f"External CDN domain '{cdn_domain}' found in {js_path}"
            for match in js_loader_pattern.finditer(raw_text):
                found_url = match.group(1)
                if found_url.startswith(W3C_XML_PREFIXES):
                    continue
                assert found_url == qr_url or found_url.rstrip("/") == qr_url.rstrip(
                    "/"
                ), f"Disallowed external loader URL '{found_url}' in {js_path}"

    def test_f2_zero_caderno_and_forbidden_terminology(
        self, presentation_dir: Path, dist_dir: Path
    ) -> None:
        """Follow-up Rule 2 + Survey 1: Zero 'Caderno', 'Rankine Inverso', or 'COP_HP' anywhere."""
        files_to_scan: list[Path] = []
        for base_dir in (dist_dir, presentation_dir / "src"):
            if base_dir.is_dir():
                for p in sorted(base_dir.rglob("*")):
                    if p.is_file() and p.suffix.lower() in {
                        ".html",
                        ".js",
                        ".css",
                        ".json",
                        ".svg",
                    }:
                        files_to_scan.append(p)
        if (presentation_dir / "index.html").is_file():
            files_to_scan.append(presentation_dir / "index.html")

        for path in files_to_scan:
            content = path.read_text(encoding="utf-8", errors="replace")
            assert (
                "caderno" not in content.lower()
            ), f"Forbidden reference 'Caderno' found in {path}"
            assert (
                "rankine inverso" not in content.lower()
            ), f"Forbidden terminology 'Rankine Inverso' found in {path}"
            assert "cop_hp" not in content.lower(), f"Forbidden symbol 'COP_HP' found in {path}"

        dist_combined = "\n".join(
            p.read_text(encoding="utf-8", errors="replace")
            for p in sorted(dist_dir.rglob("*"))
            if p.is_file() and p.suffix.lower() in {".html", ".js"}
        )
        assert (
            "compressão de vapor" in dist_combined.lower()
            or "compressao de vapor" in dist_combined.lower()
        )

    def test_f2_sixteen_slides_footnotes_presenters_density_and_widgets(
        self, presentation_dir: Path, dist_dir: Path
    ) -> None:
        """F2 + Follow-up 1 & 3: 16 slides, footnotes 2-15, low text, presenters, 3 widgets."""
        src_dir = presentation_dir / "src"
        slides = extract_slides_from_presentation(dist_dir, src_dir)
        assert len(slides) == 16, f"Expected exactly 16 <section> slides, found {len(slides)}"

        # Follow-up Rule 1: Slides 2..15 (1-indexed -> indices 1..14)
        # must have bibliographic footnotes
        for idx in range(1, 15):
            slide_html = slides[idx]
            has_footnote = (
                "fonte:" in slide_html.lower()
                or "<footer" in slide_html.lower()
                or "slide-footnote" in slide_html.lower()
            )
            assert (
                has_footnote
            ), f"Slide {idx + 1} is missing mandatory bibliographic footnote (Fonte:)"

        # Follow-up Rule 3: Low text density (no walls of prose)
        word_counts: list[int] = []
        for idx, slide_html in enumerate(slides, start=1):
            metrics = extract_visible_slide_metrics(slide_html)
            word_counts.append(metrics["visible_words"])
            assert metrics["max_paragraph_words"] <= 55, (
                f"Slide {idx} has a prose wall "
                f"(<p> with {metrics['max_paragraph_words']} words > 55)"
            )
        avg_words = sum(word_counts) / len(word_counts)
        assert avg_words <= 65.0, (
            f"Average visible words per slide too high ({avg_words:.1f} > 65); "
            "violates low-text visual rule"
        )

        # Presenter exact order in Cover / deck
        deck_text = "\n".join(slides)
        presenters = [
            "Vinícius Paiva",
            "Kauan Teixeira da Hora",
            "Guilherme Meira",
            "Gabriel Marques",
        ]
        positions = [deck_text.find(name) for name in presenters]
        for name, pos in zip(presenters, positions, strict=True):
            assert pos != -1, f"Missing presenter '{name}' in built slides"
        assert positions == sorted(
            positions
        ), f"Presenters not in required order {presenters}: positions={positions}"

        # 3 interactive widgets exist, pass Node syntax check, and are wired into src + dist
        widgets_dir = src_dir / "widgets"
        for widget_name in ("CycleToggle.js", "CopCalculator.js", "ValidationCharts.js"):
            widget_path = widgets_dir / widget_name
            assert widget_path.is_file(), f"Missing interactive widget: {widget_path}"
            if shutil.which("node"):
                subprocess.run(["node", "--check", str(widget_path)], check=True, timeout=10)

        src_combined = "\n".join(
            p.read_text(encoding="utf-8", errors="replace") for p in sorted(src_dir.rglob("*.js"))
        )
        for symbol in ("CycleToggle", "CopCalculator", "ValidationCharts"):
            assert (
                symbol in src_combined
            ), f"Widget {symbol} not imported/wired in presentation/src/"

        dist_js_combined = "\n".join(
            p.read_text(encoding="utf-8", errors="replace")
            for p in sorted((dist_dir / "assets").glob("*.js"))
        )
        assert (
            "cycle_0d.json" in dist_js_combined and "cfd_validation.json" in dist_js_combined
        ), "Bundled JS must fetch/consume real cycle_0d.json and cfd_validation.json data"

    def test_f3_github_pages_workflow_valid_yaml(self, repo_root: Path) -> None:
        """F3: .github/workflows/deploy-pages.yml is valid YAML deploying presentation/dist."""
        workflow_path = repo_root / ".github" / "workflows" / "deploy-pages.yml"
        assert workflow_path.is_file(), f"Missing GitHub Pages workflow: {workflow_path}"
        raw = workflow_path.read_text(encoding="utf-8")
        parsed = yaml.safe_load(raw)
        assert isinstance(parsed, dict)
        assert "jobs" in parsed and isinstance(parsed["jobs"], dict)
        assert "upload-pages-artifact" in raw
        assert "deploy-pages" in raw
        assert "presentation/dist" in raw

    def test_f3_morning_report_completeness(self, repo_root: Path) -> None:
        """F3: MORNING_REPORT.md exists with gate status, QR config path, and offline/PDF cmds."""
        report_path = repo_root / "MORNING_REPORT.md"
        assert report_path.is_file(), f"Missing MORNING_REPORT.md at {report_path}"
        text = report_path.read_text(encoding="utf-8")
        assert len(text.strip()) >= 500, "MORNING_REPORT.md is unexpectedly short"
        for gate in ("F0", "F1", "F2", "F3"):
            assert gate in text, f"Missing Gate {gate} summary in MORNING_REPORT.md"
        assert "presentation/src/config.js" in text
        assert "?print-pdf" in text


# =============================================================================
# TIER 2: BOUNDARY & CORNER CASES
# =============================================================================


class TestTier2BoundaryAndCorner:
    """Tier 2 boundary checks for thermodynamics, numerical convergence, and asset integrity."""

    def test_0d_first_law_and_cop_identity_exact_precision(
        self, cycle_0d_data: dict[str, Any]
    ) -> None:
        """Verify full-precision 1st-Law closure and COP_BC - COP_R == 1.0 (< 1e-9)."""
        perf = cycle_0d_data["performance"]
        first_law_diff = abs((perf["Q_dot_L_kW"] + perf["W_dot_comp_kW"]) - perf["Q_dot_H_kW"])
        cop_diff = abs((perf["COP_BC"] - perf["COP_R"]) - 1.0)
        assert first_law_diff < 1e-9, f"1st-Law closure residual too large: {first_law_diff}"
        assert cop_diff < 1e-9, f"COP_BC - COP_R identity violated: {cop_diff}"
        assert abs(perf["first_law_residual_kW"]) < 1e-9
        assert abs(perf["cop_identity_residual"]) < 1e-9

    def test_second_law_thermal_ordering_and_real_cycle_bounds(
        self, cycle_0d_data: dict[str, Any]
    ) -> None:
        """Verify 2nd-Law temperature ordering and physical bounds of real-cycle deviations."""
        states = normalize_states(cycle_0d_data["states"])
        coupling = cycle_0d_data["coupling_2d"]
        perf = cycle_0d_data["performance"]

        assert (
            states["4"]["T_C"]
            < coupling["T_wall_min_analytical_C"]
            < 0.0
            < coupling["T_out_0D_C"]
            < coupling["T_in_C"]
        )
        assert 0.0 < perf["eta_C"] < 1.0
        assert states["1"]["DeltaT_sup_C"] > 0.0
        assert states["3"]["DeltaT_sub_C"] > 0.0
        assert 0.0 < states["4"]["quality"] < 1.0

    def test_cfd_residuals_monotonic_decay_and_finite(self, residuals_data: dict[str, Any]) -> None:
        """Verify residual histories have no NaN/Inf and drop >= 2 orders of magnitude."""
        for key, entry in residuals_data.items():
            if not isinstance(entry, dict) or "iterations" not in entry:
                continue
            iters = entry["iterations"]
            assert iters == sorted(iters) and len(set(iters)) == len(
                iters
            ), f"Iterations in residuals.json[{key!r}] must be strictly increasing"
            for field in ("Ux", "Uy", "p_rgh", "h"):
                vals = [float(v) for v in entry[field]]
                assert all(
                    math.isfinite(v) and v > 0.0 for v in vals
                ), f"Non-finite or non-positive residual in {key}.{field}"
                assert vals[-1] < vals[0] * 1e-2, (
                    f"{key}.{field} did not decay by >= 2 orders of magnitude "
                    f"({vals[0]} -> {vals[-1]})"
                )

    def test_cfd_laminar_pressure_drop_and_mesh_refinement_ratio(
        self, cfd_validation_data: dict[str, Any]
    ) -> None:
        """Verify laminar DeltaP bounds, mesh refinement factor >= 2x, and wall K bounds."""
        coarse, fine = _get_mesh_entries(cfd_validation_data)
        assert fine["n_cells"] >= 2 * coarse["n_cells"]
        for label, mesh in (("coarse", coarse), ("fine", fine)):
            assert (
                0.5 < mesh["DeltaP_Pa"] < 50.0
            ), f"{label} DeltaP_Pa={mesh['DeltaP_Pa']} outside laminar channel range"
            assert (
                263.15 <= mesh["T_wall_min_K"] < 273.15
            ), f"{label} T_wall_min_K={mesh['T_wall_min_K']} outside [-10, 0) C frost window"

    def test_dist_no_broken_relative_asset_links_and_valid_qr_url(
        self, presentation_dir: Path, dist_dir: Path
    ) -> None:
        """Verify all href/src links in dist/index.html resolve and config.js QR URL is valid."""
        index_html = (dist_dir / "index.html").read_text(encoding="utf-8")
        refs = re.findall(r"""(?:src|href)=["']([^"']+)["']""", index_html)
        assert refs, "No src/href attributes found in dist/index.html"
        for ref in refs:
            if ref.startswith(("http://", "https://", "data:", "mailto:", "#")):
                continue
            rel = ref.lstrip("./") if ref.startswith("./") else ref.lstrip("/")
            assert (dist_dir / rel).is_file(), f"Broken local asset link in dist/index.html: {ref}"

        config_path = presentation_dir / "src" / "config.js"
        if shutil.which("node"):
            subprocess.run(["node", "--check", str(config_path)], check=True, timeout=10)
        qr_url = extract_qr_target_url(config_path)
        assert qr_url.startswith(("http://", "https://"))
        assert "localhost" not in qr_url.lower() and "127.0.0.1" not in qr_url


# =============================================================================
# TIER 3: CROSS-FEATURE CONSISTENCY
# =============================================================================


class TestTier3CrossFeatureConsistency:
    """Tier 3 tests verifying numeric and asset consistency across modules."""

    def test_cycle_0d_matches_cfd_validation_coupling(
        self, cycle_0d_data: dict[str, Any], cfd_validation_data: dict[str, Any]
    ) -> None:
        """Q_0D_W, T_out_0D_K, and m_dot_ch in cfd_validation.json match cycle_0d.json."""
        perf = cycle_0d_data["performance"]
        coupling = cycle_0d_data["coupling_2d"]
        cv = cfd_validation_data["cross_validation"]
        _coarse, fine = _get_mesh_entries(cfd_validation_data)

        assert cv["Q_0D_W"] == pytest.approx(perf["Q_dot_L_kW"] * 1000.0, abs=0.1)
        assert cv["T_out_0D_K"] == pytest.approx(coupling["T_out_0D_K"], abs=0.05)
        assert fine["m_dot_ch_kg_s"] == pytest.approx(coupling["m_dot_channel_kg_s"], rel=0.01)

    def test_cfd_validation_final_residuals_match_residuals_json(
        self, cfd_validation_data: dict[str, Any], residuals_data: dict[str, Any]
    ) -> None:
        """Final residuals in cfd_validation.json agree with trailing entries in residuals.json."""
        coarse, fine = _get_mesh_entries(cfd_validation_data)
        res_entries = sorted(
            [v for v in residuals_data.values() if isinstance(v, dict) and "iterations" in v],
            key=lambda e: int(e["iterations"][-1]) if len(e["iterations"]) else 0,
        )
        assert len(res_entries) >= 2

        # Match each mesh's final_residuals against one of the residuals.json mesh series
        for mesh in (coarse, fine):
            fin = mesh["final_residuals"]
            matched = any(
                all(
                    abs(float(fin[f]) - float(res_entry[f][-1])) <= 1e-8
                    for f in ("Ux", "Uy", "p_rgh", "h")
                )
                for res_entry in residuals_data.values()
                if isinstance(res_entry, dict) and "Ux" in res_entry
            )
            assert matched, f"Mesh final_residuals {fin} not found in residuals.json"

    def test_morning_report_numbers_match_cfd_validation_and_cycle_0d(
        self,
        repo_root: Path,
        cycle_0d_data: dict[str, Any],
        cfd_validation_data: dict[str, Any],
    ) -> None:
        """MORNING_REPORT.md reports real values matching cfd_validation.json & cycle_0d.json."""
        report_norm = normalize_pt_numbers(
            (repo_root / "MORNING_REPORT.md").read_text(encoding="utf-8")
        )
        cv = cfd_validation_data["cross_validation"]
        perf = cycle_0d_data["performance"]

        assert f"{perf['COP_R']:.2f}" in report_norm
        assert f"{perf['COP_BC']:.2f}" in report_norm
        assert (
            f"{perf['Q_dot_L_kW']:.4f}" in report_norm or f"{perf['Q_dot_L_kW']:.2f}" in report_norm
        )
        assert (
            f"{cv['T_wall_min_C']:.2f}" in report_norm or f"{cv['T_wall_min_C']:.1f}" in report_norm
        )
        assert (
            f"{cv['eps_Q_pct']:.2f}" in report_norm
            or f"{cv['eps_Q_pct']:.3f}" in report_norm
            or f"{cv['eps_Q_pct']:.4f}" in report_norm
            or f"{cv['eps_Q_pct']:.1f}" in report_norm
        )

    def test_public_data_and_media_mirrored_in_dist(
        self, presentation_dir: Path, dist_dir: Path
    ) -> None:
        """presentation/public/{data,media}/* matches presentation/dist/{data,media}/*."""
        public_dir = presentation_dir / "public"
        for sub in ("data", "media"):
            for src_file in sorted((public_dir / sub).iterdir()):
                if src_file.is_file():
                    dst_file = dist_dir / sub / src_file.name
                    assert dst_file.is_file(), f"Missing mirrored file in dist/: {dst_file}"
                    assert (
                        dst_file.read_bytes() == src_file.read_bytes()
                    ), f"Stale copy in dist/{sub}/{src_file.name} differs from public/{sub}/"

    def test_openfoam_case_coupling_flux_matches_cycle_0d(
        self, repo_root: Path, cycle_0d_data: dict[str, Any]
    ) -> None:
        """OpenFOAM case boundary file applies q_wall_W_m2 derived from cycle_0d.json."""
        of_root = repo_root / "openfoam" / "evaporator_channel_2d"
        q_wall = cycle_0d_data["coupling_2d"]["q_wall_W_m2"]
        expected_prefix = f"{q_wall:.2f}"

        all_case_texts = "\n".join(
            p.read_text(encoding="utf-8", errors="replace")
            for p in sorted(of_root.rglob("*"))
            if p.is_file() and not p.name.startswith("log.") and p.suffix != ".png"
        )
        assert (
            expected_prefix in all_case_texts
        ), f"Expected coupling heat flux {expected_prefix} W/m^2 not found in OpenFOAM case files"
        assert "laminar" in all_case_texts


# =============================================================================
# TIER 4: END-TO-END PIPELINE & CODE HYGIENE
# =============================================================================


class TestTier4PipelineAndCodeHygiene:
    """Tier 4 E2E HTTP serving and Python AST engineering standards checks."""

    def test_presentation_dist_serves_cleanly_over_http(self, dist_http_base_url: str) -> None:
        """Serve presentation/dist/ via HTTP and verify HTML, JSON, PNG, and JS/CSS return 200."""
        with urllib.request.urlopen(f"{dist_http_base_url}/", timeout=5) as resp:
            assert resp.status == 200
            html_body = resp.read().decode("utf-8")
        assert "<title>" in html_body.lower()

        asset_refs = re.findall(r"""(?:src|href)=["'](\./assets/[^"']+)["']""", html_body)
        endpoints = [
            "./data/cycle_0d.json",
            "./data/cfd_validation.json",
            "./data/residuals.json",
            "./media/field_T.png",
            "./media/field_U.png",
            "./media/thermal_boundary_layer.png",
            "./media/evaporator_3d.mp4",
            "./media/evaporator_3d_poster.png",
            "./media/machine_3d.mp4",
            "./media/machine_3d_poster.png",
            *asset_refs,
        ]
        for rel in endpoints:
            url = f"{dist_http_base_url}/{rel.lstrip('./')}"
            with urllib.request.urlopen(url, timeout=5) as resp:
                assert resp.status == 200, f"HTTP {resp.status} for {url}"
                payload = resp.read()
                assert len(payload) > 0, f"Empty HTTP response for {url}"
                if rel.endswith(".json"):
                    json.loads(payload.decode("utf-8"))

    def test_analysis_python_modules_ast_type_hints_docstrings_no_print(
        self, repo_root: Path
    ) -> None:
        """Verify analysis/*.py has zero print() calls and 100% type hints + docstrings."""
        analysis_dir = repo_root / "analysis"
        py_files = [p for p in sorted(analysis_dir.glob("*.py")) if p.name != "__init__.py"]
        assert (
            len(py_files) >= 2
        ), f"Expected cycle_0d.py & extract_cfd_validation.py in {analysis_dir}"

        for py_path in py_files:
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "print"
                ):
                    pytest.fail(f"Forbidden debug print() call at {py_path.name}:{node.lineno}")

                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    assert ast.get_docstring(
                        node
                    ), f"Missing docstring on {node.name} in {py_path.name}:{node.lineno}"
                    assert node.returns is not None, (
                        f"Missing return type annotation on {node.name} "
                        f"in {py_path.name}:{node.lineno}"
                    )
                    all_args = [
                        *node.args.posonlyargs,
                        *node.args.args,
                        *node.args.kwonlyargs,
                    ]
                    if node.args.vararg is not None:
                        all_args.append(node.args.vararg)
                    if node.args.kwarg is not None:
                        all_args.append(node.args.kwarg)
                    for arg in all_args:
                        if arg.arg in {"self", "cls"}:
                            continue
                        assert arg.annotation is not None, (
                            f"Missing type annotation for arg '{arg.arg}' of {node.name} "
                            f"in {py_path.name}:{node.lineno}"
                        )

    def test_unit_and_property_test_suites_exist(self, repo_root: Path) -> None:
        """Verify M1/M2 unit & Hypothesis property-based test suites exist."""
        tests_dir = repo_root / "tests"
        for filename in ("test_cycle_0d.py", "test_cfd_validation.py"):
            test_file = tests_dir / filename
            assert test_file.is_file(), f"Missing unit test suite: {test_file}"
            content = test_file.read_text(encoding="utf-8")
            assert "def test_" in content, f"No pytest test functions in {test_file}"
            assert (
                "@given" in content or "hypothesis" in content
            ), f"Expected Hypothesis property-based tests in {test_file}"
