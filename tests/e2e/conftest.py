"""Shared fixtures and opaque-box helpers for E2E verification of the seminar package."""

from __future__ import annotations

import functools
import http.server
import json
import logging
import re
import socketserver
import struct
import subprocess
import threading
from collections.abc import Iterator
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import matplotlib.image as mpimg
import numpy as np
import pytest

logger = logging.getLogger(__name__)

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
W3C_XML_PREFIXES = (
    "http://www.w3.org/",
    "https://www.w3.org/",
)
KNOWN_CDN_DOMAINS = (
    "cdn.jsdelivr.net",
    "unpkg.com",
    "cdnjs.cloudflare.com",
    "fonts.googleapis.com",
    "fonts.gstatic.com",
    "ajax.googleapis.com",
    "maxcdn.bootstrapcdn.com",
    "stackpath.bootstrapcdn.com",
    "esm.sh",
    "cdn.skypack.dev",
)


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    """HTTP request handler suppressing stderr access logs during E2E tests."""

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        """Log HTTP requests via structured logger at DEBUG level."""
        logger.debug("E2E HTTP server: " + format, *args)


class _TopLevelSectionExtractor(HTMLParser):
    """HTML parser extracting top-level <section>...</section> raw fragments."""

    def __init__(self) -> None:
        """Initialize section extraction parser state."""
        super().__init__(convert_charrefs=False)
        self.sections: list[str] = []
        self._depth: int = 0
        self._current_chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Track nesting depth of <section> tags."""
        if tag.lower() == "section":
            if self._depth == 0:
                self._current_chunks = []
            self._depth += 1
        if self._depth > 0:
            self._current_chunks.append(self.get_starttag_text() or f"<{tag}>")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Preserve self-closing tags inside captured <section> blocks."""
        if self._depth > 0:
            self._current_chunks.append(self.get_starttag_text() or f"<{tag}/>")

    def handle_endtag(self, tag: str) -> None:
        """Close current top-level <section> when depth returns to zero."""
        if self._depth > 0:
            self._current_chunks.append(f"</{tag}>")
            if tag.lower() == "section":
                self._depth -= 1
                if self._depth == 0:
                    self.sections.append("".join(self._current_chunks))
                    self._current_chunks = []

    def handle_data(self, data: str) -> None:
        """Capture text data inside active <section>."""
        if self._depth > 0:
            self._current_chunks.append(data)

    def handle_entityref(self, name: str) -> None:
        """Preserve HTML named entities."""
        if self._depth > 0:
            self._current_chunks.append(f"&{name};")

    def handle_charref(self, name: str) -> None:
        """Preserve HTML numeric character references."""
        if self._depth > 0:
            self._current_chunks.append(f"&#{name};")


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Return the workspace repository root directory."""
    return Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def cycle_0d_path(repo_root: Path) -> Path:
    """Return path to presentation/public/data/cycle_0d.json."""
    return repo_root / "presentation" / "public" / "data" / "cycle_0d.json"


@pytest.fixture(scope="session")
def cycle_0d_data(cycle_0d_path: Path) -> dict[str, Any]:
    """Load and return parsed cycle_0d.json."""
    assert cycle_0d_path.is_file(), f"Missing 0D output contract file: {cycle_0d_path}"
    return json.loads(cycle_0d_path.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def cfd_validation_path(repo_root: Path) -> Path:
    """Return path to presentation/public/data/cfd_validation.json."""
    return repo_root / "presentation" / "public" / "data" / "cfd_validation.json"


@pytest.fixture(scope="session")
def cfd_validation_data(cfd_validation_path: Path) -> dict[str, Any]:
    """Load and return parsed cfd_validation.json."""
    assert cfd_validation_path.is_file(), f"Missing CFD validation JSON: {cfd_validation_path}"
    return json.loads(cfd_validation_path.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def residuals_path(repo_root: Path) -> Path:
    """Return path to presentation/public/data/residuals.json."""
    return repo_root / "presentation" / "public" / "data" / "residuals.json"


@pytest.fixture(scope="session")
def residuals_data(residuals_path: Path) -> dict[str, Any]:
    """Load and return parsed residuals.json."""
    assert residuals_path.is_file(), f"Missing CFD residuals JSON: {residuals_path}"
    return json.loads(residuals_path.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def presentation_dir(repo_root: Path) -> Path:
    """Return path to presentation/ directory."""
    return repo_root / "presentation"


@pytest.fixture(scope="session")
def dist_dir(presentation_dir: Path) -> Path:
    """Return path to compiled presentation/dist/ directory."""
    return presentation_dir / "dist"


@pytest.fixture(scope="session")
def dist_http_base_url(dist_dir: Path) -> Iterator[str]:
    """Serve presentation/dist/ over an ephemeral loopback HTTP port."""
    assert (dist_dir / "index.html").is_file(), f"Missing dist/index.html at {dist_dir}"
    handler = functools.partial(_QuietHandler, directory=str(dist_dir))

    class _ReusableTCPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    server = _ReusableTCPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    logger.info("Started E2E dist HTTP server at http://127.0.0.1:%d", port)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()


def normalize_states(
    states_raw: dict[str, Any] | list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Normalize cycle_0d.json states from dict or list representation into a keyed dict.

    Args:
        states_raw: Raw ``states`` field from ``cycle_0d.json``.

    Returns:
        Mapping keyed by canonical state labels (``"1"``, ``"2s"``, ``"2"``, ``"3"``, ``"4"``).
    """
    if isinstance(states_raw, dict):
        return {str(k): v for k, v in states_raw.items()}
    if isinstance(states_raw, list):
        normalized: dict[str, dict[str, Any]] = {}
        for item in states_raw:
            key = item.get("state") or item.get("id") or item.get("label") or item.get("name")
            if key is not None:
                normalized[str(key)] = item
        return normalized
    raise TypeError(f"Unsupported states type: {type(states_raw)!r}")


def find_openfoam_solver_logs(openfoam_case_root: Path) -> list[Path]:
    """Locate real OpenFOAM solver log files under openfoam/evaporator_channel_2d/.

    Args:
        openfoam_case_root: Path to ``openfoam/evaporator_channel_2d``.

    Returns:
        Sorted list of solver log paths excluding mesh-utility logs.
    """
    candidates = [
        p
        for p in sorted(openfoam_case_root.rglob("log.*"))
        if p.is_file()
        and "blockmesh" not in p.name.lower()
        and "checkmesh" not in p.name.lower()
        and "foamtovtk" not in p.name.lower()
        and "postprocess" not in p.name.lower()
        and "foam" in p.name.lower()
    ]
    return candidates


def extract_openfoam_final_residuals(log_path: Path) -> dict[str, float]:
    """Parse final solver residuals per solved field from an OpenFOAM log file.

    Args:
        log_path: Path to an OpenFOAM solver log (e.g. ``log.buoyantSimpleFoam``).

    Returns:
        Dictionary mapping field name (e.g. ``Ux``, ``Uy``, ``p_rgh``, ``h``) to its
        final reported residual in the log.
    """
    pattern = re.compile(
        r"Solving for\s+([A-Za-z0-9_]+),\s+Initial residual\s*=\s*"
        r"([0-9eE.+\-]+),\s+Final residual\s*=\s*([0-9eE.+\-]+)"
    )
    finals: dict[str, float] = {}
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = pattern.search(line)
        if match:
            field_name, _init_val, final_val = match.groups()
            finals[field_name] = float(final_val)
    return finals


def read_png_dimensions(png_path: Path) -> tuple[int, int]:
    """Validate PNG signature and read image (width, height) from the IHDR chunk.

    Args:
        png_path: Path to a PNG image file.

    Returns:
        Tuple of ``(width, height)`` in pixels.
    """
    header = png_path.read_bytes()[:24]
    assert len(header) >= 24, f"PNG file truncated: {png_path}"
    assert header[:8] == PNG_SIGNATURE, f"Invalid PNG magic header in {png_path}"
    assert header[12:16] == b"IHDR", f"Missing PNG IHDR chunk in {png_path}"
    width, height = struct.unpack(">II", header[16:24])
    return int(width), int(height)


def analyze_png_visual(png_path: Path) -> dict[str, float]:
    """Compute RGB standard deviation, global luminance, and corner luminance of a PNG.

    Args:
        png_path: Path to a PNG image file.

    Returns:
        Dictionary with ``std_rgb``, ``mean_luminance``, and ``light_corners_count``.
    """
    arr = mpimg.imread(str(png_path))
    arr_f = arr.astype(np.float64)
    if arr_f.max() > 1.0:
        arr_f = arr_f / 255.0
    rgb = arr_f[..., :3] if arr_f.ndim == 3 else np.repeat(arr_f[..., None], 3, axis=-1)
    luminance = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    h_px, w_px = luminance.shape
    patch = max(10, min(40, h_px // 20, w_px // 20))
    corners = [
        luminance[:patch, :patch],
        luminance[:patch, -patch:],
        luminance[-patch:, :patch],
        luminance[-patch:, -patch:],
    ]
    light_corners = sum(1 for c in corners if float(np.mean(c)) > 0.75)
    return {
        "std_rgb": float(np.std(rgb)),
        "mean_luminance": float(np.mean(luminance)),
        "light_corners_count": float(light_corners),
    }


def extract_qr_target_url(config_js_path: Path) -> str:
    """Extract the configured GitHub Pages / QR target URL from presentation/src/config.js.

    Args:
        config_js_path: Path to ``presentation/src/config.js``.

    Returns:
        Configured URL string.
    """
    text = config_js_path.read_text(encoding="utf-8")
    try:
        node_script = (
            f"import * as cfg from {json.dumps(config_js_path.resolve().as_uri())};"
            "console.log(JSON.stringify(cfg));"
        )
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", node_script],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        parsed = json.loads(proc.stdout.strip())
        for candidate_key in ("QR_TARGET_URL", "QR_URL", "GITHUB_PAGES_URL", "qrUrl", "pagesUrl"):
            val = parsed.get(candidate_key)
            if isinstance(val, str) and val.startswith(("http://", "https://")):
                return val
        default_obj = parsed.get("default")
        if isinstance(default_obj, dict):
            for val in default_obj.values():
                if isinstance(val, str) and val.startswith(("http://", "https://")):
                    return val
        for val in parsed.values():
            if isinstance(val, str) and val.startswith(("http://", "https://")):
                return val
    except (subprocess.SubprocessError, FileNotFoundError, json.JSONDecodeError) as exc:
        logger.debug("Node ESM inspection fallback for config.js: %s", exc)

    urls = re.findall(r"https?://[^\s'\"`<>]+", text)
    assert urls, f"No http(s) QR URL found in {config_js_path}"
    return urls[0]


def extract_slides_from_presentation(dist_dir: Path, src_dir: Path) -> list[str]:
    """Extract ordered slide <section> fragments from built dist HTML or compiled JS bundle.

    Args:
        dist_dir: Path to ``presentation/dist``.
        src_dir: Path to ``presentation/src``.

    Returns:
        Ordered list of ``<section>...</section>`` HTML fragments.
    """
    index_html = (dist_dir / "index.html").read_text(encoding="utf-8")
    parser = _TopLevelSectionExtractor()
    parser.feed(index_html)
    if parser.sections:
        return parser.sections

    # Fallback if slides are injected dynamically by compiled JS modules in dist/assets/*.js
    js_files = sorted((dist_dir / "assets").glob("*.js")) if (dist_dir / "assets").is_dir() else []
    bundle_sections: list[str] = []
    for js_file in js_files:
        js_text = js_file.read_text(encoding="utf-8", errors="replace")
        matches = re.findall(r"<section\b[\s\S]*?</section>", js_text)
        for m in matches:
            unescaped = m.replace("\\n", "\n").replace('\\"', '"').replace("\\'", "'")
            bundle_sections.append(unescaped)
    if bundle_sections:
        return bundle_sections

    # Secondary fallback to src/slides if minified JS split template literals
    src_sections: list[str] = []
    if src_dir.is_dir():
        for src_file in sorted(src_dir.rglob("*.js")) + sorted(src_dir.rglob("*.html")):
            text = src_file.read_text(encoding="utf-8", errors="replace")
            src_sections.extend(re.findall(r"<section\b[\s\S]*?</section>", text))
    return src_sections


def extract_visible_slide_metrics(section_html: str) -> dict[str, int]:
    """Measure visible prose word count and max paragraph length of a slide <section>.

    Strips ``<script>``, ``<style>``, ``<svg>``, ``<footer>``, footnote elements,
    KaTeX elements, JS template expressions, and HTML tags so equations and vector
    diagrams are not miscounted as prose paragraphs.

    Args:
        section_html: Raw HTML string for one ``<section>`` slide.

    Returns:
        Dictionary containing ``visible_words`` and ``max_paragraph_words``.
    """
    cleaned = section_html
    cleaned = re.sub(r"<script\b[\s\S]*?</script>", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"<style\b[\s\S]*?</style>", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"<svg\b[\s\S]*?</svg>", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"<footer\b[\s\S]*?</footer>", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(
        r'<[a-zA-Z0-9]+\b[^>]*class=["\'][^"\']*footnote[^"\']*["\'][^>]*>[\s\S]*?</[a-zA-Z0-9]+>',
        " ",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\$\{[^}]+\}", " ", cleaned)

    paragraphs = re.findall(r"<p\b[^>]*>([\s\S]*?)</p>", cleaned, flags=re.IGNORECASE)
    max_p_words = 0
    for p_html in paragraphs:
        p_text = re.sub(r"<[^>]+>", " ", p_html)
        p_words = re.findall(r"\b[\wÀ-ÖØ-öø-ÿ-]+\b", p_text)
        max_p_words = max(max_p_words, len(p_words))

    text_only = re.sub(r"<[^>]+>", " ", cleaned)
    text_only = re.sub(r"&[a-zA-Z0-9#]+;", " ", text_only)
    words = re.findall(r"\b[\wÀ-ÖØ-öø-ÿ-]+\b", text_only)
    return {"visible_words": len(words), "max_paragraph_words": max_p_words}


def strip_js_license_comments(js_text: str) -> str:
    """Remove preserved license block comments (/*! ... */) from minified JS bundles."""
    return re.sub(r"/\*![\s\S]*?\*/", " ", js_text)


def normalize_pt_numbers(text: str) -> str:
    """Convert Portuguese decimal commas between digits into dots for numeric parsing."""
    return re.sub(r"(?<=\d),(?=\d)", ".", text)
