"""Executive & technical one-page reports: HTML via Jinja2, PDF via WeasyPrint."""
from __future__ import annotations

import os
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from .config import REPO_ROOT

TEMPLATES = REPO_ROOT / "reports" / "templates"
DEFAULT_WINDOWS_PANGO_DIR = Path(r"C:\msys64\ucrt64\bin")


class PdfBackendUnavailableError(RuntimeError):
    """Raised when WeasyPrint or its native Pango/Cairo libraries are unavailable."""


def _configure_windows_pango() -> None:
    if os.name == "nt" and not os.getenv("WEASYPRINT_DLL_DIRECTORIES"):
        if DEFAULT_WINDOWS_PANGO_DIR.exists():
            os.environ["WEASYPRINT_DLL_DIRECTORIES"] = str(DEFAULT_WINDOWS_PANGO_DIR)


def is_pdf_backend_available() -> bool:
    """Return True if WeasyPrint and its native Pango DLLs can be imported cleanly."""
    _configure_windows_pango()
    try:
        from weasyprint import HTML  # noqa: F401
        return True
    except (ImportError, OSError):
        return False


def render_html(context: dict, template: str = "zone_report.html") -> str:
    env = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=select_autoescape(["html"]))
    return env.get_template(template).render(**context)


def render_pdf(
    context: dict,
    out_path: str | Path | None = None,
    template: str = "zone_report.html",
) -> bytes:
    _configure_windows_pango()
    try:
        from weasyprint import HTML
    except (ImportError, OSError) as exc:
        raise PdfBackendUnavailableError(
            "WeasyPrint PDF backend is unavailable (missing Pango/Cairo native libraries). "
            "On Windows, install MSYS2 mingw-w64-ucrt-x86_64-pango and set "
            "WEASYPRINT_DLL_DIRECTORIES=C:\\msys64\\ucrt64\\bin."
        ) from exc

    pdf = HTML(string=render_html(context, template=template), base_url=str(TEMPLATES)).write_pdf()
    if out_path:
        Path(out_path).write_bytes(pdf)
    return pdf
