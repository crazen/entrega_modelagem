"""Exporta o relatório (RELATORIO.md) para HTML autocontido e PDF.

HTML: Markdown -> HTML (tabelas), com as figuras embutidas em base64, de modo que
o arquivo funciona sozinho. PDF: impressão do HTML por um navegador Chromium em
modo headless (Chrome ou Edge). Sem navegador, só o HTML é gerado.
"""
from __future__ import annotations

import base64
import mimetypes
import os
import re
import shutil
import subprocess
from pathlib import Path

from .utils import resolve_run, run_out

CSS = """
@page { size: A4; margin: 16mm 14mm; }
body { font-family: "Segoe UI", Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; color: #1d1d1f;
       max-width: 1000px; margin: 0 auto; }
h1 { font-size: 19pt; border-bottom: 2px solid #1f4e79; padding-bottom: 4px; }
h2 { font-size: 15pt; color: #1f4e79; margin-top: 1.6em; border-bottom: 1px solid #d0d7de; }
h3 { font-size: 12.5pt; color: #1f4e79; margin-top: 1.3em; }
h4 { font-size: 11pt; margin-top: 1.1em; }
table { border-collapse: collapse; margin: 0.6em 0; font-size: 8.4pt; width: 100%; }
th, td { border: 1px solid #c8ced6; padding: 3px 5px; vertical-align: top; }
th { background: #eef2f6; }
tr { page-break-inside: avoid; }
img { max-width: 100%; max-height: 118mm; width: auto; height: auto; display: block; margin: 0.5em auto; page-break-inside: avoid; }
code { font-family: Consolas, monospace; font-size: 0.92em; background: #f3f4f6; padding: 0 2px; }
p { text-align: justify; }
"""


def _browser() -> str | None:
    cands = [shutil.which(n) for n in ("chrome", "google-chrome", "chromium", "chromium-browser", "msedge")]
    pf = [os.environ.get(k, "") for k in ("ProgramFiles", "ProgramFiles(x86)", "LocalAppData")]
    for base in pf:
        if base:
            cands += [str(Path(base) / "Google/Chrome/Application/chrome.exe"),
                      str(Path(base) / "Microsoft/Edge/Application/msedge.exe")]
    return next((c for c in cands if c and Path(c).exists()), None)


def _embed_images(html: str, base: Path) -> str:
    def rep(m):
        src = m.group(2)
        p = (base / src).resolve()
        if not p.exists():
            return m.group(0)
        mime = mimetypes.guess_type(p.name)[0] or "image/png"
        data = base64.b64encode(p.read_bytes()).decode()
        return f'{m.group(1)}data:{mime};base64,{data}{m.group(3)}'
    return re.sub(r'(<img[^>]*src=")([^"]+)(")', rep, html)


def export_report(cfg, run_id: str | None = None) -> Path:
    import markdown
    run_id = resolve_run(cfg, run_id)
    rep = run_out(cfg, run_id, "report")
    md_path = rep / "RELATORIO.md"
    if not md_path.exists():
        raise SystemExit("RELATORIO.md não encontrado: rode `python run.py report` antes.")
    body = markdown.markdown(md_path.read_text(encoding="utf-8"), extensions=["tables", "fenced_code", "sane_lists"])
    body = body.replace("<h2>Anexos", '<h2 style="page-break-before: always">Anexos')  # anexos em página nova
    body = _embed_images(body, rep)
    title = f"Detecção e análise de pluma — {run_id}"
    html = (f'<!DOCTYPE html><html lang="pt-BR"><head><meta charset="utf-8"><title>{title}</title>'
            f"<style>{CSS}</style></head><body>{body}</body></html>")
    html_path = rep / "RELATORIO.html"
    html_path.write_text(html, encoding="utf-8")
    print(f"HTML: {cfg.rel(html_path)}")
    exe = _browser()
    if not exe:
        print("  [aviso] Chrome/Edge não encontrado: PDF não gerado (abra o HTML e imprima em PDF).")
        return html_path
    pdf_path = rep / "RELATORIO.pdf"
    cmd = [exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf_path.resolve()}",
           html_path.resolve().as_uri()]
    try:
        subprocess.run(cmd, check=True, timeout=180, capture_output=True)
    except Exception as e:  # noqa: BLE001
        print(f"  [aviso] falha ao gerar PDF com {exe}: {e}")
        return html_path
    print(f"PDF: {cfg.rel(pdf_path)}")
    return pdf_path
