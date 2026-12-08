"""Empacota o projeto para rodar no Google Colab (`python run.py pack`).

O pacote leva código, configuração, metadados, RÓTULOS (data/labels) e as listas
de download (data/raw/figlib/*.download.json). As imagens não vão junto: o Colab
baixa exatamente os mesmos arquivos com `python run.py fetch` (mais rápido que
enviar centenas de MB pelo navegador e respeita a licença do HPWREN).
"""
from __future__ import annotations

import zipfile
from pathlib import Path

from .metadata import load_metadata
from .utils import label_path, load_manifest, utc_now_iso

INCLUDE = ["run.py", "requirements.txt", "setup.sh", "setup.ps1", "README.md", ".gitignore",
           "pluma/*.py", "config/*.yaml", "data/metadata/*.yaml", "data/labels/*.txt",
           "data/raw/figlib/*.download.json", "colab/*.ipynb", "experiments/registry.jsonl",
           "data/**/.gitkeep"]
DATA = ["data/raw/figlib/*/*.jpg", "data/external/pyro-sdis/raw/*.parquet"]


def annotation_status(cfg) -> dict:
    """Quantos quadros das sequências ainda estão sem rótulo (por vídeo)."""
    try:
        man = load_manifest(cfg)
    except SystemExit:
        return {}
    man = man[man["source_type"] == "video"]
    out = {}
    for vid, g in man.groupby("video_id"):
        n_lab = sum(label_path(cfg, i).exists() for i in g["image_id"])
        out[str(vid)] = {"total": int(len(g)), "rotulados": int(n_lab), "faltam": int(len(g) - n_lab)}
    return out


def make_pack(cfg, out: str | None = None, with_data: bool = False) -> Path:
    root = cfg.root
    dst = Path(out) if out else root / "pluma_colab.zip"
    files: set[Path] = set()
    for pat in INCLUDE + (DATA if with_data else []):
        files.update(p for p in root.glob(pat) if p.is_file() and "__pycache__" not in p.parts)
    status = annotation_status(cfg)
    analyze = {str(m["id"]) for m in load_metadata(cfg) if m.get("analyze")}
    missing = {v: s for v, s in status.items() if s["faltam"]}
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(files):
            z.write(f, Path("pluma_projeto") / f.relative_to(root))
        lines = [f"Pacote gerado em {utc_now_iso()} por `python run.py pack`.", "",
                 "Situação da anotação (quadros das sequências):"]
        lines += [f"  {v}: {s['rotulados']}/{s['total']} rotulados" for v, s in status.items()]
        z.writestr("pluma_projeto/PACOTE_LEIAME.txt", "\n".join(lines) + "\n")
    mb = dst.stat().st_size / 1e6
    print(f"Pacote: {dst} ({len(files)} arquivos, {mb:.1f} MB)")
    for v, s in status.items():
        print(f"  {v:16s} {s['rotulados']:3d}/{s['total']:3d} rotulados")
    if missing:
        tot = sum(s["faltam"] for s in missing.values())
        crit = [v for v in missing if v in analyze]
        print(f"\n  [ATENÇÃO] {tot} quadros ainda sem rótulo. Quadros sem rótulo ficam FORA do treino/teste.")
        if crit:
            print(f"  Os vídeos de teste {crit} estão incompletos: as métricas do teste ficariam só com os negativos.\n"
                  "  Rode `python run.py annotate --only-missing` e depois `python run.py pack` de novo.")
    return dst
