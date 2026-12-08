"""Funções utilitárias: E/S de imagens (compatível com caminhos com acento no
Windows), hashes, registro de experimentos e controle de versões."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".3gp"}


# ----------------------------------------------------------------------------- E/S
def imread(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, flags)
    if img is None:
        raise IOError(f"Não foi possível ler a imagem: {path}")
    return img


def imwrite(path: str | Path, img: np.ndarray, quality: int = 95) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    params = [cv2.IMWRITE_JPEG_QUALITY, int(quality)] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise IOError(f"Falha ao codificar {path}")
    buf.tofile(str(path))


def cv_path(path: str | Path) -> str:
    """OpenCV (FFmpeg) pode falhar com acentos no Windows: usa caminho relativo
    ao diretório atual quando possível (a parte com acento fica de fora)."""
    try:
        rel = os.path.relpath(path)
        if rel.isascii():
            return rel
    except ValueError:
        pass
    return str(path)


def write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (dt.datetime, dt.date, pd.Timestamp)):
        return o.isoformat()
    if isinstance(o, Path):
        return o.as_posix()
    return str(o)


# ----------------------------------------------------------------------------- hashes
def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def utc_now_iso() -> str:
    return utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")


# ----------------------------------------------------------------------------- reprodutibilidade
def git_info(root: Path) -> dict:
    def run(*args: str) -> str | None:
        try:
            return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True,
                                  timeout=10).stdout.strip() or None
        except Exception:
            return None
    commit = run("rev-parse", "--short", "HEAD")
    dirty = run("status", "--porcelain", "--", "pluma", "run.py", "config")
    return {"commit": commit, "dirty": bool(dirty)}


def env_info() -> dict:
    info = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("ultralytics", "torch", "cv2", "numpy", "pandas", "xarray"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            info[mod] = None
    return info


def log_experiment(cfg, step: str, **fields: Any) -> dict:
    """Acrescenta uma linha em experiments/registry.jsonl."""
    rec = {"time_utc": utc_now_iso(), "step": step, "config_sha": cfg.sha,
           "config": cfg.rel(cfg.path), "git": git_info(cfg.root), "env": env_info(), **fields}
    path = cfg.p("experiments") / "registry.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=_json_default) + "\n")
    return rec


# ----------------------------------------------------------------------------- versões de dados/modelo
def latest_dataset(cfg) -> str:
    p = cfg.p("dataset") / "latest.txt"
    if not p.exists():
        raise SystemExit("Nenhum conjunto de dados encontrado. Rode `python run.py split` primeiro.")
    return p.read_text(encoding="utf-8").strip()


def resolve_run(cfg, run_id: str | None) -> str:
    if run_id:
        return run_id
    p = cfg.p("models") / "latest_run.txt"
    if not p.exists():
        raise SystemExit("Nenhum modelo treinado. Rode `python run.py train` primeiro (ou informe --run).")
    return p.read_text(encoding="utf-8").strip()


def run_out(cfg, run_id: str, *parts: str) -> Path:
    p = cfg.p("outputs").joinpath(run_id, *parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


VARIANT_SEP = "__"


def base_run(run_id: str) -> str:
    """Treino (pasta em models/) de um id de análise. `<run>__anotacao` é a análise
    com as caixas ANOTADAS como prompt do SAM, usando os pesos/dados do treino `<run>`."""
    return run_id.split(VARIANT_SEP)[0]


def prompt_variant(run_id: str) -> str:
    """Origem das caixas usadas como prompt na análise: 'yolo' ou 'anotacao'."""
    return run_id.split(VARIANT_SEP, 1)[1] if VARIANT_SEP in run_id else "yolo"


def weights_path(cfg, run_id: str) -> Path:
    p = cfg.p("models") / base_run(run_id) / "weights" / "best.pt"
    if not p.exists():
        raise SystemExit(f"Pesos não encontrados: {p}")
    return p


# ----------------------------------------------------------------------------- manifesto e rótulos
def load_manifest(cfg) -> pd.DataFrame:
    files = [f for f in sorted(cfg.p("interim").glob("manifest_*.csv")) if f.stat().st_size > 2]
    if not files:
        raise SystemExit("Manifesto vazio: coloque os vídeos em data/raw/videos, descreva-os em "
                         "data/metadata/videos.yaml e rode `python run.py extract` (e/ou import-external).")
    df = pd.concat([pd.read_csv(f, dtype={"video_id": str, "group": str}) for f in files], ignore_index=True)
    return df.drop_duplicates("image_id", keep="last").reset_index(drop=True)


def label_path(cfg, image_id: str) -> Path:
    return cfg.p("labels") / f"{image_id}.txt"


def read_yolo_label(path: Path, w: int, h: int) -> list[list[float]]:
    """Lê rótulo YOLO e devolve caixas [x1, y1, x2, y2] em pixels."""
    boxes = []
    if not path.exists():
        return boxes
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        _, xc, yc, bw, bh = map(float, parts[:5])
        boxes.append([(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h])
    return boxes


def write_yolo_label(path: Path, boxes: list, w: int, h: int, cls: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for x1, y1, x2, y2 in boxes:
        x1, x2 = sorted((max(0, x1), min(w, x2)))
        y1, y2 = sorted((max(0, y1), min(h, y2)))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        lines.append(f"{cls} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
