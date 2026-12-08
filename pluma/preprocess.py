"""Extração de quadros, pré-processamento registrado e importação de dados
externos (seções 3 e 5). Os arquivos originais nunca são alterados."""
from __future__ import annotations

import datetime as dt
import random
import re
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from .metadata import load_metadata, start_time_utc, to_local_iso
from .utils import (IMG_EXTS, VIDEO_EXTS, cv_path, imread, imwrite, label_path, log_experiment,
                    sha256_file, utc_now_iso, write_json, write_yolo_label)

ROT = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def image_stats(img: np.ndarray) -> dict:
    """Descritores globais usados para analisar as condições (iluminação/contraste)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = np.bincount(gray.ravel(), minlength=256).astype(float)
    p = hist / hist.sum()
    p = p[p > 0]
    return {
        "brightness": float(gray.mean() / 255),          # iluminação média
        "contrast": float(gray.std() / 255),             # contraste RMS
        "saturation": float(hsv[..., 1].mean() / 255),
        "entropy": float(-(p * np.log2(p)).sum()),
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
    }


def resize_max_side(img: np.ndarray, max_side: int | None) -> tuple[np.ndarray, float]:
    if not max_side:
        return img, 1.0
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return img, 1.0
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA), s


def open_video(path: Path, auto_orientation: bool = True) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(cv_path(path))
    if not cap.isOpened():
        cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Não foi possível abrir o vídeo: {path}")
    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1 if auto_orientation else 0)
    return cap


SEQ_RE = re.compile(r"^(\d{9,11})(?:_([-+]\d+))?$")  # <epoch UTC>[_<offset s>] (convenção FIgLib)


def extract_sequence(cfg, meta: dict, transforms: list) -> list[dict]:
    """Sequência de imagens de câmera fixa (ex.: HPWREN FIgLib). O horário de cada
    quadro vem do nome do arquivo (epoch UNIX, UTC) — não há relógio a estimar.
    Quadros com offset <= -`auto_negative_margin_s` (bem antes do aparecimento
    visível da fumaça) recebem rótulo vazio automaticamente."""
    ex = cfg.section("extract")
    src = cfg.abs(meta["file"])
    vid = str(meta["id"])
    files = []
    for f in sorted(src.iterdir()):
        mm = SEQ_RE.match(f.stem)
        if f.suffix.lower() in IMG_EXTS and mm:
            files.append((int(mm.group(1)), int(mm.group(2)) if mm.group(2) else None, f))
    if not files:
        print(f"  [aviso] {vid}: nenhuma imagem <epoch>[_<offset>].jpg em {src} (rode `python run.py fetch`).")
        return []
    files.sort()
    tz = meta.get("timezone")
    auto_neg = meta.get("auto_negative_before_ignition", False)
    margin = float(meta.get("auto_negative_margin_s", 120))
    out_dir = cfg.p("interim") / "frames" / vid
    if out_dir.exists():
        shutil.rmtree(out_dir)
    rot = int(meta.get("rotate") or 0) % 360
    rows, n_neg, n_neg_new, orig_size, new_size = [], 0, 0, None, None
    e0 = files[0][0]
    for k, (ep, off, f) in enumerate(tqdm(files, desc=f"  {vid}", unit="img", leave=False)):
        img = imread(f)
        orig_size = img.shape[1], img.shape[0]
        if rot in ROT:
            img = cv2.rotate(img, ROT[rot])
        img, _ = resize_max_side(img, ex.get("max_side"))
        new_size = img.shape[1], img.shape[0]
        image_id = f"{vid}_f{k:06d}"
        path = out_dir / f"{image_id}.jpg"
        imwrite(path, img, ex.get("jpeg_quality", 95))
        ts = dt.datetime.fromtimestamp(ep, dt.timezone.utc)
        rows.append({
            "image_id": image_id, "path": cfg.rel(path), "group": str(meta.get("group") or vid), "source_type": "video",
            "video_id": vid, "role": meta.get("role", "plume"), "frame_idx": k, "t_video_s": float(ep - e0),
            "timestamp_utc": ts.strftime("%Y-%m-%dT%H:%M:%S.000Z"), "timestamp_local": to_local_iso(ts, tz),
            "timezone": tz, "width": img.shape[1], "height": img.shape[0], "sha256": sha256_file(path),
            "source_file": cfg.rel(f), "source_sha256": sha256_file(f), "seq_offset_s": off, **image_stats(img)})
        neg = meta.get("role") == "negative" or (auto_neg and off is not None and off <= -margin)
        if neg:
            n_neg += 1  # quadros que recebem rótulo vazio automático (contados mesmo se o rótulo já existir)
            if not label_path(cfg, image_id).exists():
                write_yolo_label(label_path(cfg, image_id), [], img.shape[1], img.shape[0])
                n_neg_new += 1
    dts = np.diff([e for e, _, _ in files])
    transforms.append({
        "video_id": vid, "source": cfg.rel(src), "kind": "sequência de imagens (horário do nome do arquivo)",
        "n_source_images": len(files), "frame_interval_s_median": float(np.median(dts)) if len(dts) else None,
        "duration_s": float(files[-1][0] - e0), "extract_fps_effective": 1 / float(np.median(dts)) if len(dts) else None,
        "extra_rotation_deg": rot, "original_size": orig_size, "output_size": new_size, "max_side": ex.get("max_side"),
        "format": f"JPEG q={ex.get('jpeg_quality', 95)}", "n_extracted": len(rows),
        "start_time_utc": rows[0]["timestamp_utc"], "timezone": tz,
        "auto_negative": f"offset <= -{margin:.0f} s" if auto_neg else None, "n_auto_negative": n_neg, "n_auto_negative_new_labels": n_neg_new})
    print(f"  {vid}: {len(rows)} imagens ({orig_size} -> {new_size}), intervalo mediano "
          f"{transforms[-1]['frame_interval_s_median']:.0f} s, {n_neg} negativos automáticos")
    return rows


def extract_video(cfg, meta: dict, transforms: list) -> list[dict]:
    ex = cfg.section("extract")
    src = cfg.abs(meta["file"])
    if not src.exists():
        print(f"  [aviso] vídeo/sequência não encontrado, ignorado: {src}")
        return []
    if src.is_dir():
        return extract_sequence(cfg, meta, transforms)
    vid = str(meta["id"])
    cap = open_video(src, ex.get("auto_orientation", True))
    fps = cap.get(cv2.CAP_PROP_FPS) or float(meta.get("fps") or 30)
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, round(fps / float(ex.get("fps", 2.0))))
    t0 = start_time_utc(meta)
    if t0 is None:
        print(f"  [aviso] {vid}: sem horário de início -> sem integração meteorológica.")
    tz = meta.get("timezone")
    out_dir = cfg.p("interim") / "frames" / vid
    if out_dir.exists():
        shutil.rmtree(out_dir)
    rot = int(meta.get("rotate") or 0) % 360
    rows, idx, orig_size, new_size = [], 0, None, None
    pbar = tqdm(total=n_total or None, desc=f"  extraindo {vid}", unit="q", leave=False)
    while True:
        if not cap.grab():
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            t_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            t = t_ms / 1000 if (t_ms > 0 or idx == 0) else idx / fps
            orig_size = frame.shape[1], frame.shape[0]
            if rot in ROT:
                frame = cv2.rotate(frame, ROT[rot])
            frame, _ = resize_max_side(frame, ex.get("max_side"))
            new_size = frame.shape[1], frame.shape[0]
            image_id = f"{vid}_f{idx:06d}"
            path = out_dir / f"{image_id}.jpg"
            imwrite(path, frame, ex.get("jpeg_quality", 95))
            ts = t0 + dt.timedelta(seconds=t) if t0 else None
            rows.append({
                "image_id": image_id, "path": cfg.rel(path), "group": str(meta.get("group") or vid), "source_type": "video",
                "video_id": vid, "role": meta.get("role", "plume"), "frame_idx": idx, "t_video_s": round(t, 4),
                "timestamp_utc": ts.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z" if ts else None,
                "timestamp_local": to_local_iso(ts, tz), "timezone": tz,
                "width": frame.shape[1], "height": frame.shape[0], "sha256": sha256_file(path),
                **image_stats(frame)})
            if meta.get("role") == "negative" and not label_path(cfg, image_id).exists():
                write_yolo_label(label_path(cfg, image_id), [], frame.shape[1], frame.shape[0])
        idx += 1
        pbar.update(1)
    pbar.close()
    cap.release()
    transforms.append({
        "video_id": vid, "source": cfg.rel(src), "source_sha256": sha256_file(src),
        "fps_video": fps, "n_frames_video": idx, "duration_s": idx / fps if fps else None,
        "extract_every_n_frames": step, "extract_fps_effective": fps / step,
        "auto_orientation": ex.get("auto_orientation", True), "extra_rotation_deg": rot,
        "original_size": orig_size, "output_size": new_size, "max_side": ex.get("max_side"),
        "format": f"JPEG q={ex.get('jpeg_quality', 95)}", "n_extracted": len(rows),
        "start_time_utc": t0.isoformat() if t0 else None, "timezone": tz})
    print(f"  {vid}: {len(rows)} quadros ({fps:.2f} fps, 1 a cada {step}) {orig_size} -> {new_size}")
    return rows


def import_negative_images(cfg, transforms: list) -> list[dict]:
    src_dir = cfg.p("raw_negatives")
    rows = []
    if not src_dir.exists():
        return rows
    ex = cfg.section("extract")
    out_dir = cfg.p("interim") / "frames" / "negatives"
    for f in sorted(src_dir.iterdir()):
        if f.suffix.lower() in VIDEO_EXTS:
            print(f"  [aviso] vídeo em negatives/ ({f.name}): descreva-o em videos.yaml com role: negative.")
            continue
        if f.suffix.lower() not in IMG_EXTS:
            continue
        img, _ = resize_max_side(imread(f), ex.get("max_side"))
        image_id = f"neg_{f.stem}".replace(" ", "_")
        path = out_dir / f"{image_id}.jpg"
        imwrite(path, img, ex.get("jpeg_quality", 95))
        rows.append({"image_id": image_id, "path": cfg.rel(path), "group": image_id, "source_type": "image",
                     "video_id": None, "role": "negative", "frame_idx": None, "t_video_s": None,
                     "timestamp_utc": None, "timestamp_local": None, "timezone": None,
                     "width": img.shape[1], "height": img.shape[0], "sha256": sha256_file(path),
                     **image_stats(img)})
        if not label_path(cfg, image_id).exists():
            write_yolo_label(label_path(cfg, image_id), [], img.shape[1], img.shape[0])
        transforms.append({"image": cfg.rel(f), "source_sha256": sha256_file(f), "output": cfg.rel(path),
                           "max_side": ex.get("max_side")})
    if rows:
        print(f"  negativos (imagens): {len(rows)}")
    return rows


def extract_all(cfg, only: list[str] | None = None) -> pd.DataFrame:
    metas = load_metadata(cfg)
    if not metas:
        print("Nenhum vídeo em data/metadata/videos.yaml.")
    transforms: list = []
    rows: list = []
    for m in metas:
        if only and str(m["id"]) not in only:
            continue
        rows += extract_video(cfg, m, transforms)
    rows += import_negative_images(cfg, transforms)
    out = cfg.p("interim") / "manifest_videos.csv"
    df = pd.DataFrame(rows)
    if only and out.exists():  # preserva os vídeos não reextraídos
        old = pd.read_csv(out, dtype={"video_id": str, "group": str})
        df = pd.concat([old[~old["video_id"].isin(only) & (old["source_type"] != "image")], df], ignore_index=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    log_path = cfg.p("interim") / "transforms_log.json"
    write_json(log_path, {"created_utc": utc_now_iso(), "transforms": transforms})
    log_experiment(cfg, "extract", n_images=len(df), manifest=cfg.rel(out), transforms_log=cfg.rel(log_path))
    print(f"Manifesto: {cfg.rel(out)} ({len(df)} imagens). Transformações: {cfg.rel(log_path)}")
    restore_external_frames(cfg)
    return df


def restore_external_frames(cfg) -> None:
    """Recria em data/interim/frames os quadros de conjuntos externos (Pyro-SDIS) que
    faltarem, copiando de data/external/<conjunto>/images e conferindo o SHA-256 do
    manifesto. Sem isso, `extract` numa cópia nova do projeto deixaria o `split` sem
    essas imagens."""
    for man_p in sorted(cfg.p("interim").glob("manifest_ext_*.csv")):
        man = pd.read_csv(man_p)
        name = man_p.stem.replace("manifest_ext_", "")
        img_dir = cfg.p("external") / ("pyro-sdis" if name == "pyro" else name) / "images"
        restored, missing, bad = 0, 0, 0
        for r in man.itertuples():
            dst = cfg.abs(r.path)
            if dst.exists():
                continue
            src = img_dir / str(r.external_source).split("/")[-1]
            if not src.exists():
                missing += 1
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            if sha256_file(dst) != r.sha256:
                bad += 1
            restored += 1
        if restored or missing:
            print(f"  {man_p.name}: {restored} quadros restaurados de {cfg.rel(img_dir)}"
                  + (f", {bad} com SHA-256 diferente do manifesto" if bad else "")
                  + (f"; {missing} ausentes (rode `python run.py fetch pyro`)" if missing else ""))


def import_external(cfg, src: str, name: str, class_map: dict[int, int], max_images: int | None = None) -> None:
    """Importa um conjunto público em formato YOLO (images/ + labels/).
    `class_map` mapeia classes de origem para 0 (pluma); as demais são descartadas.
    Imagens sem nenhuma classe mapeada viram exemplos negativos (fundo)."""
    src_dir = Path(src).resolve()
    imgs = sorted(p for p in src_dir.rglob("*") if p.suffix.lower() in IMG_EXTS)
    if not imgs:
        raise SystemExit(f"Nenhuma imagem em {src_dir}")
    if max_images and len(imgs) > max_images:
        random.Random(cfg["project"]["seed"]).shuffle(imgs)
        imgs = sorted(imgs[:max_images])
    group = f"ext_{name}"
    out_dir = cfg.p("interim") / "frames" / group
    rows = []
    for i, f in enumerate(tqdm(imgs, desc=f"importando {name}")):
        parts = list(f.parts)
        lab = None
        if "images" in parts:
            j = len(parts) - 1 - parts[::-1].index("images")
            lab = Path(*parts[:j], "labels", *parts[j + 1:]).with_suffix(".txt")
        img = imread(f)
        h, w = img.shape[:2]
        image_id = f"{group}_{i:06d}"
        dst = out_dir / f"{image_id}{f.suffix.lower()}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dst)
        lines = []
        if lab and lab.exists():
            for line in lab.read_text(encoding="utf-8").splitlines():
                p = line.split()
                if len(p) >= 5 and int(float(p[0])) in class_map:
                    lines.append(" ".join([str(class_map[int(float(p[0]))]), *p[1:5]]))
        label_path(cfg, image_id).parent.mkdir(parents=True, exist_ok=True)
        label_path(cfg, image_id).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        rows.append({"image_id": image_id, "path": cfg.rel(dst), "group": group, "source_type": "external",
                     "video_id": None, "role": "plume" if lines else "negative", "frame_idx": None,
                     "t_video_s": None, "timestamp_utc": None, "timestamp_local": None, "timezone": None,
                     "width": w, "height": h, "sha256": sha256_file(dst), "external_source": cfg.rel(f)
                     if str(f).startswith(str(cfg.root)) else str(f), **image_stats(img)})
    out = cfg.p("interim") / f"manifest_{group}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    log_experiment(cfg, "import_external", name=name, source=str(src_dir), class_map=class_map, n_images=len(rows))
    print(f"{len(rows)} imagens importadas como grupo '{group}' -> {cfg.rel(out)}")
