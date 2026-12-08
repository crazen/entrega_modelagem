"""Segmentação assistida por SAM a partir das caixas do YOLO (seções 2.Q2 e 7).

Para cada quadro com detecção:
  1. prompt base = caixa do YOLO expandida (box_margin);
  2. variações do prompt (caixa perturbada e caixa + ponto central) medem a
     ESTABILIDADE da máscara (IoU médio com a máscara base);
  3. pós-processamento registrado (abertura, maior componente, preenchimento);
  4. controle de qualidade automático (score, estabilidade, ocupação da caixa).
A máscara automática é uma PROPOSTA: use `python run.py review` para revisá-la.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from .metrics import mask_iou
from .utils import imread, imwrite, log_experiment, resolve_run, run_out


class SamSegmenter:
    """Envolve o SAM/SAM2 do Ultralytics guardando os embeddings da imagem atual,
    de modo que vários prompts na mesma imagem custem só uma passagem do encoder."""

    def __init__(self, model_name: str, device: str = "cpu"):
        from ultralytics.models.sam import Predictor, SAM2Predictor
        cls = SAM2Predictor if "sam2" in model_name.lower() else Predictor
        self.model_name = model_name
        self.pred = cls(overrides=dict(conf=0.25, task="segment", mode="predict", imgsz=1024, model=model_name,
                                       save=False, verbose=False, device=device))
        self._key = None
        self._shape = None

    def set_image(self, img: np.ndarray, key: str) -> None:
        if key != self._key:
            self.pred.set_image(img)
            self._key, self._shape = key, img.shape[:2]

    def __call__(self, box=None, points=None, labels=None) -> tuple[np.ndarray | None, float]:
        kw = {}
        if box is not None:
            kw["bboxes"] = [[float(v) for v in box]]
        if points:
            kw["points"] = [[[float(x), float(y)] for x, y in points]]
            kw["labels"] = [[int(l) for l in labels]]
        r = self.pred(**kw)[0]
        if r.masks is None or len(r.masks.data) == 0:
            return None, float("nan")
        m = r.masks.data[0].cpu().numpy() > 0.5
        if m.shape != self._shape:
            m = cv2.resize(m.astype(np.uint8), (self._shape[1], self._shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        score = float(r.boxes.conf[0]) if r.boxes is not None and len(r.boxes.conf) else float("nan")
        return m, score


def expand_box(box, margin: float, w: int, h: int) -> list[float]:
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * margin, (y2 - y1) * margin
    return [max(0, x1 - dx), max(0, y1 - dy), min(w - 1, x2 + dx), min(h - 1, y2 + dy)]


def jitter_boxes(box, j: float, w: int, h: int) -> list[list[float]]:
    """Perturbações determinísticas: expandir, encolher e deslocar a caixa."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    outs = [[x1 - j * bw, y1 - j * bh, x2 + j * bw, y2 + j * bh],
            [x1 + j * bw, y1 + j * bh, x2 - j * bw, y2 - j * bh],
            [x1 + j * bw, y1, x2 + j * bw, y2],
            [x1 - j * bw, y1, x2 - j * bw, y2]]
    return [[max(0, a), max(0, b), min(w - 1, c), min(h - 1, d)] for a, b, c, d in outs]


def postprocess(mask: np.ndarray, box, pp: dict) -> np.ndarray:
    m = mask.astype(np.uint8)
    k = int(pp.get("open_kernel", 0) or 0)
    if k > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    cm = pp.get("clip_to_box_margin")
    if cm is not None and box is not None:
        h, w = m.shape
        b = expand_box(box, float(cm), w, h)
        clip = np.zeros_like(m)
        clip[int(b[1]):int(b[3]) + 1, int(b[0]):int(b[2]) + 1] = 1
        m &= clip
    if pp.get("keep_largest", True) and m.any():
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n > 2:
            m = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    if pp.get("fill_holes", True) and m.any():
        inv = (1 - m).astype(np.uint8)
        n, lab = cv2.connectedComponents(inv, connectivity=4)
        border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])))
        holes = ~np.isin(lab, list(border)) & (inv > 0)
        m[holes] = 1
    return m.astype(bool)


def mask_centroid_point(mask: np.ndarray) -> tuple[float, float] | None:
    """Ponto interno à máscara mais distante da borda (bom ponto positivo)."""
    if not mask.any():
        return None
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(np.argmax(dist), dist.shape)
    return float(x), float(y)


def overlay(img: np.ndarray, mask: np.ndarray | None, box=None, color=(0, 140, 255), points=None, labels=None,
            text: str | None = None) -> np.ndarray:
    vis = img.copy()
    if mask is not None and mask.any():
        col = np.zeros_like(img)
        col[:] = color
        vis[mask] = cv2.addWeighted(img, 0.45, col, 0.55, 0)[mask]
        cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, (255, 255, 255), 1)
    if box is not None:
        cv2.rectangle(vis, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 0, 255), 2)
    for (x, y), l in zip(points or [], labels or []):
        cv2.circle(vis, (int(x), int(y)), 6, (0, 255, 0) if l == 1 else (0, 0, 255), -1)
        cv2.circle(vis, (int(x), int(y)), 6, (255, 255, 255), 1)
    if text:
        cv2.putText(vis, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def side_by_side(img, mask, ov) -> np.ndarray:
    m = np.dstack([mask.astype(np.uint8) * 255] * 3) if mask is not None else np.zeros_like(img)
    return np.hstack([img, m, ov])


def segment_one(seg: SamSegmenter, img: np.ndarray, key: str, box, sc: dict) -> dict:
    """Segmenta um quadro e mede estabilidade frente a variações do prompt."""
    h, w = img.shape[:2]
    pp = sc.get("postprocess") or {}
    seg.set_image(img, key)
    base_box = expand_box(box, float(sc.get("box_margin", 0.03)), w, h)
    raw, score = seg(box=base_box)
    if raw is None:
        return {"mask": None, "score": score, "box": base_box}
    base = postprocess(raw, base_box, pp)
    ious = {}
    for k, jb in enumerate(jitter_boxes(base_box, float(sc.get("jitter", 0.06)), w, h)):
        m, _ = seg(box=jb)
        ious[f"iou_jitter{k}"] = mask_iou(base, postprocess(m, jb, pp)) if m is not None else 0.0
    if sc.get("center_point", True):
        pt = mask_centroid_point(base)
        if pt:
            m, _ = seg(box=base_box, points=[pt], labels=[1])
            ious["iou_box_plus_point"] = mask_iou(base, postprocess(m, base_box, pp)) if m is not None else 0.0
    return {"mask": base, "score": score, "box": base_box, **ious}


def segment_frames(cfg, run_id: str | None = None) -> Path:
    run_id = resolve_run(cfg, run_id)
    sc = cfg.section("sam")
    qc = sc.get("qc") or {}
    out = run_out(cfg, run_id, "segmentation")
    pred = pd.read_csv(cfg.p("outputs") / run_id / "predictions" / "frames.csv", dtype={"video_id": str})
    det = pred[pred["det"] > 0]
    seg = SamSegmenter(sc.get("model", "sam2.1_t.pt"), device=str(cfg.section("yolo").get("device", "cpu")))
    rows = []
    every = int(sc.get("overlay_every", 5))
    for k, r in enumerate(tqdm(list(det.itertuples()), desc="SAM")):
        img = imread(cfg.abs(r.path))
        h, w = img.shape[:2]
        res = segment_one(seg, img, r.image_id, [r.x1, r.y1, r.x2, r.y2], sc)
        m = res.pop("mask")
        sid = f"{r.image_id}_d{r.det}"
        row = {"seg_id": sid, "image_id": r.image_id, "video_id": r.video_id, "det": r.det, "frame_idx": r.frame_idx,
               "t_video_s": r.t_video_s, "timestamp_utc": r.timestamp_utc, "split": r.split, "path": r.path,
               "width": w, "height": h, "det_conf": r.conf, "box_x1": r.x1, "box_y1": r.y1, "box_x2": r.x2, "box_y2": r.y2,
               "sam_score": res.pop("score"), **{k2: v for k2, v in res.items() if k2 != "box"}}
        if m is None or not m.any():
            row.update(mask_path=None, mask_area=0, box_fill=0.0, stability=0.0, qc_pass=False)
            rows.append(row)
            continue
        mp = out / "masks" / f"{sid}.png"
        imwrite(mp, m.astype(np.uint8) * 255)
        bw, bh = max(1.0, r.x2 - r.x1), max(1.0, r.y2 - r.y1)
        stab = [v for k2, v in row.items() if k2.startswith("iou_")]
        row["stability"] = float(np.nanmean(stab)) if stab else float("nan")
        row["mask_path"] = cfg.rel(mp)
        row["mask_area"] = int(m.sum())
        row["box_fill"] = float(m[int(r.y1):int(r.y2) + 1, int(r.x1):int(r.x2) + 1].sum() / (bw * bh))
        row["qc_pass"] = bool((np.isnan(row["sam_score"]) or row["sam_score"] >= qc.get("min_score", 0.5))
                              and row["stability"] >= qc.get("min_stability", 0.8)
                              and qc.get("min_box_fill", 0.05) <= row["box_fill"] <= qc.get("max_box_fill", 0.98))
        rows.append(row)
        if k % every == 0:
            ov = overlay(img, m, [r.x1, r.y1, r.x2, r.y2],
                         text=f"score {row['sam_score']:.2f} | estab. {row['stability']:.2f} | QC {'ok' if row['qc_pass'] else 'X'}")
            imwrite(out / "overlays" / f"{sid}.jpg", side_by_side(img, m, ov), 88)
    df = pd.DataFrame(rows)
    path = out / "segments.csv"
    df.to_csv(path, index=False)
    summ = {"n": len(df), "qc_pass_rate": float(df["qc_pass"].mean()) if len(df) else None,
            "stability_mean": float(df["stability"].mean()) if len(df) else None,
            "sam_model": sc.get("model"), "prompt": "caixa YOLO expandida", "postprocess": sc.get("postprocess")}
    log_experiment(cfg, "segment", run_id=run_id, **summ)
    print(f"{len(df)} máscaras; QC ok: {summ['qc_pass_rate']}; estabilidade média: {summ['stability_mean']} -> {cfg.rel(path)}")
    return path
