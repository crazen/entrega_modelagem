"""Métricas de detecção e segmentação."""
from __future__ import annotations

import numpy as np


def box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def match(gts: list, preds: list, iou_thr: float) -> tuple[list[tuple[float, bool]], int, list[float]]:
    """Casamento guloso por confiança. preds = [(x1,y1,x2,y2,conf)].
    Retorna [(conf, é_TP)], nº de GT e IoU de cada GT encontrado."""
    used = set()
    out, ious = [], []
    for p in sorted(preds, key=lambda p: -p[4]):
        best, bj = 0.0, -1
        for j, g in enumerate(gts):
            if j in used:
                continue
            iou = box_iou(p[:4], g)
            if iou > best:
                best, bj = iou, j
        if best >= iou_thr:
            used.add(bj)
            out.append((p[4], True))
            ious.append(best)
        else:
            out.append((p[4], False))
    return out, len(gts), ious


def average_precision(scored: list[tuple[float, bool]], n_gt: int) -> float:
    """AP (interpolação em todos os pontos, estilo VOC/COCO)."""
    if n_gt == 0:
        return float("nan")
    if not scored:
        return 0.0
    s = sorted(scored, key=lambda x: -x[0])
    tp = np.cumsum([t for _, t in s])
    fp = np.cumsum([not t for _, t in s])
    rec = tp / n_gt
    prec = tp / np.maximum(tp + fp, 1e-9)
    mrec = np.concatenate([[0], rec, [1]])
    mpre = np.concatenate([[1], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def prf_at(scored: list[tuple[float, bool]], n_gt: int, thr: float) -> dict:
    tp = sum(1 for c, t in scored if c >= thr and t)
    fp = sum(1 for c, t in scored if c >= thr and not t)
    fn = n_gt - tp
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / n_gt if n_gt else float("nan")
    f1 = 2 * p * r / (p + r) if (tp and p + r) else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f1}


def best_f1_threshold(scored, n_gt) -> float:
    cands = sorted({round(c, 3) for c, _ in scored} | {0.25})
    return max(cands, key=lambda t: (prf_at(scored, n_gt, t)["f1"], t)) if cands else 0.25


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else float("nan")


def dice(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    s = a.sum() + b.sum()
    return float(2 * np.logical_and(a, b).sum() / s) if s else float("nan")


def boundary_f1(a: np.ndarray, b: np.ndarray, tol: int = 3) -> float:
    """F1 de contorno com tolerância de `tol` pixels (sensível a artefatos de borda)."""
    import cv2
    k = np.ones((3, 3), np.uint8)
    ea = cv2.morphologyEx(a.astype(np.uint8), cv2.MORPH_GRADIENT, k) > 0
    eb = cv2.morphologyEx(b.astype(np.uint8), cv2.MORPH_GRADIENT, k) > 0
    if ea.sum() == 0 or eb.sum() == 0:
        return float("nan")
    kd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    da = cv2.dilate(ea.astype(np.uint8), kd) > 0
    db = cv2.dilate(eb.astype(np.uint8), kd) > 0
    p = (ea & db).sum() / ea.sum()
    r = (eb & da).sum() / eb.sum()
    return float(2 * p * r / (p + r)) if p + r else 0.0
