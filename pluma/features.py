"""Atributos visuais da máscara validada (seção 7).

Todas as medidas são APARENTES (projeção na imagem, em pixels ou fração da
imagem). A conversão para metros só é feita, como estimativa grosseira, se
`hfov_deg` e `distance_m_estimate` existirem nos metadados — ver colunas *_m_aprox.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
import pandas as pd

from .metadata import meta_by_id
from .utils import imread, log_experiment, resolve_run, run_out


def mask_features(m: np.ndarray, source_px=None) -> dict:
    H, W = m.shape
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return {}
    area = len(xs)
    x1, x2, y1, y2 = xs.min(), xs.max(), ys.min(), ys.max()
    width, height = x2 - x1 + 1, y2 - y1 + 1
    cx, cy = xs.mean(), ys.mean()
    # momentos centrais de 2ª ordem -> eixo principal (eixo y da imagem aponta para baixo;
    # invertemos para obter ângulos no sentido matemático usual, y para cima)
    mu20, mu02 = ((xs - cx) ** 2).mean(), ((ys - cy) ** 2).mean()
    mu11 = -((xs - cx) * (ys - cy)).mean()
    theta = 0.5 * math.degrees(math.atan2(2 * mu11, mu20 - mu02))  # (-90, 90], 0 = horizontal
    tilt = 90 - theta if theta >= 0 else -90 - theta                  # 0 = vertical, + = inclina p/ direita
    common = math.sqrt(((mu20 - mu02) / 2) ** 2 + mu11 ** 2)
    l1, l2 = (mu20 + mu02) / 2 + common, (mu20 + mu02) / 2 - common
    elong = math.sqrt(l1 / l2) if l2 > 1e-9 else float("inf")
    # base da pluma: pixel informado nos metadados ou parte mais baixa da máscara
    if source_px is not None:
        bx, by = float(source_px[0]), float(source_px[1])
    else:
        band = ys >= y2 - max(2, int(0.05 * height))
        bx, by = float(np.median(xs[band])), float(y2)
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    perim = float(sum(cv2.arcLength(c, True) for c in cnts))
    hull = cv2.convexHull(np.vstack(cnts)) if cnts else None
    solidity = area / cv2.contourArea(hull) if hull is not None and cv2.contourArea(hull) > 0 else float("nan")
    return {
        "area_px": int(area), "width_px": int(width), "height_px": int(height),
        "aspect_w_h": width / height, "centroid_u": cx, "centroid_v": cy,
        "centroid_u_norm": cx / W, "centroid_v_norm": cy / H,
        "orientation_deg": theta, "tilt_from_vertical_deg": tilt, "elongation": elong,
        "image_fraction": area / (W * H), "bbox_x1": int(x1), "bbox_y1": int(y1), "bbox_x2": int(x2), "bbox_y2": int(y2),
        "base_u": bx, "base_v": by, "lean_du_px": cx - bx, "lean_dv_px": cy - by,  # base -> centroide
        "perimeter_px": perim, "solidity": solidity,
    }


def _metric(meta: dict, W: int) -> tuple[float | None, float | None]:
    """Metros por pixel aproximados no plano da pluma (câmera pinhole) e incerteza relativa."""
    fov, d = meta.get("hfov_deg"), meta.get("distance_m_estimate")
    if not fov or not d:
        return None, None
    mpp = 2 * float(d) * math.tan(math.radians(float(fov)) / 2) / W
    rel = float(meta.get("distance_uncertainty_m") or 0.3 * float(d)) / float(d)
    return mpp, rel


def compute_features(cfg, run_id: str | None = None) -> pd.DataFrame:
    run_id = resolve_run(cfg, run_id)
    sc = cfg.section("sam")
    seg_dir = cfg.p("outputs") / run_id / "segmentation"
    segs = pd.read_csv(seg_dir / "segments.csv", dtype={"video_id": str})
    rev_p = seg_dir / "review.csv"
    rev = pd.read_csv(rev_p).set_index("seg_id") if rev_p.exists() else pd.DataFrame()
    metas = meta_by_id(cfg)
    rows = []
    for r in segs.to_dict("records"):
        status, mpath = "auto", r.get("mask_path")
        if r["seg_id"] in rev.index:
            status = rev.loc[r["seg_id"], "status"]
            if isinstance(rev.loc[r["seg_id"], "mask_path_final"], str):
                mpath = rev.loc[r["seg_id"], "mask_path_final"]
        validated = status in ("accepted", "revised") or (status == "auto" and bool(r["qc_pass"]) and sc.get("accept_qc_auto", True))
        base = {k: r[k] for k in ("seg_id", "image_id", "video_id", "det", "frame_idx", "t_video_s", "timestamp_utc",
                                  "split", "det_conf", "box_x1", "box_y1", "box_x2", "box_y2", "sam_score", "stability", "qc_pass")}
        base.update(review_status=status, validated=bool(validated), mask_path=mpath)
        if status == "rejected" or not isinstance(mpath, str):
            rows.append(base)
            continue
        m = imread(cfg.abs(mpath), cv2.IMREAD_GRAYSCALE) > 0
        meta = metas.get(str(r["video_id"]), {})
        f = mask_features(m, meta.get("source_px"))
        mpp, rel = _metric(meta, m.shape[1])
        if mpp and f:
            f.update(width_m_aprox=f["width_px"] * mpp, height_m_aprox=f["height_px"] * mpp,
                     area_m2_aprox=f["area_px"] * mpp ** 2, metric_rel_uncertainty=rel)
        rows.append({**base, **f})
    df = pd.DataFrame(rows)
    out = run_out(cfg, run_id, "features")
    df.to_csv(out / "features.csv", index=False)
    cols = ["area_px", "width_px", "height_px", "aspect_w_h", "centroid_u", "centroid_v", "orientation_deg",
            "tilt_from_vertical_deg", "image_fraction"]
    v = df[df["validated"]] if "validated" in df else df
    summary = v.groupby("video_id")[[c for c in cols if c in v]].describe().T if len(v) else pd.DataFrame()
    summary.to_csv(out / "features_summary_by_video.csv")
    log_experiment(cfg, "features", run_id=run_id, n=len(df), n_validated=int(df.get("validated", pd.Series(dtype=bool)).sum()),
                   review_status=df["review_status"].value_counts().to_dict() if len(df) else {})
    print(f"Atributos de {len(df)} máscaras ({int(df['validated'].sum()) if len(df) else 0} validadas) -> {cfg.rel(out)}")
    return df
