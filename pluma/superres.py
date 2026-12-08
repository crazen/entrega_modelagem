"""Avaliação da super-resolução (seções 2.Q5 e 5).

Protocolo (apenas imagens do conjunto de TESTE, independentes do treino):
  1. original O (referência);
  2. versão de baixa resolução L = O reduzida `factor` vezes (INTER_AREA);
  3. L ampliada de volta ao tamanho de O por: bicúbica (linha de base) e por
     modelos de super-resolução (FSRCNN, ESPCN, EDSR via OpenCV dnn_superres);
  4. em cada versão: detecção YOLO (AP50, P, R contra as anotações) e
     segmentação SAM com a MESMA caixa anotada (IoU e F1 de contorno contra a
     máscara obtida na imagem original);
  5. fidelidade (PSNR/SSIM) e artefatos: razão de energia de bordas (variância do
     Laplaciano) dentro da pluma e no fundo — valores > 1 indicam detalhe criado.
Todas as imagens ficam ligadas em `sr_manifest.csv` (original, LR, ampliada).
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from . import metrics as M
from .segment import SamSegmenter, expand_box, postprocess
from .utils import (base_run, cv_path, imread, imwrite, log_experiment, read_json, read_yolo_label, resolve_run, run_out,
                    sha256_file, weights_path, write_json)

URLS = {
    "FSRCNN": "https://raw.githubusercontent.com/Saafke/FSRCNN_Tensorflow/master/models/FSRCNN_x{s}.pb",
    "ESPCN": "https://raw.githubusercontent.com/fannymonori/TF-ESPCN/master/export/ESPCN_x{s}.pb",
    "EDSR": "https://raw.githubusercontent.com/Saafke/EDSR_Tensorflow/master/models/EDSR_x{s}.pb",
    "LapSRN": "https://raw.githubusercontent.com/fannymonori/TF-LapSRN/master/export/LapSRN_x{s}.pb",
}


class Upscaler:
    def __init__(self, method: str, factor: int, model_dir: Path):
        self.method, self.factor = method, factor
        self.sr = None
        if method != "bicubic":
            if not hasattr(cv2, "dnn_superres"):
                raise SystemExit("OpenCV sem dnn_superres: instale `opencv-contrib-python` (veja README).")
            path = model_dir / f"{method}_x{factor}.pb"
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                url = URLS[method].format(s=factor)
                print(f"  baixando {method} x{factor} de {url}")
                urllib.request.urlretrieve(url, path)
            self.sr = cv2.dnn_superres.DnnSuperResImpl_create()
            self.sr.readModel(cv_path(path))
            self.sr.setModel(method.lower(), factor)
            self.model_sha = sha256_file(path)[:12]

    def __call__(self, lr: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        up = cv2.resize(lr, size, interpolation=cv2.INTER_CUBIC) if self.sr is None else self.sr.upsample(lr)
        return up if (up.shape[1], up.shape[0]) == size else cv2.resize(up, size, interpolation=cv2.INTER_CUBIC)


def _edge_energy(gray: np.ndarray, mask: np.ndarray) -> float:
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap[mask].var()) if mask.any() else float("nan")


def evaluate_superres(cfg, run_id: str | None = None) -> dict:
    from ultralytics import YOLO
    run_id = resolve_run(cfg, run_id)
    sc = cfg.section("superres")
    factor = int(sc.get("factor", 4))
    methods = ["original"] + list(sc.get("methods", ["bicubic", "FSRCNN", "ESPCN"]))
    info = read_json(cfg.p("models") / base_run(run_id) / "run_info.json")
    imgsz = int((info.get("params") or {}).get("imgsz") or cfg.section("yolo").get("imgsz", 640))
    ds = cfg.p("dataset") / info["data_version"]
    split = pd.read_csv(ds / "split.csv")
    test = split[split["split"] == "test"].copy()
    test["has_plume"] = test["n_boxes"] > 0
    n = int(sc.get("max_images", 40))

    def spaced(d: pd.DataFrame, k: int) -> pd.DataFrame:  # amostra espaçada ao longo das sequências
        d = d.sort_values(["group", "frame_idx", "image_id"], na_position="last")
        return d if len(d) <= k else d.iloc[np.linspace(0, len(d) - 1, k).round().astype(int)]
    pos, neg = test[test["has_plume"]], test[~test["has_plume"]]
    k_pos = min(len(pos), max(n - len(neg), int(n * 0.8)))
    test = pd.concat([spaced(pos, k_pos), spaced(neg, n - k_pos)])
    out = run_out(cfg, run_id, "superres")
    ups = {m: Upscaler(m, factor, cfg.abs(sc.get("model_dir", "models/superres"))) for m in methods if m != "original"}
    yolo = YOLO(str(weights_path(cfg, run_id)))
    d = cfg.section("detect")
    conf, mi = float(d.get("conf", 0.25)), float(d.get("match_iou", 0.5))
    sam = (SamSegmenter(cfg.section("sam").get("model", "sam2.1_t.pt"), device=str(cfg.section("yolo").get("device", "cpu")))
           if sc.get("sam_on_test", True) else None)
    pp = cfg.section("sam").get("postprocess") or {}
    rows, det_scored = [], {m: ([], 0) for m in methods}
    show = set()  # figuras de comparação: até 3 imagens com pluma por grupo, espaçadas no tempo
    for _, dg in test[test["has_plume"]].groupby("group"):
        ids = dg["image_id"].tolist()
        show |= {ids[i] for i in np.linspace(0, len(ids) - 1, min(3, len(ids))).round().astype(int)}
    for k, r in enumerate(test.itertuples()):
        src = ds / "images" / "test" / f"{r.image_id}{Path(r.path).suffix.lower()}"
        O = imread(src)
        H, W = O.shape[:2]
        L = cv2.resize(O, (max(1, W // factor), max(1, H // factor)), interpolation=cv2.INTER_AREA)
        lr_path = out / "images" / "lr" / f"{r.image_id}.png"
        imwrite(lr_path, L)
        gts = read_yolo_label(ds / "labels" / "test" / f"{r.image_id}.txt", W, H)
        variants = {"original": O, **{m: u(L, (W, H)) for m, u in ups.items()}}
        gO = cv2.cvtColor(O, cv2.COLOR_BGR2GRAY)
        plume_mask = np.zeros((H, W), bool)
        for g in gts:
            plume_mask[int(g[1]):int(g[3]), int(g[0]):int(g[2])] = True
        ref_masks = {}
        for m, V in variants.items():
            p = out / "images" / m / f"{r.image_id}.png"
            if m != "original":
                imwrite(p, V)
            res = yolo.predict(V, conf=0.001, imgsz=imgsz, verbose=False)[0]
            preds = [[*b, c] for b, c in zip(res.boxes.xyxy.cpu().numpy().tolist(), res.boxes.conf.cpu().numpy().tolist())]
            sc_, ng, _ = M.match(gts, preds, mi)
            s_old, n_old = det_scored[m]
            det_scored[m] = (s_old + sc_, n_old + ng)
            gV = cv2.cvtColor(V, cv2.COLOR_BGR2GRAY)
            row = {"image_id": r.image_id, "method": m, "factor": factor, "original_path": cfg.rel(src),
                   "lr_path": cfg.rel(lr_path), "output_path": cfg.rel(p) if m != "original" else cfg.rel(src),
                   "n_gt": len(gts), "detected": any(t for c, t in sc_ if c >= conf),
                   "max_conf": max([c for c, _ in sc_], default=0.0)}
            if m != "original":
                row["psnr"] = peak_signal_noise_ratio(O, V, data_range=255)
                row["ssim"] = structural_similarity(gO, gV, data_range=255)
                if plume_mask.any():
                    row["psnr_plume"] = peak_signal_noise_ratio(O[plume_mask], V[plume_mask], data_range=255)
                    row["edge_ratio_plume"] = _edge_energy(gV, plume_mask) / max(_edge_energy(gO, plume_mask), 1e-9)
                row["edge_ratio_background"] = _edge_energy(gV, ~plume_mask) / max(_edge_energy(gO, ~plume_mask), 1e-9)
            if sam is not None and gts:
                g = max(gts, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
                sam.set_image(V, f"{r.image_id}_{m}")
                bb = expand_box(g, float(cfg.section("sam").get("box_margin", 0.03)), W, H)
                mk, _ = sam(box=bb)
                mk = postprocess(mk, bb, pp) if mk is not None else np.zeros((H, W), bool)
                ref_masks[m] = mk
                if m != "original" and "original" in ref_masks:
                    row["sam_iou_vs_original"] = M.mask_iou(mk, ref_masks["original"])
                    row["sam_boundary_f1_vs_original"] = M.boundary_f1(mk, ref_masks["original"])
                row["sam_area_px"] = int(mk.sum())
            rows.append(row)
        if r.image_id in show and gts:
            _crop_grid(variants, ref_masks, gts, out / f"comparacao_{r.image_id}.jpg")
    df = pd.DataFrame(rows)
    df.to_csv(out / "sr_manifest.csv", index=False)
    summary = {}
    for m in methods:
        s, ng = det_scored[m]
        sub = df[df["method"] == m]
        summary[m] = {"AP50": M.average_precision(s, ng), **{k: v for k, v in M.prf_at(s, ng, conf).items()
                                                              if k in ("precision", "recall", "f1")}}
        for c in ("psnr", "ssim", "psnr_plume", "edge_ratio_plume", "edge_ratio_background",
                  "sam_iou_vs_original", "sam_boundary_f1_vs_original"):
            if c in sub and sub[c].notna().any():
                summary[m][c] = float(sub[c].mean())
    res = {"factor": factor, "n_images": int(test.shape[0]), "n_with_plume": int(test["has_plume"].sum()),
           "conf": conf, "methods": summary,
           "models": {m: getattr(u, "model_sha", None) for m, u in ups.items()}}
    write_json(out / "superres_results.json", res)
    _plot(summary, out / "superres_resumo.png", factor)
    log_experiment(cfg, "superres", run_id=run_id, **res)
    print(pd.DataFrame(summary).T.round(3).to_string())
    print(f"-> {cfg.rel(out)}")
    return res


def _crop_grid(variants: dict, masks: dict, gts: list, path: Path) -> None:
    g = max(gts, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    H, W = next(iter(variants.values())).shape[:2]
    bw, bh = g[2] - g[0], g[3] - g[1]
    x1, y1 = int(max(0, g[0] - 0.2 * bw)), int(max(0, g[1] - 0.2 * bh))
    x2, y2 = int(min(W, g[2] + 0.2 * bw)), int(min(H, g[3] + 0.2 * bh))
    tiles = []
    O = variants["original"][y1:y2, x1:x2]
    for m, V in variants.items():
        c = V[y1:y2, x1:x2].copy()
        if m in masks:
            cnts, _ = cv2.findContours(masks[m][y1:y2, x1:x2].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(c, cnts, -1, (0, 255, 255), 1)
        tiles.append((c, m))
        if m != "original":
            diff = cv2.applyColorMap(np.clip(cv2.absdiff(V[y1:y2, x1:x2], O).max(axis=2) * 4, 0, 255).astype(np.uint8),
                                     cv2.COLORMAP_INFERNO)
            tiles.append((diff, f"|{m}-orig| x4"))
    th = 260
    row = []
    for t, name in tiles:
        s = th / t.shape[0]
        t = cv2.resize(t, (max(1, int(t.shape[1] * s)), th), interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(t, (0, 0), (t.shape[1], 18), (0, 0, 0), -1)
        cv2.putText(t, name, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        row.append(t)
    imwrite(path, np.hstack(row))


def _plot(summary: dict, path: Path, factor: int) -> None:
    ms = list(summary)
    keys = [("AP50", "AP50 detecção"), ("recall", "revocação"), ("sam_iou_vs_original", "IoU SAM vs original"),
            ("ssim", "SSIM"), ("edge_ratio_plume", "energia de bordas na pluma (÷ original)")]
    keys = [k for k in keys if any(k[0] in summary[m] for m in ms)]
    fig, axes = plt.subplots(1, len(keys), figsize=(3.4 * len(keys), 3.4), squeeze=False)
    for ax, (k, lab) in zip(axes[0], keys):
        vals = [summary[m].get(k, np.nan) for m in ms]
        ax.bar(ms, vals, color=["#555"] + ["#3b6ea8"] * (len(ms) - 1))
        ax.set_title(lab, fontsize=9)
        ax.tick_params(axis="x", rotation=30, labelsize=8)
        if k == "edge_ratio_plume":
            ax.axhline(1, color="r", lw=0.8)
    fig.suptitle(f"Super-resolução: imagens de teste reduzidas {factor}x e reampliadas", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
