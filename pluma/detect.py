"""Treinamento, avaliação e inferência do detector YOLO (seções 2.Q1 e 6)."""
from __future__ import annotations

import datetime as dt
import math
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import metrics as M
from .metadata import analysis_videos, meta_by_id
from .utils import (base_run, imread, imwrite, label_path, latest_dataset, load_manifest, log_experiment, prompt_variant,
                    read_json, read_yolo_label, resolve_run, run_out, weights_path, write_json)


# ----------------------------------------------------------------------------- treino
def train(cfg, data_version: str | None = None, epochs: int | None = None, model: str | None = None,
          imgsz: int | None = None, batch: int | None = None) -> str:
    """Treina o YOLO. `model`, `imgsz` e `batch` sobrescrevem a config (comparação de
    configurações na VALIDAÇÃO); os valores usados ficam em run_info.json e no registro."""
    from ultralytics import YOLO
    import ultralytics
    y = dict(cfg.section("yolo"))
    y.update({k: v for k, v in (("model", model), ("imgsz", imgsz), ("batch", batch)) if v})
    version = data_version or latest_dataset(cfg)
    data_yaml = cfg.p("dataset") / version / "data.yaml"
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_id = f"yolo_{stamp}_{version}"
    params = dict(data=str(data_yaml), epochs=int(epochs or y.get("epochs", 60)), imgsz=int(y.get("imgsz", 640)),
                  batch=int(y.get("batch", 8)), patience=int(y.get("patience", 20)), device=y.get("device", "cpu"),
                  workers=int(y.get("workers", 2)), seed=int(cfg["project"]["seed"]),
                  deterministic=bool(y.get("deterministic", True)), optimizer=y.get("optimizer", "auto"),
                  single_cls=True, project=str(cfg.p("models")), name=run_id, exist_ok=False, plots=True,
                  verbose=False, **(y.get("augment") or {}))
    print(f"Treinando {y.get('model')} em {version} -> run {run_id}")
    model = YOLO(y.get("model", "yolo11n.pt"))
    model.train(**params)
    run_dir = cfg.p("models") / run_id
    best = run_dir / "weights" / "best.pt"
    if not best.exists():
        raise SystemExit("Treino terminou sem best.pt")
    info = {"run_id": run_id, "data_version": version, "base_model": y.get("model"),
            "ultralytics": ultralytics.__version__, "params": {k: v for k, v in params.items() if k != "data"},
            "data_yaml": cfg.rel(data_yaml), "weights": cfg.rel(best)}
    write_json(run_dir / "run_info.json", info)
    (cfg.p("models") / "latest_run.txt").write_text(run_id, encoding="utf-8")
    res_csv = run_dir / "results.csv"
    last = {}
    if res_csv.exists():
        r = pd.read_csv(res_csv)
        r.columns = [c.strip() for c in r.columns]
        last = r.iloc[-1].to_dict()
    log_experiment(cfg, "train", run_id=run_id, data_version=version, params=info["params"],
                   weights=info["weights"], final_epoch_metrics=last)
    print(f"Pesos: {cfg.rel(best)}")
    return run_id


def select_model(cfg, runs: list[str], notes: dict | None = None, data_version: str | None = None) -> str:
    """Escolhe entre treinos usando SÓ a validação: valida o best.pt de cada um no MESMO
    conjunto de validação (o da versão de dados `data_version`, padrão: a mais recente),
    para que treinos feitos com versões diferentes sejam comparáveis, e fica com o maior
    mAP50. Registra tudo em models/model_selection.json e no registro de experimentos."""
    from ultralytics import YOLO
    common = data_version or latest_dataset(cfg)
    ds = cfg.p("dataset") / common
    cands = []
    for r in runs:
        info = _run_info(cfg, r)
        m = YOLO(str(weights_path(cfg, r))).val(data=str(ds / "data.yaml"), split="val", imgsz=run_imgsz(cfg, info), batch=8,
                                                  device=cfg.section("yolo").get("device", "cpu"), plots=False, verbose=False,
                                                  project=str(cfg.p("models") / r), name="val_selecao", exist_ok=True)
        cands.append({"run_id": r, "data_version": info["data_version"], "base_model": info["base_model"],
                      "imgsz": info["params"]["imgsz"], "val_mAP50": round(float(m.box.map50), 4),
                      "val_mAP50_95": round(float(m.box.map), 4), "val_precision": round(float(m.box.mp), 4),
                      "val_recall": round(float(m.box.mr), 4), "nota": (notes or {}).get(r, "")})
    best = max(cands, key=lambda c: c["val_mAP50"])
    sel = {"criterio": f"maior mAP50 do best.pt no conjunto de VALIDAÇÃO comum (dados {common})", "validacao_comum": common,
           "candidatos": cands, "escolhido": best["run_id"]}
    write_json(cfg.p("models") / "model_selection.json", sel)
    (cfg.p("models") / "latest_run.txt").write_text(best["run_id"], encoding="utf-8")
    log_experiment(cfg, "model_selection", **sel)
    print(pd.DataFrame(cands).drop(columns=["nota"]).to_string(index=False))
    print(f"Escolhido: {best['run_id']}")
    return best["run_id"]


# ----------------------------------------------------------------------------- inferência
def predict_paths(model, paths: list[Path], conf: float, imgsz: int, iou: float = 0.5) -> dict[str, list]:
    out = {}
    for k in range(0, len(paths), 16):
        chunk = paths[k:k + 16]
        imgs = [imread(p) for p in chunk]
        res = model.predict(imgs, conf=conf, imgsz=imgsz, iou=iou, verbose=False)
        for p, r in zip(chunk, res):
            b = r.boxes
            out[p.stem] = [] if b is None else [[*xy, c] for xy, c in zip(b.xyxy.cpu().numpy().tolist(),
                                                                           b.conf.cpu().numpy().tolist())]
    return out


def _run_info(cfg, run_id):
    return read_json(cfg.p("models") / base_run(run_id) / "run_info.json")


def run_imgsz(cfg, info: dict) -> int:
    """Resolução de entrada usada NO TREINO desses pesos (não a da config atual)."""
    return int((info.get("params") or {}).get("imgsz") or cfg.section("yolo").get("imgsz", 640))


def _ring_contrast(gray: np.ndarray, box) -> float:
    """Contraste pluma-fundo: |média dentro da caixa − média num anel ao redor|."""
    h, w = gray.shape
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    bw, bh = x2 - x1, y2 - y1
    X1, Y1 = max(0, x1 - bw // 4), max(0, y1 - bh // 4)
    X2, Y2 = min(w, x2 + bw // 4), min(h, y2 + bh // 4)
    outer = gray[Y1:Y2, X1:X2].astype(float)
    inner = gray[max(0, y1):y2, max(0, x1):x2].astype(float)
    ring_sum = outer.sum() - inner.sum()
    ring_n = outer.size - inner.size
    if inner.size == 0 or ring_n <= 0:
        return float("nan")
    return abs(inner.mean() - ring_sum / ring_n) / 255


def _draw(img, gts, preds, thr):
    vis = img.copy()
    for g in gts:
        cv2.rectangle(vis, (int(g[0]), int(g[1])), (int(g[2]), int(g[3])), (0, 200, 0), 3)
    for p in preds:
        if p[4] < thr:
            continue
        cv2.rectangle(vis, (int(p[0]), int(p[1])), (int(p[2]), int(p[3])), (0, 0, 255), 2)
        cv2.putText(vis, f"{p[4]:.2f}", (int(p[0]), max(15, int(p[1]) - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 255), 2)
    return vis


def _gallery(items, path, ncol=4, tile=(400, 260)):
    if not items:
        return
    rows = []
    for k in range(0, len(items), ncol):
        row = []
        for img, title in items[k:k + ncol]:
            t = cv2.resize(img, tile, interpolation=cv2.INTER_AREA)
            cv2.rectangle(t, (0, 0), (tile[0], 20), (0, 0, 0), -1)
            cv2.putText(t, title[:55], (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
            row.append(t)
        while len(row) < ncol:
            row.append(np.zeros_like(row[0]))
        rows.append(np.hstack(row))
    imwrite(path, np.vstack(rows))


def evaluate(cfg, run_id: str | None = None) -> dict:
    from ultralytics import YOLO
    run_id = resolve_run(cfg, run_id)
    info = _run_info(cfg, run_id)
    ds = cfg.p("dataset") / info["data_version"]
    split = pd.read_csv(ds / "split.csv", dtype={"video_id": str, "group": str})
    d = cfg.section("detect")
    imgsz = run_imgsz(cfg, info)
    out = run_out(cfg, run_id, "detection_eval")
    model = YOLO(str(weights_path(cfg, run_id)))
    metas = meta_by_id(cfg)
    results: dict = {"run_id": run_id, "data_version": info["data_version"]}

    # métricas oficiais do Ultralytics (mAP50 e mAP50-95)
    for s in ("val", "test"):
        try:
            m = model.val(data=str(ds / "data.yaml"), split=s, imgsz=imgsz, batch=8, device=cfg.section("yolo").get("device", "cpu"),
                          project=str(out), name=f"ultralytics_{s}", exist_ok=True, plots=True, verbose=False)
            results[f"ultralytics_{s}"] = {"mAP50": float(m.box.map50), "mAP50_95": float(m.box.map),
                                           "precision": float(m.box.mp), "recall": float(m.box.mr)}
        except Exception as e:  # noqa: BLE001
            print(f"  [aviso] val do Ultralytics falhou em {s}: {e}")

    per_box_rows, per_img_rows = [], []
    scored_by = {}
    for s in ("val", "test"):
        sub = split[split["split"] == s]
        paths = [ds / "images" / s / f"{i}{Path(p).suffix.lower()}" for p, i in zip(sub["path"], sub["image_id"])]
        preds = predict_paths(model, paths, conf=0.001, imgsz=imgsz, iou=float(d.get("iou_nms", 0.5)))
        scored, n_gt = [], 0
        for r, p in zip(sub.itertuples(), paths):
            gts = read_yolo_label(ds / "labels" / s / f"{r.image_id}.txt", r.width, r.height)
            pr = preds.get(r.image_id, [])
            sc, ng, _ = M.match(gts, pr, float(d.get("match_iou", 0.5)))
            scored += sc
            n_gt += ng
            per_img_rows.append({"split": s, "image_id": r.image_id, "group": r.group, "n_gt": len(gts),
                                 "preds": pr, "gts": gts, "path": p, "scored": sc, "domain": _domain(r.group)})
        scored_by[s] = (scored, n_gt)
        pd.DataFrame([{"image_id": x["image_id"], "x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3], "conf": b[4]}
                      for x in per_img_rows if x["split"] == s for b in x["preds"]]).to_csv(out / f"predictions_{s}.csv", index=False)

    thr_default = float(d.get("conf", 0.25))
    thr_val = M.best_f1_threshold(*scored_by["val"])  # escolhido SÓ na validação
    for s, (scored, n_gt) in scored_by.items():
        results[s] = {"n_images": sum(1 for x in per_img_rows if x["split"] == s), "n_gt_boxes": n_gt,
                      "AP50": M.average_precision(scored, n_gt),
                      f"conf_{thr_default}": M.prf_at(scored, n_gt, thr_default),
                      f"conf_val_bestF1_{thr_val}": M.prf_at(scored, n_gt, thr_val)}
        # mesma métrica separada por fonte/domínio (ex.: HPWREN x Pyro-SDIS)
        by = {}
        for dom in sorted({x["domain"] for x in per_img_rows if x["split"] == s}):
            xs = [x for x in per_img_rows if x["split"] == s and x["domain"] == dom]
            sc_d = [t for x in xs for t in x["scored"]]
            ng_d = sum(x["n_gt"] for x in xs)
            by[dom] = {"n_images": len(xs), "n_gt_boxes": ng_d,
                       "AP50": M.average_precision(sc_d, ng_d) if ng_d else None,
                       f"conf_{thr_default}": M.prf_at(sc_d, ng_d, thr_default) if ng_d else None,
                       f"conf_val_bestF1_{thr_val}": M.prf_at(sc_d, ng_d, thr_val) if ng_d else None}
        results[s]["by_domain"] = by
    results["threshold_default"] = thr_default
    results["threshold_val_bestF1"] = thr_val

    # análise por condição (Q1): detecção de cada caixa anotada no teste e na validação
    man = load_manifest(cfg).set_index("image_id")
    for x in per_img_rows:
        r = man.loc[x["image_id"]] if x["image_id"] in man.index else None
        img = imread(x["path"])
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        H, W = gray.shape
        keep = [p for p in x["preds"] if p[4] >= thr_default]
        tags = (metas.get(str(r["video_id"]), {}).get("capture_conditions") or {}) if r is not None else {}
        x["n_fp"] = sum(1 for _, t in M.match(x["gts"], keep, float(d.get("match_iou", 0.5)))[0] if not t)
        x["detected_any"] = bool(keep)
        for g in x["gts"]:
            sc, _, ious = M.match([g], keep, float(d.get("match_iou", 0.5)))
            per_box_rows.append({
                "split": x["split"], "image_id": x["image_id"], "group": x["group"],
                "detected": any(t for _, t in sc), "iou": max(ious) if ious else 0.0,
                "brightness": float(gray.mean() / 255), "contrast": float(gray.std() / 255),
                "plume_bg_contrast": _ring_contrast(gray, g),
                "box_rel_area": (g[2] - g[0]) * (g[3] - g[1]) / (W * H), "tag_fonte": x["domain"],
                **{f"tag_{k}": v for k, v in tags.items() if isinstance(v, (str, int, float, bool))}})
    boxes = pd.DataFrame(per_box_rows)
    boxes.to_csv(out / "per_box_conditions.csv", index=False)
    neg = [x for x in per_img_rows if x["n_gt"] == 0]
    results["negatives"] = {s: {"n_images": sum(1 for x in neg if x["split"] == s),
                                "images_with_false_detection": sum(1 for x in neg if x["split"] == s and x["detected_any"]),
                                "by_domain": {dom: {"n_images": sum(1 for x in neg if x["split"] == s and x["domain"] == dom),
                                                    "images_with_false_detection": sum(1 for x in neg if x["split"] == s
                                                                                       and x["domain"] == dom and x["detected_any"])}
                                              for dom in sorted({x["domain"] for x in neg if x["split"] == s})}}
                            for s in ("val", "test")}
    cond_tables = {}
    if not boxes.empty:
        for col, label in (("brightness", "iluminação (brilho médio)"), ("contrast", "contraste global"),
                           ("plume_bg_contrast", "contraste pluma-fundo"), ("box_rel_area", "tamanho aparente (distância)")):
            vals = boxes[col].dropna()
            if vals.nunique() < 3:
                continue
            b = boxes.copy()
            b["bin"] = pd.qcut(b[col], q=3, duplicates="drop")
            t = b.groupby("bin", observed=True).agg(n=("detected", "size"), recall=("detected", "mean"),
                                                     iou_medio=("iou", "mean")).reset_index()
            t["bin"] = t["bin"].astype(str)
            cond_tables[col] = t
            t.to_csv(out / f"recall_by_{col}.csv", index=False)
        for col in [c for c in boxes.columns if c.startswith("tag_")]:
            t = boxes.groupby(col).agg(n=("detected", "size"), recall=("detected", "mean"), iou_medio=("iou", "mean")).reset_index()
            cond_tables[col] = t.rename(columns={col: "bin"})
            t.to_csv(out / f"recall_by_{col}.csv", index=False)
        _plot_conditions(cond_tables, out / "recall_por_condicao.png")
    results["conditions"] = {k: v.to_dict("records") for k, v in cond_tables.items()}

    # galerias: anotação (verde) x predição (vermelho)
    for s in ("val", "test"):
        xs = [x for x in per_img_rows if x["split"] == s]
        errs = [x for x in xs if (x["n_gt"] and not x["detected_any"]) or x["n_fp"]]
        n = int(d.get("gallery_size", 16))
        rng = np.random.default_rng(0)
        sample = [xs[k] for k in sorted(rng.choice(len(xs), size=min(n, len(xs)), replace=False))] if xs else []
        _gallery([(_draw(imread(x["path"]), x["gts"], x["preds"], thr_default), x["image_id"]) for x in sample],
                 out / f"galeria_{s}_verde=anotacao_vermelho=predicao.jpg")
        _gallery([(_draw(imread(x["path"]), x["gts"], x["preds"], thr_default),
                   f"{'FN' if x['n_gt'] and not x['detected_any'] else 'FP'} {x['image_id']}") for x in errs[:n]],
                 out / f"galeria_{s}_erros.jpg")
    # galeria só do(s) vídeo(s) de teste, quadros com pluma espaçados no tempo
    for dom in sorted({x["domain"] for x in per_img_rows if x["split"] == "test" and x["domain"].startswith("vídeo:")}):
        xs = [x for x in per_img_rows if x["split"] == "test" and x["domain"] == dom and x["n_gt"]]
        if xs:
            idx = np.linspace(0, len(xs) - 1, min(12, len(xs))).round().astype(int)
            _gallery([(_draw(imread(xs[i]["path"]), xs[i]["gts"], xs[i]["preds"], thr_default), xs[i]["image_id"]) for i in idx],
                     out / f"galeria_test_{dom.replace('vídeo:', 'video_')}.jpg")
    write_json(out / "metrics.json", results)
    log_experiment(cfg, "evaluate", run_id=run_id, data_version=info["data_version"],
                   metrics={k: results[k] for k in ("val", "test", "threshold_val_bestF1", "negatives") if k in results})
    t = results["test"]
    print(f"Teste: AP50={t['AP50']:.3f}  P/R@{thr_default}={t[f'conf_{thr_default}']['precision']:.3f}/"
          f"{t[f'conf_{thr_default}']['recall']:.3f}  -> {cfg.rel(out)}")
    return results


def _plot_conditions(tables: dict, path: Path) -> None:
    tables = {k: t for k, t in tables.items() if len(t) > 1}  # condição constante: nada a comparar
    n = len(tables)
    if not n:
        return
    ncol = min(4, n)
    nrow = -(-n // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.8 * nrow), squeeze=False)
    for ax in axes.flat[n:]:
        ax.axis("off")
    for ax, (k, t) in zip(axes.flat, tables.items()):
        ax.bar(range(len(t)), t["recall"], color="#3b6ea8")
        ax.set_xticks(range(len(t)))
        ax.set_xticklabels([str(b) for b in t["bin"]], rotation=30, ha="right", fontsize=7)
        for i, (r, nn) in enumerate(zip(t["recall"], t["n"])):
            ax.text(i, r + 0.02, f"n={nn}", ha="center", fontsize=7)
        ax.set_ylim(0, 1.1)
        ax.set_title(k.replace("tag_", ""), fontsize=9)
        ax.set_ylabel("revocação")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _domain(group: str) -> str:
    """Família de origem de um grupo (para separar métricas por fonte de dados)."""
    g = str(group)
    if g.startswith("pyro_"):
        return "Pyro-SDIS"
    if g.startswith("ext_"):
        return g
    return f"vídeo:{g}"


# ----------------------------------------------------------------------------- inferência nos vídeos
def predict_frames(cfg, run_id: str | None = None) -> Path:
    """Caixas candidatas em todos os quadros dos vídeos de análise (sequência temporal).

    Análise padrão (`<run>`): caixas do detector YOLO (cadeia operacional).
    Variante `<run>__anotacao`: caixas ANOTADAS como prompt do SAM — isola a
    segmentação, o rastreamento e a comparação com o vento dos erros do detector."""
    run_id = resolve_run(cfg, run_id)
    info = _run_info(cfg, run_id)
    d = cfg.section("detect")
    man = load_manifest(cfg)
    vids = analysis_videos(cfg)
    man = man[(man["source_type"] == "video") & (man["role"] == "plume") & man["video_id"].isin(vids)]
    man = man.sort_values(["video_id", "frame_idx"])
    split_csv = cfg.p("dataset") / info["data_version"] / "split.csv"
    smap = pd.read_csv(split_csv).set_index("image_id")["split"].to_dict() if split_csv.exists() else {}
    variant = prompt_variant(run_id)
    if variant == "anotacao":
        preds = {}
        for r in man.itertuples():
            lp = label_path(cfg, r.image_id)
            if lp.exists():  # conf = NaN: a caixa não vem de um modelo
                preds[r.image_id] = [[*b, float("nan")] for b in read_yolo_label(lp, r.width, r.height)]
    elif variant == "yolo":
        from ultralytics import YOLO
        model = YOLO(str(weights_path(cfg, run_id)))
        paths = [cfg.abs(p) for p in man["path"]]
        preds = predict_paths(model, paths, conf=float(d.get("conf", 0.25)), imgsz=run_imgsz(cfg, info),
                              iou=float(d.get("iou_nms", 0.5)))
    else:
        raise SystemExit(f"Variante de análise desconhecida: {variant} (use <run> ou <run>__anotacao)")
    rows = []
    kmax = int(d.get("max_det_per_frame", 1))
    for r in man.itertuples():
        ps = sorted(preds.get(r.image_id, []), key=lambda p: -(p[4] if p[4] == p[4] else (p[2] - p[0]) * (p[3] - p[1])))[:kmax]
        base = {"image_id": r.image_id, "video_id": r.video_id, "frame_idx": r.frame_idx, "t_video_s": r.t_video_s,
                "timestamp_utc": r.timestamp_utc, "width": r.width, "height": r.height, "path": r.path,
                "split": smap.get(r.image_id, "nao_anotado")}
        if not ps:
            rows.append({**base, "det": 0, "x1": np.nan, "y1": np.nan, "x2": np.nan, "y2": np.nan, "conf": np.nan})
        for k, p in enumerate(ps):
            rows.append({**base, "det": k + 1, "x1": p[0], "y1": p[1], "x2": p[2], "y2": p[3], "conf": p[4]})
    df = pd.DataFrame(rows)
    out = run_out(cfg, run_id, "predictions") / "frames.csv"
    df.to_csv(out, index=False)
    rate = (df.groupby("image_id")["det"].max() > 0).mean() if len(df) else math.nan
    log_experiment(cfg, "predict", run_id=run_id, prompt_source=variant, n_frames=int(df["image_id"].nunique()),
                   detection_rate=rate, conf=d.get("conf") if variant == "yolo" else None, output=cfg.rel(out))
    print(f"{df['image_id'].nunique()} quadros, detecção em {rate:.1%} -> {cfg.rel(out)}")
    return out
