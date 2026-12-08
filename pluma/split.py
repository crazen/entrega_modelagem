"""Divisão treino/validação/teste agrupada por vídeo/sequência (seção 4) e
montagem de um conjunto versionado no formato YOLO."""
from __future__ import annotations

import json
import math
import random
import shutil

import numpy as np
import pandas as pd
import yaml

from .utils import label_path, load_manifest, log_experiment, sha256_text, write_json

SPLITS = ("train", "val", "test")


def _assign_groups(groups: dict[str, int], ratios: dict, seed: int) -> dict[str, str]:
    """Distribui grupos inteiros entre os conjuntos tentando respeitar as proporções
    (por número de imagens). Nenhum grupo é dividido."""
    names = list(groups)
    random.Random(seed).shuffle(names)
    names.sort(key=lambda g: -groups[g])  # maiores primeiro, empates em ordem aleatória
    total = sum(groups.values())
    count = {s: 0 for s in SPLITS}
    out = {}
    for k, g in enumerate(names):
        # garante pelo menos um grupo em val e test quando possível
        empty = [s for s in ("test", "val") if count[s] == 0]
        if empty and len(names) - k <= len(empty):
            s = empty[0]
        else:
            s = max(SPLITS, key=lambda s: ratios[s] * total - count[s])
        out[g] = s
        count[s] += groups[g]
    return out


def _temporal_blocks(df: pd.DataFrame, ratios: dict, gap_s: float) -> pd.Series:
    """Corta uma sequência em blocos contíguos (treino | val | teste) e descarta
    quadros a menos de `gap_s` de cada fronteira."""
    df = df.sort_values("t_video_s")
    t = df["t_video_s"].to_numpy(float)
    t0, t1 = t.min(), t.max()
    c1 = t0 + (t1 - t0) * ratios["train"]
    c2 = c1 + (t1 - t0) * ratios["val"]
    lab = np.where(t < c1, "train", np.where(t < c2, "val", "test")).astype(object)
    for c in (c1, c2):
        lab[(t >= c - gap_s / 2) & (t < c + gap_s / 2)] = "excluded_gap"
    return pd.Series(lab, index=df.index)


def _zoom_crops(cfg, train: pd.DataFrame, root, za: dict) -> list[dict]:
    """Aumento de dados por ZOOM DIGITAL a partir dos originais em alta resolução
    (só treino, só sequências de vídeo com `source_file`). Simula uma câmera mais
    próxima ou com campo de visão mais estreito: a mesma pluma ocupa uma fração maior
    do quadro. Para cada quadro com pluma e cada alvo t (fração da área do recorte
    ocupada pela caixa), recorta do original uma janela com a proporção do quadro,
    contendo a caixa inteira, e reduz ao tamanho dos quadros. Para não ensinar ao
    modelo que "imagem ampliada = fumaça", gera o mesmo número de recortes, com os
    mesmos fatores de zoom, em quadros SEM pluma da mesma sequência."""
    import cv2
    from .utils import imread, imwrite
    rng = np.random.default_rng(int(za.get("seed", 42)))
    targets = [float(t) for t in za.get("targets", [0.06, 0.15, 0.35])]
    max_up = float(za.get("max_upsample", 2.0))
    min_zoom = float(za.get("min_zoom", 1.3))
    max_side = int(cfg.section("extract").get("max_side") or 1280)
    if "source_file" not in train:  # só vídeos (mp4 etc.): não há original em alta resolução por quadro
        return []
    vids = train[(train["source_type"] == "video") & train["source_file"].notna()]
    rows = []
    for g, sub in vids.groupby("group"):
        neg_pool = sub[sub["n_boxes"] == 0]
        for r in sub[sub["n_boxes"] > 0].itertuples():
            O = imread(cfg.abs(r.source_file))
            H, W = O.shape[:2]
            boxes = []
            for ln in label_path(cfg, r.image_id).read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    _, x, y, w, h = map(float, ln.split())
                    boxes.append([(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H])
            b = max(boxes, key=lambda q: (q[2] - q[0]) * (q[3] - q[1]))
            bw, bh = b[2] - b[0], b[3] - b[1]
            for k, t in enumerate(targets):
                cw = math.sqrt(bw * bh / t * W / H)
                cw = max(cw, 1.15 * bw, 1.15 * bh * W / H, max_side / max_up)
                cw = min(cw, W)
                ch = cw * H / W
                zoom = W / cw
                if zoom < min_zoom or ch > H:
                    continue
                cx = rng.uniform(max(b[2] - cw, 0), min(b[0], W - cw)) if min(b[0], W - cw) > max(b[2] - cw, 0) else max(0, min(b[0], W - cw))
                cy = rng.uniform(max(b[3] - ch, 0), min(b[1], H - ch)) if min(b[1], H - ch) > max(b[3] - ch, 0) else max(0, min(b[1], H - ch))
                x0, y0 = int(round(cx)), int(round(cy))
                x1, y1 = min(W, x0 + int(round(cw))), min(H, y0 + int(round(ch)))
                crop = O[y0:y1, x0:x1]
                s = max_side / max(crop.shape[:2])
                out = cv2.resize(crop, (round(crop.shape[1] * s), round(crop.shape[0] * s)),
                                 interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
                lab = []
                for q in boxes:
                    qx1, qy1, qx2, qy2 = max(q[0], x0), max(q[1], y0), min(q[2], x1), min(q[3], y1)
                    if qx2 > qx1 and qy2 > qy1:
                        cwp, chp = x1 - x0, y1 - y0
                        lab.append(f"0 {((qx1 + qx2) / 2 - x0) / cwp:.6f} {((qy1 + qy2) / 2 - y0) / chp:.6f} "
                                   f"{(qx2 - qx1) / cwp:.6f} {(qy2 - qy1) / chp:.6f}")
                iid = f"{r.image_id}_zoom{k}"
                imwrite(root / "images" / "train" / f"{iid}.jpg", out, 95)
                (root / "labels" / "train" / f"{iid}.txt").write_text("\n".join(lab) + "\n", encoding="utf-8")
                rows.append({"image_id": iid, "group": g, "video_id": r.video_id, "split": "train", "n_boxes": len(lab),
                             "augmented_from": r.image_id, "zoom": round(zoom, 3), "crop_xywh_orig": [x0, y0, x1 - x0, y1 - y0],
                             "target_fraction": t, "width": out.shape[1], "height": out.shape[0]})
                if not neg_pool.empty:  # recorte negativo com o mesmo zoom
                    nr = neg_pool.iloc[int(rng.integers(len(neg_pool)))]
                    N = imread(cfg.abs(nr["source_file"]))
                    Hn, Wn = N.shape[:2]
                    cwn, chn = min(Wn, int(round(Wn / zoom))), min(Hn, int(round(Hn / zoom)))
                    nx0, ny0 = int(rng.integers(0, Wn - cwn + 1)), int(rng.integers(0, Hn - chn + 1))
                    nc = N[ny0:ny0 + chn, nx0:nx0 + cwn]
                    s = max_side / max(nc.shape[:2])
                    nout = cv2.resize(nc, (round(nc.shape[1] * s), round(nc.shape[0] * s)),
                                      interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
                    nid = f"{nr['image_id']}_zoomneg_{r.image_id[-7:]}_{k}"
                    imwrite(root / "images" / "train" / f"{nid}.jpg", nout, 95)
                    (root / "labels" / "train" / f"{nid}.txt").write_text("", encoding="utf-8")
                    rows.append({"image_id": nid, "group": g, "video_id": nr["video_id"], "split": "train", "n_boxes": 0,
                                 "augmented_from": nr["image_id"], "zoom": round(zoom, 3),
                                 "crop_xywh_orig": [nx0, ny0, cwn, chn], "target_fraction": None,
                                 "width": nout.shape[1], "height": nout.shape[0]})
    return rows


def _preview(root, rows: list[dict], path) -> None:
    import cv2
    from .utils import imread, imwrite
    pos = [r for r in rows if r["n_boxes"] > 0]
    neg = [r for r in rows if r["n_boxes"] == 0]
    pick = pos[::max(1, len(pos) // 6)][:6] + neg[::max(1, len(neg) // 2)][:2]
    tiles = []
    for r in pick:
        im = imread(root / "images" / "train" / f"{r['image_id']}.jpg")
        H, W = im.shape[:2]
        for ln in (root / "labels" / "train" / f"{r['image_id']}.txt").read_text(encoding="utf-8").splitlines():
            if ln.strip():
                _, x, y, w, h = map(float, ln.split())
                cv2.rectangle(im, (int((x - w / 2) * W), int((y - h / 2) * H)), (int((x + w / 2) * W), int((y + h / 2) * H)), (0, 255, 0), 3)
        im = cv2.resize(im, (400, 266))
        cv2.putText(im, f"zoom {r['zoom']:.1f}x {'(sem pluma)' if not r['n_boxes'] else ''}", (5, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        tiles.append(im)
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    imwrite(path, np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]), 88)


def make_split(cfg) -> str:
    sp = cfg.section("split")
    ratios = sp.get("ratios", {"train": 0.7, "val": 0.15, "test": 0.15})
    seed = int(sp.get("seed", 42))
    fixed = {str(k): v for k, v in (sp.get("fixed") or {}).items()}
    man = load_manifest(cfg)
    man["labeled"] = [label_path(cfg, i).exists() for i in man["image_id"]]
    df = man[man["labeled"]].copy()
    if df.empty:
        raise SystemExit("Nenhuma imagem anotada. Use `python run.py annotate`.")
    df["n_boxes"] = [len([l for l in label_path(cfg, i).read_text(encoding="utf-8").splitlines() if l.strip()])
                     for i in df["image_id"]]
    df["split"] = None
    for g, s in fixed.items():
        if s not in SPLITS:
            raise SystemExit(f"split.fixed: '{s}' inválido para {g}")
        df.loc[df["group"] == g, "split"] = s
    unknown = set(fixed) - set(df["group"])
    if unknown:
        print(f"  [aviso] grupos em split.fixed sem imagens anotadas: {sorted(unknown)}")
    rest = df[df["split"].isna()]
    strategy = {"fixed": sorted(set(fixed) & set(df["group"]))}
    if not rest.empty:
        sizes = rest.groupby("group").size().to_dict()
        # grupos de vídeo com pluma (os negativos avulsos não contam como "sequências")
        n_seq = sum(1 for g in sizes if not str(g).startswith("neg_"))
        if n_seq >= 3:
            amap = _assign_groups(sizes, ratios, seed)
            df.loc[rest.index, "split"] = rest["group"].map(amap)
            strategy["mode"] = "grupos inteiros"
        else:
            strategy["mode"] = "blocos temporais por vídeo (poucos grupos)"
            print("  [aviso] menos de 3 sequências livres: cada vídeo será cortado em blocos temporais"
                  f" com intervalo de {sp.get('gap_seconds', 10)} s descartado entre blocos.\n"
                  "          Blocos do mesmo vídeo são menos independentes do que vídeos diferentes.")
            for g, sub in rest.groupby("group"):
                if sub["t_video_s"].notna().all() and len(sub) >= 6:
                    df.loc[sub.index, "split"] = _temporal_blocks(sub, ratios, float(sp.get("gap_seconds", 10)))
                else:
                    df.loc[sub.index, "split"] = _assign_groups({g: len(sub)}, ratios, seed)[g]
    used = df[df["split"].isin(SPLITS)]
    for s in SPLITS:
        if (used["split"] == s).sum() == 0:
            raise SystemExit(f"Conjunto '{s}' ficou vazio. Ajuste split.fixed/ratios ou anote mais dados.")
    if ((used["split"] == "test") & (used["n_boxes"] > 0)).sum() == 0:
        print("  [aviso] o conjunto de teste não tem nenhuma imagem com pluma!")

    # ---- versão dos dados = hash do conteúdo (imagens, rótulos e divisão)
    sig = "\n".join(f"{r.image_id}|{r.sha256}|{label_path(cfg, r.image_id).read_text(encoding='utf-8')}|{r.split}"
                    for r in df.sort_values("image_id").itertuples())
    za = sp.get("zoom_augment") or {}
    if za.get("enabled"):
        sig += "\nzoom_augment|" + json.dumps(za, sort_keys=True)
    version = "d" + sha256_text(sig)[:8]
    root = cfg.p("dataset") / version
    if root.exists():
        shutil.rmtree(root)
    for r in used.itertuples():
        src = cfg.abs(r.path)
        for kind, s, d in (("images", src, f"{r.image_id}{src.suffix.lower()}"),
                           ("labels", label_path(cfg, r.image_id), f"{r.image_id}.txt")):
            dst = root / kind / r.split / d
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(s, dst)
    aug_rows = []
    if za.get("enabled"):
        aug_rows = _zoom_crops(cfg, used[used["split"] == "train"], root, za)
        if aug_rows:
            _preview(root, aug_rows, root / "zoom_augment_preview.jpg")
        print(f"  zoom digital (só treino): {sum(r['n_boxes'] > 0 for r in aug_rows)} recortes com pluma + "
              f"{sum(r['n_boxes'] == 0 for r in aug_rows)} sem pluma")
    data_yaml = {"path": root.as_posix(), "train": "images/train", "val": "images/val", "test": "images/test",
                 "names": {0: cfg["project"]["class_name"]}}
    (root / "data.yaml").write_text(yaml.safe_dump(data_yaml, allow_unicode=True, sort_keys=False), encoding="utf-8")
    pd.concat([df.drop(columns=["labeled"]), pd.DataFrame(aug_rows)], ignore_index=True).to_csv(root / "split.csv", index=False)
    summary = (df.groupby(["split", "group"]).agg(n_images=("image_id", "size"), n_with_plume=("n_boxes", lambda x: int((x > 0).sum())))
               .reset_index())
    summary.to_csv(root / "split_summary.csv", index=False)
    info = {"version": version, "strategy": strategy, "ratios": ratios, "seed": seed,
            "counts": used["split"].value_counts().to_dict(),
            "with_plume": used[used["n_boxes"] > 0]["split"].value_counts().to_dict(),
            "excluded_gap": int((df["split"] == "excluded_gap").sum()),
            "groups_per_split": used.groupby("split")["group"].unique().apply(list).to_dict()}
    if za.get("enabled"):
        info["zoom_augment"] = {**za, "n_with_plume": sum(r["n_boxes"] > 0 for r in aug_rows),
                                "n_without_plume": sum(r["n_boxes"] == 0 for r in aug_rows),
                                "zoom_range": [min((r["zoom"] for r in aug_rows), default=None),
                                               max((r["zoom"] for r in aug_rows), default=None)],
                                "train_total_with_augmentation": int((used["split"] == "train").sum()) + len(aug_rows)}
    write_json(root / "split_info.json", info)
    (cfg.p("dataset") / "latest.txt").write_text(version, encoding="utf-8")
    log_experiment(cfg, "split", data_version=version, **{k: info[k] for k in ("strategy", "counts", "with_plume", "excluded_gap")})
    print(summary.to_string(index=False))
    print(f"Conjunto de dados {version} -> {cfg.rel(root)}  {info['counts']}")
    return version
