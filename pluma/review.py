"""Revisão manual das máscaras do SAM (seção 7: "a máscara automática é uma
proposta a revisar").

Teclas / mouse:
  clique esquerdo   ponto POSITIVO (é pluma)     clique direito   ponto NEGATIVO (não é pluma)
  r                 refaz a máscara com caixa + pontos
  a                 ACEITA a máscara atual        x                REJEITA (máscara inútil)
  d                 próximo sem decidir           b                volta
  c                 limpa os pontos               m                mostra/oculta máscara
  q / Esc           sai (as decisões já ficam salvas)
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from .metrics import mask_iou
from .segment import SamSegmenter, expand_box, overlay, postprocess
from .utils import imread, imwrite, log_experiment, resolve_run, run_out, utc_now_iso

WIN = "Revisao de mascaras"


def review(cfg, run_id: str | None = None, step: int = 1, only_pending: bool = True, only_qc_fail: bool = False) -> None:
    run_id = resolve_run(cfg, run_id)
    sc = cfg.section("sam")
    out = run_out(cfg, run_id, "segmentation")
    segs = pd.read_csv(out / "segments.csv", dtype={"video_id": str})
    rpath = out / "review.csv"
    rev = pd.read_csv(rpath) if rpath.exists() else pd.DataFrame(
        columns=["seg_id", "status", "n_pos", "n_neg", "iou_auto_vs_final", "mask_path_final", "time_utc"])
    done = set(rev["seg_id"])
    items = segs.iloc[::max(1, step)]
    if only_qc_fail:
        items = items[~items["qc_pass"].astype(bool)]
    if only_pending:
        items = items[~items["seg_id"].isin(done)]
    items = items.to_dict("records")
    if not items:
        print("Nenhuma máscara pendente de revisão.")
        return
    print(__doc__)
    seg = SamSegmenter(sc.get("model", "sam2.1_t.pt"), device=str(cfg.section("yolo").get("device", "cpu")))
    pp = sc.get("postprocess") or {}
    i = 0
    pts, labs = [], []
    show_mask = True
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)

    def load(k):
        """Imagem, máscara automática (referência da IoU) e máscara ATUAL: a revisada, se já existir
        (assim, reabrir com --all não troca uma máscara refeita pela automática sem que se perceba)."""
        nonlocal cur_path
        it = items[k]
        img = imread(cfg.abs(it["path"]))
        m = imread(cfg.abs(it["mask_path"]), cv2.IMREAD_GRAYSCALE) > 0 if isinstance(it["mask_path"], str) else np.zeros(img.shape[:2], bool)
        prev = rev[(rev["seg_id"] == it["seg_id"]) & (rev["status"] == "revised")]
        cur_path = it["mask_path"]
        c = m.copy()
        if len(prev) and isinstance(prev["mask_path_final"].iloc[-1], str) and cfg.abs(prev["mask_path_final"].iloc[-1]).exists():
            cur_path = prev["mask_path_final"].iloc[-1]
            c = imread(cfg.abs(cur_path), cv2.IMREAD_GRAYSCALE) > 0
        h, w = img.shape[:2]
        s = min(1400 / w, 850 / h, 1.0)
        cv2.resizeWindow(WIN, int(w * s), int(h * s))
        return img, m, c

    cur_path = None
    img, auto, cur = load(i)

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            pts.append((x, y)); labs.append(1)
        elif ev == cv2.EVENT_RBUTTONDOWN:
            pts.append((x, y)); labs.append(0)

    cv2.setMouseCallback(WIN, on_mouse)

    def decide(status):
        nonlocal rev
        it = items[i]
        mp = None
        if status == "accepted":
            if pts:
                mp = out / "masks_reviewed" / f"{it['seg_id']}.png"
                imwrite(mp, cur.astype(np.uint8) * 255)
                status = "revised"
            mp = cfg.rel(mp) if mp else cur_path  # a máscara exibida (revisada antes, se for o caso)
            if mp != it["mask_path"]:
                status = "revised"
        row = {"seg_id": it["seg_id"], "status": status, "n_pos": labs.count(1), "n_neg": labs.count(0),
               "iou_auto_vs_final": mask_iou(auto, cur) if status != "rejected" else np.nan,
               "mask_path_final": mp, "time_utc": utc_now_iso(), "reviewer": "autor (janela interativa)", "note": ""}
        rev = pd.concat([rev[rev["seg_id"] != it["seg_id"]], pd.DataFrame([row])], ignore_index=True)
        rev.to_csv(rpath, index=False)

    while True:
        it = items[i]
        box = [it["box_x1"], it["box_y1"], it["box_x2"], it["box_y2"]]
        txt = f"[{i + 1}/{len(items)}] {it['seg_id']} estab={it.get('stability', float('nan')):.2f} " \
              f"QC={'ok' if it['qc_pass'] else 'X'} pts+={labs.count(1)} pts-={labs.count(0)}"
        cv2.imshow(WIN, overlay(img, cur if show_mask else None, box, points=pts, labels=labs, text=txt))
        key = cv2.waitKey(20) & 0xFF
        if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == 255:
            continue
        ch = chr(key).lower() if key < 128 else ""
        nxt = False
        if ch == "r":
            h, w = img.shape[:2]
            seg.set_image(img, it["image_id"])
            b = expand_box(box, float(sc.get("box_margin", 0.03)), w, h)
            m, _ = seg(box=b, points=pts or None, labels=labs or None)
            if m is not None:
                cur = postprocess(m, b, pp)
        elif ch == "a":
            decide("accepted"); nxt = True
        elif ch == "x":
            decide("rejected"); nxt = True
        elif ch == "d":
            nxt = True
        elif ch == "b" and i > 0:
            i -= 1; pts, labs = [], []; img, auto, cur = load(i)
        elif ch == "c":
            pts, labs = [], []; cur = auto.copy(); cur_path = items[i]["mask_path"]
        elif ch == "m":
            show_mask = not show_mask
        elif ch == "q" or key == 27:
            break
        if nxt:
            if i + 1 >= len(items):
                print("Fim da lista.")
                break
            i += 1; pts, labs = [], []; img, auto, cur = load(i)
    cv2.destroyAllWindows()
    log_experiment(cfg, "review", run_id=run_id, n_reviewed=len(rev), status=rev["status"].value_counts().to_dict())
    print(f"Revisões salvas em {cfg.rel(rpath)}: {rev['status'].value_counts().to_dict()}")


def drop_white(img: np.ndarray, mask: np.ndarray, pos, opt) -> np.ndarray:
    """Remove da máscara os pixels de nuvem branca (ver `excluir_branco` em review_from_file)."""
    vmin, smax, grow = (225, 50, 5) if opt is True else (int(v) for v in opt)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    white = ((hsv[..., 2] >= vmin) & (hsv[..., 1] <= smax)).astype(np.uint8)
    if grow > 0:
        white = cv2.dilate(white, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
    m = (mask & (white == 0)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    _, lab = cv2.connectedComponents(m, connectivity=8)
    h, w = m.shape
    keep = {int(lab[int(y), int(x)]) for x, y in pos if 0 <= int(y) < h and 0 <= int(x) < w} - {0}
    return np.isin(lab, list(keep)) if keep else m.astype(bool)


def review_from_file(cfg, run_id: str | None, decisions_path: str) -> None:
    """Aplica decisões de revisão escritas num arquivo YAML (sem janela), para que a
    revisão fique registrada e possa ser refeita. Formato:

        revisor: "nome de quem revisou"
        criterio: "texto livre"
        decisoes:
          - seg_id: valley_sm_e_f000045_d1
            status: accepted            # accepted | rejected | revised
            nota: "texto livre"
          - seg_id: valley_pi_w_f000050_d1
            status: revised
            pos: [[640, 300]]           # pontos positivos (px da imagem)
            neg: [[900, 120]]           # pontos negativos (ex.: cúmulo vizinho)
            excluir_branco: [225, 50, 5] # opcional: tira da máscara o cúmulo branco grudado (V, S, folga em px)

    `revised` refaz a máscara com caixa + pontos (mesmo SAM e pós-processamento).
    `excluir_branco` é para quando o SAM insiste em juntar um cúmulo branco à pluma cinza: remove os
    pixels com brilho V >= v e saturação S <= s (HSV do OpenCV), dilatados de `folga` px, e mantém os
    componentes que contêm os pontos positivos. Não usar quando o topo branco é pirocúmulo da própria pluma."""
    import yaml
    run_id = resolve_run(cfg, run_id)
    sc = cfg.section("sam")
    pp = sc.get("postprocess") or {}
    out = run_out(cfg, run_id, "segmentation")
    segs = pd.read_csv(out / "segments.csv", dtype={"video_id": str}).set_index("seg_id")
    spec = yaml.safe_load(open(decisions_path, encoding="utf-8")) or {}
    reviewer = spec.get("revisor", "não informado")
    rpath = out / "review.csv"
    rev = pd.read_csv(rpath) if rpath.exists() else pd.DataFrame()
    seg = None
    rows = []
    for d in spec.get("decisoes", []):
        sid, status = d["seg_id"], d["status"]
        if sid not in segs.index:
            print(f"  [aviso] {sid} não está em segments.csv — ignorado")
            continue
        it = segs.loc[sid]
        img = imread(cfg.abs(it["path"]))
        h, w = img.shape[:2]
        auto = (imread(cfg.abs(it["mask_path"]), cv2.IMREAD_GRAYSCALE) > 0 if isinstance(it["mask_path"], str)
                else np.zeros((h, w), bool))
        cur, mp = auto, (it["mask_path"] if isinstance(it["mask_path"], str) else None)
        pos, neg = d.get("pos") or [], d.get("neg") or []
        if status == "revised":
            if seg is None:
                seg = SamSegmenter(sc.get("model", "sam2.1_t.pt"), device=str(cfg.section("yolo").get("device", "cpu")))
            box = [it["box_x1"], it["box_y1"], it["box_x2"], it["box_y2"]]
            b = expand_box(box, float(sc.get("box_margin", 0.03)), w, h)
            seg.set_image(img, sid)
            m, _ = seg(box=b, points=[*pos, *neg] or None, labels=[1] * len(pos) + [0] * len(neg) or None)
            if m is not None:
                if len(pos) > 1:
                    # o revisor indicou partes da pluma: mantém os componentes que contêm os pontos positivos
                    # (com keep_largest, uma coluna separada da fumaça rala seria descartada)
                    cur = postprocess(m, b, {**pp, "keep_largest": False})
                    n, lab = cv2.connectedComponents(cur.astype(np.uint8), connectivity=8)
                    keep = {int(lab[int(y), int(x)]) for x, y in pos if 0 <= int(y) < h and 0 <= int(x) < w} - {0}
                    if keep:
                        cur = np.isin(lab, list(keep))
                else:
                    cur = postprocess(m, b, pp)
            if d.get("excluir_branco"):
                cur = drop_white(img, cur, pos, d["excluir_branco"])
            p = out / "masks_reviewed" / f"{sid}.png"
            imwrite(p, cur.astype(np.uint8) * 255)
            mp = cfg.rel(p)
            imwrite(out / "review_overlays" / f"{sid}.jpg",
                    np.hstack([overlay(img, auto, box, text="automatica"),
                               overlay(img, cur, box, points=[*pos, *neg], labels=[1] * len(pos) + [0] * len(neg),
                                       text="revisada")]), 88)
        rows.append({"seg_id": sid, "status": status, "n_pos": len(pos), "n_neg": len(neg),
                     "iou_auto_vs_final": mask_iou(auto, cur) if status != "rejected" else np.nan,
                     "mask_path_final": mp if status != "rejected" else None, "time_utc": utc_now_iso(),
                     "reviewer": reviewer, "note": d.get("nota", "")})
    new = pd.DataFrame(rows)
    if not rev.empty:
        rev = rev[~rev["seg_id"].isin(new["seg_id"])]
    rev = pd.concat([rev, new], ignore_index=True)
    rev.to_csv(rpath, index=False)
    log_experiment(cfg, "review", run_id=run_id, mode="arquivo de decisões", decisions=decisions_path,
                   reviewer=reviewer, n_reviewed=len(new), status=new["status"].value_counts().to_dict() if len(new) else {})
    print(f"{len(new)} decisões aplicadas ({new['status'].value_counts().to_dict() if len(new) else {}}) -> {cfg.rel(rpath)}")
