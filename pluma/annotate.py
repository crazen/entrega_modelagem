"""Ferramenta de anotação de caixas (formato YOLO) em OpenCV e pré-anotação
com um modelo já treinado (aprendizado ativo).

Teclas:
  arrastar (botão esq.)  desenha caixa        clique dir. na caixa  apaga caixa
  d / espaço / enter     salva e avança        a                     salva e volta
  e                      quadro SEM pluma      c                     copia caixas do último quadro salvo
  u                      desfaz última caixa   r                     limpa caixas
  s                      pula sem salvar       h                     mostra/oculta ajuda
  q / Esc                salva e sai
Caixas amarelas = sugestões (pré-anotação); viram verdes ao salvar.
"""
from __future__ import annotations

from pathlib import Path

import cv2
from tqdm import tqdm

from .utils import imread, label_path, load_manifest, read_yolo_label, write_yolo_label

WIN = "Anotacao de pluma"
HELP = ["arrastar: nova caixa | dir.: apaga caixa", "d/espaco: salvar+prox | a: salvar+ant",
        "e: sem pluma | c: copiar anterior | u: desfazer", "r: limpar | s: pular | h: ajuda | q: sair"]


def _pre_dir(cfg) -> Path:
    return cfg.p("labels").parent / "labels_pre"


class _State:
    def __init__(self):
        self.boxes: list[list[float]] = []
        self.suggested = False
        self.drag_start = None
        self.drag_now = None
        self.dirty = False


def annotate(cfg, video: str | None = None, step: int = 1, only_missing: bool = False,
             include_external: bool = False) -> None:
    df = load_manifest(cfg)
    if not include_external:
        df = df[df["source_type"] != "external"]
    if video:
        df = df[df["video_id"] == video]
    df = df.assign(_v=df["video_id"].fillna("")).sort_values(["group", "_v", "frame_idx", "image_id"], na_position="last")
    df = df[df.groupby(["group", "_v"]).cumcount() % max(1, step) == 0].drop(columns="_v")
    if only_missing:
        df = df[[not label_path(cfg, i).exists() for i in df["image_id"]]]
    items = df.to_dict("records")
    if not items:
        print("Nada a anotar com esses filtros.")
        return
    print(__doc__)
    st = _State()
    show_help = True
    last_saved: list = []
    i = 0
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)

    def load(k):
        it = items[k]
        img = imread(cfg.abs(it["path"]))
        h, w = img.shape[:2]
        st.boxes = read_yolo_label(label_path(cfg, it["image_id"]), w, h)
        st.suggested = False
        if not label_path(cfg, it["image_id"]).exists():
            pre = _pre_dir(cfg) / f"{it['image_id']}.txt"
            st.boxes = read_yolo_label(pre, w, h)
            st.suggested = bool(st.boxes)
        st.dirty = False
        scale = min(1400 / w, 850 / h, 1.0)
        cv2.resizeWindow(WIN, int(w * scale), int(h * scale))
        return img, scale

    img, scale = load(i)

    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN:
            st.drag_start = st.drag_now = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and st.drag_start:
            st.drag_now = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and st.drag_start:
            (x0, y0), (x1, y1) = st.drag_start, (x, y)
            if abs(x1 - x0) > 3 and abs(y1 - y0) > 3:
                st.boxes.append([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)])
                st.dirty = True
            st.drag_start = st.drag_now = None
        elif event == cv2.EVENT_RBUTTONDOWN:
            for j in range(len(st.boxes) - 1, -1, -1):
                b = st.boxes[j]
                if b[0] <= x <= b[2] and b[1] <= y <= b[3]:
                    st.boxes.pop(j)
                    st.dirty = True
                    break

    cv2.setMouseCallback(WIN, on_mouse)

    def save():
        nonlocal last_saved
        it = items[i]
        write_yolo_label(label_path(cfg, it["image_id"]), st.boxes, img.shape[1], img.shape[0])
        last_saved = [b[:] for b in st.boxes]
        st.dirty = st.suggested = False

    while True:
        vis = img.copy()
        color = (0, 220, 255) if st.suggested else (0, 200, 0)
        for b in st.boxes:
            cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), color, 2)
        if st.drag_start and st.drag_now:
            cv2.rectangle(vis, st.drag_start, st.drag_now, (0, 0, 255), 1)
        it = items[i]
        exists = label_path(cfg, it["image_id"]).exists()
        status = f"[{i + 1}/{len(items)}] {it['image_id']}  caixas={len(st.boxes)}  " \
                 f"{'ANOTADO' if exists else 'sem rotulo'}{'  (sugestao)' if st.suggested else ''}"
        lines = [status] + (HELP if show_help else [])
        for k, t in enumerate(lines):
            y = 22 + 20 * k
            cv2.putText(vis, t, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(vis, t, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(WIN, vis)
        key = cv2.waitKey(20) & 0xFF
        if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == 255:
            continue
        ch = chr(key).lower() if key < 128 else ""
        if ch in ("d", " ") or key == 13:
            save()
            if i + 1 < len(items):
                i += 1
                img, scale = load(i)
            else:
                print("Fim da lista.")
        elif ch == "a":
            save()
            if i > 0:
                i -= 1
                img, scale = load(i)
        elif ch == "e":
            st.boxes = []
            save()
            if i + 1 < len(items):
                i += 1
                img, scale = load(i)
        elif ch == "c":
            st.boxes = [b[:] for b in last_saved]
            st.dirty = True
        elif ch == "u" and st.boxes:
            st.boxes.pop()
            st.dirty = True
        elif ch == "r":
            st.boxes = []
            st.dirty = True
        elif ch == "s":
            if i + 1 < len(items):
                i += 1
                img, scale = load(i)
        elif ch == "h":
            show_help = not show_help
        elif ch == "q" or key == 27:
            if st.dirty:
                save()
            break
    cv2.destroyAllWindows()
    n = sum(label_path(cfg, it["image_id"]).exists() for it in items)
    print(f"Anotados: {n}/{len(items)} quadros desta seleção.")


def preannotate(cfg, weights: str, conf: float = 0.25, video: str | None = None, imgsz: int | None = None) -> None:
    """Gera sugestões (labels_pre/) para quadros ainda não anotados usando um modelo
    (treinado numa primeira rodada ou o assistente Pyronear baixado com `fetch`).
    As sugestões só viram rótulo após revisão humana em `annotate`."""
    from ultralytics import YOLO
    df = load_manifest(cfg)
    df = df[df["source_type"] == "video"]
    if video:
        df = df[df["video_id"] == video]
    todo = [r for r in df.to_dict("records") if not label_path(cfg, r["image_id"]).exists()]
    model = YOLO(weights)
    out = _pre_dir(cfg)
    for r in tqdm(todo, desc="pré-anotando", unit="img"):
        kw = {"imgsz": imgsz} if imgsz else {}
        res = model.predict(str(cfg.abs(r["path"])), conf=conf, verbose=False, **kw)[0]
        boxes = res.boxes.xyxy.cpu().numpy().tolist() if res.boxes is not None else []
        boxes = _merge_overlapping(boxes)
        write_yolo_label(out / f"{r['image_id']}.txt", boxes, r["width"], r["height"])
    print(f"Sugestões geradas para {len(todo)} quadros em {cfg.rel(out)}. Revise com `python run.py annotate`.")


def _merge_overlapping(boxes: list) -> list:
    """Une sugestões que se sobrepõem (o assistente costuma devolver caixas aninhadas
    em partes da mesma coluna de fumaça) em uma caixa envolvente."""
    boxes = [list(b) for b in boxes]
    merged = True
    while merged and len(boxes) > 1:
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]:
                    boxes[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    boxes.pop(j)
                    merged = True
                    break
            if merged:
                break
    return boxes
