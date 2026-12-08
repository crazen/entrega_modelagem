"""Modo demonstração: gera vídeos SINTÉTICOS de pluma (com rótulos exatos) em
`demo_workspace/` e roda o pipeline inteiro. Serve apenas para verificar que o
código funciona de ponta a ponta antes de usar os dados reais — os números
obtidos aqui não têm valor científico (o vento sintético não tem relação com o
ERA5 do local fictício)."""
from __future__ import annotations

import math
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

from .utils import cv_path, write_yolo_label

W, H, FPS, DUR = 640, 360, 10, 24

SCENES = [  # (id, papel, céu topo, céu base, cor fumaça, vento px/quadro, iluminação)
    ("synth01", "plume", (235, 170, 90), (250, 225, 190), (235, 235, 235), 1.4, "sol direto"),
    ("synth02", "plume", (170, 165, 160), (215, 210, 205), (110, 110, 115), -1.0, "nublado"),
    ("synth03", "plume", (150, 110, 160), (120, 170, 250), (200, 200, 205), 0.8, "entardecer"),
    ("synth04", "plume", (225, 160, 80), (245, 215, 175), (215, 215, 220), 1.8, "sol direto"),
    ("synth05", "plume", (180, 175, 170), (225, 220, 215), (90, 90, 95), -1.6, "nublado"),
    ("neg01", "negative", (230, 165, 85), (250, 220, 185), None, 0.0, "sol direto"),
    ("neg02", "negative", (175, 170, 165), (220, 215, 210), None, 0.0, "nublado"),
]


def _sky(top, bottom, rng):
    t = np.linspace(0, 1, H)[:, None, None]
    sky = (np.array(top)[None, None] * (1 - t) + np.array(bottom)[None, None] * t) * np.ones((1, W, 1))
    sky = sky.astype(np.float32)
    # prédios
    x = 0
    while x < W:
        bw, bh = rng.integers(30, 90), rng.integers(30, 110)
        c = float(rng.integers(40, 90))
        sky[H - bh:, x:x + bw] = (c, c, c + 5)
        for wy in range(H - bh + 8, H - 6, 14):
            for wx in range(x + 5, x + bw - 6, 12):
                if rng.random() < 0.4:
                    sky[wy:wy + 5, wx:wx + 5] = (c + 60, c + 70, c + 80)
        x += bw + int(rng.integers(0, 20))
    return sky


def _clouds(rng, n=5):
    out = []
    for _ in range(n):
        out.append({"x": rng.uniform(0, W), "y": rng.uniform(20, H * 0.45), "rx": rng.uniform(40, 110),
                    "ry": rng.uniform(12, 30), "a": rng.uniform(0.35, 0.8), "vx": rng.uniform(-0.3, 0.3)})
    return out


def _render_clouds(img, clouds, t, noise):
    dens = np.zeros((H, W), np.float32)
    for c in clouds:
        cx = (c["x"] + c["vx"] * t) % (W + 200) - 100
        cv2.ellipse(dens, (int(cx), int(c["y"])), (int(c["rx"]), int(c["ry"])), 0, 0, 360, c["a"], -1)
    dens = cv2.GaussianBlur(dens, (0, 0), 14) * noise
    op = np.clip(dens, 0, 0.85)[..., None]
    return img * (1 - op) + np.array([248, 248, 250], np.float32) * op


def make_video(path: Path, scene, seed: int) -> dict:
    vid, role, top, bottom, smoke, wind, _ = scene
    rng = np.random.default_rng(seed)
    bg = _sky(top, bottom, rng)
    clouds = _clouds(rng, 6 if role == "negative" else 4)
    sx, sy = int(rng.uniform(0.3, 0.6) * W), int(H - rng.uniform(60, 110))
    cv2.rectangle(bg, (sx - 6, sy), (sx + 6, H), (60, 60, 70), -1)  # chaminé
    path.parent.mkdir(parents=True, exist_ok=True)
    wr = cv2.VideoWriter(cv_path(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    puffs: list = []
    gts = {}
    for f in range(FPS * DUR):
        t = f / FPS
        noise = cv2.resize(rng.uniform(0.6, 1.3, (H // 16, W // 16)).astype(np.float32), (W, H))
        img = _render_clouds(bg.copy(), clouds, f, noise)
        box = None
        if smoke is not None:
            wx = wind * (1 + 0.5 * math.sin(2 * math.pi * t / 12))  # vento varia lentamente
            for _ in range(3):
                puffs.append([sx + rng.normal(0, 2), sy, 5.0, 0.9, rng.normal(0, 0.3)])
            dens = np.zeros((H, W), np.float32)
            alive = []
            for p in puffs:
                p[0] += wx + p[4]
                p[1] -= 1.6 * math.exp(-(sy - p[1]) / 220) + 0.2
                p[2] += 0.35
                p[3] *= 0.985
                if p[3] > 0.06 and -50 < p[0] < W + 50 and p[1] > -50:
                    alive.append(p)
                    cv2.circle(dens, (int(p[0]), int(p[1])), int(p[2]), p[3] * 0.5, -1)
            puffs = alive
            dens = cv2.GaussianBlur(dens, (0, 0), 6)
            op = (1 - np.exp(-2.2 * dens * noise)).astype(np.float32)
            img = img * (1 - op[..., None]) + np.array(smoke, np.float32) * op[..., None]
            ys, xs = np.nonzero(op > 0.12)
            if len(xs) > 30:
                box = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
        frame = np.clip(img + rng.normal(0, 2.5, img.shape), 0, 255).astype(np.uint8)
        wr.write(frame)
        gts[f] = box
    wr.release()
    return gts


def setup_demo(project_root: Path) -> Path:
    ws = project_root / "demo_workspace"
    if ws.exists():
        shutil.rmtree(ws)
    base = yaml.safe_load((project_root / "config" / "config.yaml").read_text(encoding="utf-8"))
    base["root"] = "."
    base["split"]["fixed"] = {"synth01": "train", "synth02": "train", "synth04": "train", "neg01": "train",
                              "synth03": "val", "synth05": "test", "neg02": "test"}
    base["yolo"].update(epochs=12, imgsz=320, batch=8, workers=0, patience=50)
    base["superres"].update(max_images=8)
    base["sam"]["overlay_every"] = 4
    (ws / "data" / "metadata").mkdir(parents=True)
    (ws / "config.yaml").write_text(yaml.safe_dump(base, allow_unicode=True, sort_keys=False), encoding="utf-8")
    videos, all_gts = [], {}
    for k, sc in enumerate(SCENES):
        vid = sc[0]
        print(f"  gerando vídeo sintético {vid}")
        all_gts[vid] = make_video(ws / "data" / "raw" / "videos" / f"{vid}.mp4", sc, seed=k)
        az = 0 if sc[5] >= 0 else 180  # local fictício
        videos.append({
            "id": vid, "file": f"data/raw/videos/{vid}.mp4", "role": sc[1], "source": "SINTÉTICO (pluma.demo)",
            "camera": "câmera virtual 640x360", "resolution": f"{W}x{H}",
            "capture_conditions": {"illumination": sc[6], "background": "céu e prédios",
                                   "plume_color": "escura" if sc[4] and sc[4][0] < 150 else "clara"},
            "start_time_local": f"2024-07-15 {10 + k:02d}:00:00", "timezone": "America/Sao_Paulo",
            "time_uncertainty_s": 5, "camera_lat": -22.90, "camera_lon": -43.20, "location_uncertainty_m": 10,
            "target_lat": None, "target_lon": None, "camera_azimuth_deg": az, "azimuth_uncertainty_deg": 15,
            "hfov_deg": 65, "distance_m_estimate": 800, "distance_uncertainty_m": 200, "rotate": 0})
    (ws / "data" / "metadata" / "videos.yaml").write_text(
        yaml.safe_dump({"videos": videos}, allow_unicode=True, sort_keys=False), encoding="utf-8")
    np.save(ws / "gts.npy", all_gts, allow_pickle=True)
    return ws / "config.yaml"


def write_demo_labels(cfg) -> None:
    """Rótulos exatos do gerador para os quadros extraídos (substitui a anotação manual)."""
    import pandas as pd
    gts = np.load(cfg.root / "gts.npy", allow_pickle=True).item()
    man = pd.read_csv(cfg.p("interim") / "manifest_videos.csv", dtype={"video_id": str})
    for r in man.itertuples():
        g = gts.get(r.video_id, {}).get(int(r.frame_idx))
        sx, sy = r.width / W, r.height / H
        boxes = [[g[0] * sx, g[1] * sy, g[2] * sx, g[3] * sy]] if g else []
        write_yolo_label(cfg.p("labels") / f"{r.image_id}.txt", boxes, r.width, r.height)
