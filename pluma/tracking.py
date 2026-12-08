"""Análise temporal e deslocamento aparente (seções 2.Q3 e 8).

Associação entre quadros consecutivos: custo = (1 − IoU das caixas) + distância
normalizada entre centroides, resolvido com o algoritmo húngaro e com portões
(gate) de IoU/distância. Observações separadas por mais que o intervalo máximo
NÃO são ligadas: o intervalo é registrado como lacuna e Δc não é calculado
através dele. Intervalo máximo por vídeo = max(`max_gap_s`, `max_gap_steps` ×
passo mediano entre quadros) — 2 fps num vídeo de celular, 60 s no FIgLib.

Δc_t = c_{t+1} − c_t está em PIXELS (u para a direita, v para baixo na imagem).
Não é velocidade física nem trajetória prevista.
"""
from __future__ import annotations

import math

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .metrics import box_iou, mask_iou
from .utils import imread, imwrite, label_path, log_experiment, resolve_run, run_out, write_json


def _associate(obs: pd.DataFrame, tr: dict, diag: float, max_gap: float) -> pd.Series:
    g_iou, g_dist = float(tr.get("gate_iou", 0.05)), float(tr.get("gate_dist", 0.25))
    tracks: list[dict] = []
    ids = pd.Series(-1, index=obs.index)
    for t, grp in obs.groupby("t_video_s", sort=True):
        active = [k for k, T in enumerate(tracks) if t - T["t"] <= max_gap]
        idx = list(grp.index)
        if active and idx:
            C = np.full((len(idx), len(active)), 1e6)
            for a, i in enumerate(idx):
                bi = obs.loc[i, ["bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]].to_numpy(float)
                ci = obs.loc[i, ["centroid_u", "centroid_v"]].to_numpy(float)
                for b, k in enumerate(active):
                    iou = box_iou(bi, tracks[k]["box"])
                    dist = np.hypot(*(ci - tracks[k]["c"])) / diag
                    if iou >= g_iou or dist <= g_dist:
                        C[a, b] = (1 - iou) + dist
            ra, cb = linear_sum_assignment(C)
            matched = set()
            for a, b in zip(ra, cb):
                if C[a, b] < 1e6:
                    k = active[b]
                    i = idx[a]
                    ids[i] = k
                    matched.add(i)
                    tracks[k].update(t=t, box=obs.loc[i, ["bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]].to_numpy(float),
                                     c=obs.loc[i, ["centroid_u", "centroid_v"]].to_numpy(float))
            idx = [i for i in idx if i not in matched]
        for i in idx:
            tracks.append({"t": t, "box": obs.loc[i, ["bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]].to_numpy(float),
                           "c": obs.loc[i, ["centroid_u", "centroid_v"]].to_numpy(float)})
            ids[i] = len(tracks) - 1
    return ids


def _gaps(all_t: np.ndarray, obs_t: set, max_gap: float, reasons: dict) -> list[dict]:
    """Intervalos sem observação válida da pluma principal.
    first/last_missing_s: quadros sem observação; interval_s: tempo entre as observações
    que cercam a lacuna (é ele que decide se Δc pode ser calculado)."""
    gaps, cur, prev = [], None, None
    for t in all_t:
        if t in obs_t:
            if cur is not None:
                cur.update(next_obs_s=t, interval_s=t - cur["prev_obs_s"] if cur["prev_obs_s"] is not None else None)
                cur["edge"] = cur["prev_obs_s"] is None  # antes da 1ª observação
                cur["long_gap"] = cur["interval_s"] is not None and cur["interval_s"] > max_gap
                gaps.append(cur)
                cur = None
            prev = t
        else:
            if cur is None:
                cur = {"first_missing_s": t, "prev_obs_s": prev, "n_frames": 0, "reasons": set()}
            cur["last_missing_s"] = t
            cur["n_frames"] += 1
            cur["reasons"].add(reasons.get(t, "sem detecção"))
    if cur is not None:
        cur.update(next_obs_s=None, interval_s=None, long_gap=False, edge=True)  # após a última observação
        gaps.append(cur)
    for g in gaps:
        g["reasons"] = ",".join(sorted(g["reasons"]))
    return gaps


def track(cfg, run_id: str | None = None) -> dict:
    run_id = resolve_run(cfg, run_id)
    tr = cfg.section("tracking")
    win = int(tr.get("smooth_window", 5))
    base = cfg.p("outputs") / run_id
    feats = pd.read_csv(base / "features" / "features.csv", dtype={"video_id": str})
    frames = pd.read_csv(base / "predictions" / "frames.csv", dtype={"video_id": str})
    out = run_out(cfg, run_id, "tracking")
    summary, all_series, all_gaps = {}, [], []
    for vid, fr in frames.groupby("video_id"):
        fr = fr.drop_duplicates("image_id").sort_values("t_video_s")
        W, H = int(fr["width"].iloc[0]), int(fr["height"].iloc[0])
        step = float(np.median(np.diff(fr["t_video_s"].to_numpy(float)))) if len(fr) > 1 else 0.0
        max_gap = max(float(tr.get("max_gap_s", 3.0)), float(tr.get("max_gap_steps", 0)) * step)
        f = feats[(feats["video_id"] == vid)].copy()
        reasons = {}
        for r in f.itertuples():
            if not r.validated:
                reasons[r.t_video_s] = "máscara rejeitada" if r.review_status == "rejected" else "máscara não validada"
        obs = f[f["validated"] & f["area_px"].notna()].copy()
        if obs.empty:
            print(f"  {vid}: nenhuma observação validada.")
            continue
        obs["track_id"] = _associate(obs, tr, math.hypot(W, H), max_gap)
        main = obs["track_id"].value_counts().idxmax()
        obs["main_track"] = obs["track_id"] == main
        m = obs[obs["main_track"]].sort_values("t_video_s").drop_duplicates("t_video_s").copy()
        # segmentos contínuos (dt <= max_gap)
        m["segment"] = (m["t_video_s"].diff() > max_gap).cumsum()
        for c in ("centroid_u", "centroid_v", "area_px", "tilt_from_vertical_deg", "lean_du_px"):
            m[f"{c}_smooth"] = m.groupby("segment")[c].transform(lambda s: s.rolling(win, center=True, min_periods=1).median())
        g = m.groupby("segment")
        m["dt_s"] = g["t_video_s"].diff()
        for suf in ("", "_smooth"):
            m[f"du_px{suf}"] = g[f"centroid_u{suf}"].diff()
            m[f"dv_px{suf}"] = g[f"centroid_v{suf}"].diff()
        m["speed_px_s_smooth"] = np.hypot(m["du_px_smooth"], m["dv_px_smooth"]) / m["dt_s"]
        # direção do deslocamento na imagem: 0° = direita, 90° = para CIMA
        m["direction_img_deg"] = np.degrees(np.arctan2(-m["dv_px_smooth"], m["du_px_smooth"]))
        m["darea_rel"] = g["area_px"].pct_change()
        # consistência temporal da forma: IoU entre máscaras consecutivas
        ious, prev = [], None
        for r in m.itertuples():
            cur = imread(cfg.abs(r.mask_path), cv2.IMREAD_GRAYSCALE) > 0
            ious.append(mask_iou(prev, cur) if prev is not None and r.dt_s == r.dt_s else np.nan)
            prev = cur
        m["mask_iou_prev"] = ious
        obs.to_csv(out / f"observations_{vid}.csv", index=False)
        m.to_csv(out / f"timeseries_{vid}.csv", index=False)
        gaps = _gaps(fr["t_video_s"].to_numpy(float), set(m["t_video_s"]), max_gap, reasons)
        for gp in gaps:
            gp["video_id"] = vid
        all_gaps += gaps
        all_series.append(m)
        mean_dir = math.degrees(math.atan2(-np.nansum(m["dv_px_smooth"]), np.nansum(m["du_px_smooth"])))
        # quadros com pluma segundo a anotação (referência para a cobertura; os pré-ignição não contam)
        lab = [label_path(cfg, i) for i in fr["image_id"]]
        n_plume = sum(1 for p in lab if p.exists() and p.read_text(encoding="utf-8").strip())
        summary[vid] = {
            "n_frames": int(len(fr)), "n_frames_plume_annot": int(n_plume), "n_observed_main": int(len(m)),
            "coverage": len(m) / len(fr), "coverage_plume_frames": (len(m) / n_plume) if n_plume else None,
            "n_tracks": int(obs["track_id"].nunique()), "n_segments": int(m["segment"].nunique()),
            "n_long_gaps": int(sum(gp["long_gap"] for gp in gaps)),
            "area_px_mean": float(m["area_px"].mean()), "area_cv": float(m["area_px"].std() / m["area_px"].mean()),
            "tilt_mean_deg": float(m["tilt_from_vertical_deg"].mean()), "tilt_std_deg": float(m["tilt_from_vertical_deg"].std()),
            "centroid_u_std_px": float(m["centroid_u"].std()), "centroid_v_std_px": float(m["centroid_v"].std()),
            "du_mean_px_s": float(np.nansum(m["du_px_smooth"]) / np.nansum(m["dt_s"])) if np.nansum(m["dt_s"]) else None,
            "dv_mean_px_s": float(np.nansum(m["dv_px_smooth"]) / np.nansum(m["dt_s"])) if np.nansum(m["dt_s"]) else None,
            "net_direction_img_deg": mean_dir,
            "lean_du_mean_px": float(m["lean_du_px"].mean()),
            "mask_iou_consecutive_mean": float(np.nanmean(m["mask_iou_prev"])) if m["mask_iou_prev"].notna().any() else None,
            "width_px": W, "height_px": H, "frame_step_s": step, "max_gap_s_effective": max_gap}
        _plot_series(m, gaps, vid, out / f"serie_temporal_{vid}.png", float(np.median(np.diff(fr["t_video_s"]))) / 2)
        mid = m.iloc[len(m) // 2]["image_id"]
        _plot_trajectory(cfg, m, fr.loc[fr["image_id"] == mid, "path"].iloc[0], out / f"trajetoria_{vid}.jpg")
    pd.DataFrame(all_gaps).to_csv(out / "gaps.csv", index=False)
    write_json(out / "tracking_summary.json", summary)
    log_experiment(cfg, "track", run_id=run_id, params=tr, summary=summary)
    for v, s in summary.items():
        print(f"  {v}: cobertura {s['coverage']:.0%} dos quadros ({(s['coverage_plume_frames'] or 0):.0%} dos com pluma anotada), {s['n_long_gaps']} lacunas longas, "
              f"Δu médio {s['du_mean_px_s'] or float('nan'):.2f} px/s, inclinação média {s['tilt_mean_deg']:.1f}°")
    print(f"-> {cfg.rel(out)}")
    return summary


def _shade_gaps(ax, gaps, half_step: float):
    for gp in gaps:
        ax.axvspan(gp["first_missing_s"] - half_step, gp["last_missing_s"] + half_step,
                   color="#d62728" if gp["long_gap"] else "#ff9896", alpha=0.35 if gp["long_gap"] else 0.25, lw=0)


def _plot_series(m: pd.DataFrame, gaps: list, vid: str, path, half_step: float) -> None:
    fig, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    spec = [("area_px", "área aparente (px)"), ("tilt_from_vertical_deg", "inclinação (° da vertical, +dir.)"),
            ("centroid_u", "centroide u (px)"), ("centroid_v", "centroide v (px, ↓)")]
    for ax, (c, lab) in zip(axes, spec):
        for _, seg in m.groupby("segment"):
            ax.plot(seg["t_video_s"], seg[c], ".", color="#9aa5b1", ms=3)
            ax.plot(seg["t_video_s"], seg[f"{c}_smooth"] if f"{c}_smooth" in seg else seg[c], "-", color="#1f4e79", lw=1.4)
        _shade_gaps(ax, gaps, half_step)
        ax.set_ylabel(lab, fontsize=8)
        ax.grid(alpha=0.3)
    axes[3].invert_yaxis()
    axes[-1].set_xlabel("tempo no vídeo (s)  — faixas vermelhas: períodos sem observação (escuras = lacuna longa)")
    axes[0].set_title(f"{vid}: série temporal da pluma (pontos = medida, linha = mediana móvel)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _plot_trajectory(cfg, m: pd.DataFrame, frame_path: str, path) -> None:
    """Trajetória do centroide (suavizado) desenhada sobre um quadro do meio da sequência."""
    vis = (imread(cfg.abs(frame_path)) * 0.6).astype(np.uint8)
    n = len(m)
    pos = {i: k for k, i in enumerate(m.index)}
    for _, seg in m.groupby("segment"):
        pts = seg[["centroid_u_smooth", "centroid_v_smooth"]].to_numpy()
        for a in range(1, len(pts)):
            frac = pos[seg.index[a]] / max(1, n - 1)
            col = (int(255 * (1 - frac)), 120, int(255 * frac))  # ciano -> vermelho ao longo do tempo
            cv2.line(vis, tuple(map(int, pts[a - 1])), tuple(map(int, pts[a])), col, 2, cv2.LINE_AA)
    for r, col in ((m.iloc[0], (255, 255, 0)), (m.iloc[-1], (0, 0, 255))):
        cv2.circle(vis, (int(r.centroid_u_smooth), int(r.centroid_v_smooth)), 6, col, -1)
    cv2.putText(vis, "centroide: ciano=inicio, vermelho=fim (px aparentes)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA)
    imwrite(path, vis)
