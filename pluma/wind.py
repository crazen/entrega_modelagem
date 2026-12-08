"""Comparação entre o deslocamento/inclinação aparente da pluma e o vento do
ERA5 (seções 2.Q4, 8 e 9).

Geometria: a câmera aponta para o azimute `az` (0 = N, 90 = L). Com u (para Leste)
e v (para Norte), o vento se decompõe em
    w_lat = u·cos(az) − v·sin(az)   -> componente LATERAL (+ = para a DIREITA da imagem)
    w_los = u·sin(az) + v·cos(az)   -> componente na LINHA DE VISADA (+ = afastando-se)
Só w_lat pode produzir deslocamento horizontal na imagem; w_los aparece, no
máximo, como mudança de escala/perspectiva. Assim, comparamos o SINAL de w_lat
com o sinal do deslocamento horizontal do centroide (Δu) e da inclinação da
pluma (base -> centroide).

Três coisas diferentes, que NÃO são confundidas aqui:
  (i)  deslocamento aparente medido na imagem (px, px/s);
  (ii) vento da reanálise ERA5 (m/s, escala de grade ~28 km, 1 h);
  (iii) trajetória prevista por modelo físico — NÃO é feita neste projeto.
Compatibilidade de direção é evidência de associação possível, não de causalidade.
"""
from __future__ import annotations

import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .metadata import camera_azimuth, meta_by_id, pixel_azimuth
from .utils import log_experiment, read_json, resolve_run, run_out, write_json

LEVEL_COLS = {"10m": ("u10", "v10"), "100m": ("u100", "v100"), "1000hPa": ("u_1000", "v_1000"),
              "925hPa": ("u_925", "v_925"), "850hPa": ("u_850", "v_850"), "700hPa": ("u_700", "v_700"),
              "500hPa": ("u_500", "v_500")}


def lateral(u, v, az_deg):
    a = math.radians(az_deg)
    return u * math.cos(a) - v * math.sin(a), u * math.sin(a) + v * math.cos(a)


def _sign_stats(x: pd.Series) -> dict:
    x = x.dropna()
    if len(x) < 3:
        return {"n": int(len(x)), "median": None, "frac_positive": None, "ci95_mean": None, "sign": 0}
    rng = np.random.default_rng(0)
    boots = [rng.choice(x.to_numpy(), len(x)).mean() for _ in range(2000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    sign = 1 if lo > 0 else (-1 if hi < 0 else 0)  # 0 = IC inclui zero: sem direção definida
    return {"n": int(len(x)), "mean": float(x.mean()), "median": float(x.median()),
            "frac_positive": float((x > 0).mean()), "ci95_mean": [float(lo), float(hi)], "sign": sign}


def compare_wind(cfg, run_id: str | None = None) -> dict:
    run_id = resolve_run(cfg, run_id)
    wc = cfg.section("wind")
    thr = float(wc.get("min_lateral_ms", 0.5))
    metas = meta_by_id(cfg)
    base = cfg.p("outputs") / run_id
    out = run_out(cfg, run_id, "wind")
    results = {}
    for ts_path in sorted((base / "tracking").glob("timeseries_*.csv")):
        vid = ts_path.stem.replace("timeseries_", "")
        meta = metas.get(vid, {})
        met_path = cfg.p("era5") / f"era5_frames_{vid}.csv"
        az, saz, az_src = camera_azimuth(meta)
        if az is None or not met_path.exists():
            print(f"  {vid}: falta azimute da câmera ou ERA5 — comparação não realizada.")
            continue
        ts = pd.read_csv(ts_path)
        met = pd.read_csv(met_path)
        info_path = cfg.p("era5") / f"era5_info_{vid}.json"
        below = set((read_json(info_path) if info_path.exists() else {}).get("levels_below_ground_hPa") or [])
        df = ts.merge(met, on="image_id", how="left", suffixes=("", "_era5"))
        levels = {}
        for lev in wc.get("levels", ["10m"]):
            cu, cv = LEVEL_COLS.get(lev, (None, None))
            if cu not in df or df[cu].isna().all():
                continue
            if lev.endswith("hPa") and int(lev[:-3]) in below:
                print(f"  {vid}: nível {lev} abaixo do terreno — ignorado.")
                continue
            u, v = df[cu].mean(), df[cv].mean()
            wl, wlos = lateral(u, v, az)
            # sensibilidade ao azimute da câmera (± incerteza)
            wl_range = [lateral(u, v, az + d)[0] for d in (-saz, 0, saz)]
            # variação do vento ao longo do período (horas vizinhas)
            wl_frames = [lateral(a, b, az)[0] for a, b in zip(df[cu], df[cv]) if a == a]
            df[f"w_lat_{lev}"] = [lateral(a, b, az)[0] if a == a else np.nan for a, b in zip(df[cu], df[cv])]
            robust = (all(x > thr for x in wl_range) or all(x < -thr for x in wl_range))
            levels[lev] = {"u_ms": float(u), "v_ms": float(v), "speed_ms": float(math.hypot(u, v)),
                           "dir_from_deg": float((math.degrees(math.atan2(-u, -v)) + 360) % 360),
                           "dir_to_deg": float((math.degrees(math.atan2(u, v)) + 360) % 360),
                           "w_lat_ms": float(wl), "w_los_ms": float(wlos),
                           "lateral_fraction": abs(wl) / max(math.hypot(u, v), 1e-9),
                           "w_lat_range_az_unc": [float(min(wl_range)), float(max(wl_range))],
                           "w_lat_range_time": [float(min(wl_frames)), float(max(wl_frames))] if wl_frames else None,
                           "expected_sign": int(np.sign(wl)) if robust else 0, "robust": robust}
        if not levels:
            print(f"  {vid}: nenhuma variável de vento disponível.")
            continue
        obs = {"centroid_du_px_s": _sign_stats(df["du_px_smooth"] / df["dt_s"]),
               "lean_du_px": _sign_stats(df["lean_du_px"]),
               "tilt_from_vertical_deg": _sign_stats(df["tilt_from_vertical_deg"])}
        verdicts = {}
        for lev, L in levels.items():
            verdicts[lev] = {}
            for k in ("centroid_du_px_s", "lean_du_px"):
                o = obs[k]["sign"]
                if L["expected_sign"] == 0:
                    v = "inconclusivo (vento quase na linha de visada ou sinal sensível ao azimute)"
                elif o == 0:
                    v = "inconclusivo (sem deslocamento/inclinação lateral significativa)"
                else:
                    v = "compatível" if o == L["expected_sign"] else "incompatível"
                verdicts[lev][k] = v
            # concordância quadro a quadro (sinal de Δu vs sinal de w_lat)
            s_obs = np.sign(df["du_px_smooth"])
            s_w = np.sign(df[f"w_lat_{lev}"])
            ok = (s_obs != 0) & s_w.notna() & s_obs.notna()
            verdicts[lev]["frame_sign_agreement"] = float((s_obs[ok] == s_w[ok]).mean()) if ok.any() else None
        lean_side = obs["lean_du_px"]["sign"]
        geom = _geometry_check(meta, df, az)
        results[vid] = {"camera_azimuth_deg": az, "azimuth_uncertainty_deg": saz, "azimuth_source": az_src,
                        "image_right_azimuth_deg": (az + 90) % 360, "image_left_azimuth_deg": (az - 90) % 360,
                        "levels": levels, "observed": obs, "verdicts": verdicts, "geometry_check": geom,
                        "observed_lean_azimuth_deg": ((az + 90) % 360 if lean_side > 0 else (az - 90) % 360) if lean_side else None,
                        "notes": "Δu em px/s (imagem); w_lat em m/s (ERA5). Somente sinais/direções são comparáveis "
                                 "sem calibração da câmera. Nenhuma trajetória é prevista."}
        df.to_csv(out / f"wind_vs_image_{vid}.csv", index=False)
        _plot_compass(results[vid], vid, out / f"bussola_{vid}.png")
        _plot_series(df, levels, vid, out / f"vento_vs_deslocamento_{vid}.png")
        if geom:
            print(f"  {vid}: geometria — azimute da base pela imagem {geom['azimuth_from_pixel_deg']:.1f}° x "
                  f"pelas coordenadas {az:.1f}° (diferença {geom['difference_deg']:+.1f}°)")
        print(f"  {vid}: visada→{az:.0f}°; " + "; ".join(
            f"{lev}: w_lat={L['w_lat_ms']:+.2f} m/s -> centroide {verdicts[lev]['centroid_du_px_s']}, inclinação {verdicts[lev]['lean_du_px']}"
            for lev, L in levels.items()))
    summary = _summary_across(results)
    for lev, r in summary.items():
        print(f"  [{lev}] vídeos compatíveis/incompatíveis/inconclusivos (inclinação): "
              f"{r['lean_du_px']['compatível']}/{r['lean_du_px']['incompatível']}/{r['lean_du_px']['inconclusivo']}")
    write_json(out / "wind_comparison.json", results)
    write_json(out / "wind_summary_by_level.json", summary)
    log_experiment(cfg, "wind", run_id=run_id, results={k: v["verdicts"] for k, v in results.items()})
    return results


def _geometry_check(meta: dict, df: pd.DataFrame, az_los: float) -> dict | None:
    """Confere a georreferência: azimute da BASE da pluma estimado pelo pixel
    (eixo nominal + campo de visão, pinhole) x rumo câmera->fonte pelas coordenadas."""
    if "base_u" not in df or df["base_u"].isna().all() or "centroid_u_norm" not in df:
        return None
    W = float(np.nanmedian(df["centroid_u"] / df["centroid_u_norm"]))  # largura da imagem em px
    az_px = [pixel_azimuth(meta, u, W) for u in df["base_u"].dropna()]
    az_px = [a for a in az_px if a is not None]
    if not az_px:
        return None
    med = float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(az_px))))) % 360)
    diff = (med - az_los + 180) % 360 - 180
    return {"azimuth_from_pixel_deg": med, "azimuth_from_coordinates_deg": az_los, "difference_deg": diff,
            "method": "pinhole: az = eixo + atan((u/W - 0.5)·2·tan(HFOV/2)); sem correção de distorção da lente",
            "axis_azimuth_deg": meta.get("camera_axis_azimuth_deg"), "hfov_deg": meta.get("hfov_deg")}


def _summary_across(results: dict) -> dict:
    """Contagem de veredictos por nível entre todas as câmeras/vídeos (mesmo evento visto de vários lados)."""
    out = {}
    for vid, r in results.items():
        for lev, v in r["verdicts"].items():
            d = out.setdefault(lev, {k: {"compatível": 0, "incompatível": 0, "inconclusivo": 0}
                                     for k in ("centroid_du_px_s", "lean_du_px")})
            for k in ("centroid_du_px_s", "lean_du_px"):
                d[k][v[k].split(" ")[0]] += 1
    return out


def _plot_compass(r: dict, vid: str, path) -> None:
    fig = plt.figure(figsize=(5.6, 5.6))
    ax = fig.add_subplot(projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    az = math.radians(r["camera_azimuth_deg"])
    saz = math.radians(r["azimuth_uncertainty_deg"])
    ax.bar(az, 1.0, width=2 * saz, color="#bbbbbb", alpha=0.5, label="visada da câmera ± incerteza")
    ax.annotate("", xy=(az, 1.0), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="k", lw=2))
    vmax = max(L["speed_ms"] for L in r["levels"].values()) or 1
    cols = ["#1f77b4", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#7f7f7f"]  # um por nível
    for (lev, L), c in zip(r["levels"].items(), cols):
        ax.annotate("", xy=(math.radians(L["dir_to_deg"]), 0.25 + 0.75 * L["speed_ms"] / vmax), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=2))
        ax.plot([], [], color=c, lw=2, label=f"vento {lev} (para onde) {L['speed_ms']:.1f} m/s")
    if r.get("observed_lean_azimuth_deg") is not None:
        a = math.radians(r["observed_lean_azimuth_deg"])
        ax.bar(a, 1.0, width=math.pi, color="#ff7f0e", alpha=0.15, label="semiplano da inclinação observada")
    ax.set_rticks([])
    ax.set_title(f"{vid}: câmera, vento ERA5 e lado observado", fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.05), fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _plot_series(df: pd.DataFrame, levels: dict, vid: str, path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(df["t_video_s"], df["du_px_smooth"] / df["dt_s"], ".-", color="#ff7f0e", label="Δu/Δt do centroide (px/s)")
    ax.plot(df["t_video_s"], df["lean_du_px"] / 10, "-", color="#d62728", alpha=0.6, label="inclinação base→centroide (px/10)")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("tempo no vídeo (s)")
    ax.set_ylabel("imagem: + = direita")
    ax2 = ax.twinx()
    for lev in levels:
        ax2.plot(df["t_video_s"], df[f"w_lat_{lev}"], "--", label=f"w_lat ERA5 {lev} (m/s)")
    ax2.set_ylabel("vento lateral (m/s): + = direita da imagem")
    lim = max(1.0, np.nanmax(np.abs([df[f"w_lat_{l}"].to_numpy() for l in levels])))
    ax2.set_ylim(-1.5 * lim, 1.5 * lim)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper left")
    ax.set_title(f"{vid}: deslocamento aparente (px) x vento lateral ERA5 (m/s) — escalas diferentes")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
