"""Integração com o ERA5 (Copernicus) — seção 9.

Fontes:
  * cds       — Copernicus Climate Data Store (oficial). Requer conta e o arquivo
                ~/.cdsapirc com `url: https://cds.climate.copernicus.eu/api` e `key: <token>`.
                Produtos: reanalysis-era5-single-levels e reanalysis-era5-pressure-levels.
  * openmeteo — API de arquivo histórico do Open-Meteo com `models=era5` (mesma
                reanálise ERA5 redistribuída, sem chave; não tem níveis de pressão).
Associação espaço-temporal: interpolação bilinear (ou célula mais próxima) no
espaço e linear no tempo, aplicada às COMPONENTES u, v (nunca à direção).
"""
from __future__ import annotations

import datetime as dt
import io
import math
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .metadata import analysis_videos, load_metadata, meteo_point
from .utils import load_manifest, log_experiment, utc_now_iso, write_json

UNITS = {"u10": "m/s", "v10": "m/s", "u100": "m/s", "v100": "m/s", "t2m_C": "°C", "d2m_C": "°C", "rh_pct": "%",
         "tp_mm": "mm/h", "sp_hPa": "hPa", "ws10": "m/s", "wdir10_from_deg": "° (de onde sopra, 0=N)"}


def _units(cols) -> dict:
    out = {}
    for c in cols:
        if c in UNITS:
            out[c] = UNITS[c]
        elif c[:2] in ("u_", "v_"):
            out[c] = "m/s"
        elif c.startswith("t_") and c.endswith("_C"):
            out[c] = "°C"
    return out


def wind_from_dir(u, v):
    """Direção meteorológica (de onde o vento vem), graus a partir do Norte."""
    return (np.degrees(np.arctan2(-u, -v)) + 360) % 360


def rh_from_t_td(t_c, td_c):
    a, b = 17.625, 243.04  # Magnus
    return 100 * np.exp(a * td_c / (b + td_c)) / np.exp(a * t_c / (b + t_c))


# ----------------------------------------------------------------------------- CDS
def _cds_retrieve(dataset: str, req: dict, target: Path) -> list[Path]:
    import cdsapi
    c = cdsapi.Client(quiet=True)
    tmp = target.with_suffix(".download")
    c.retrieve(dataset, req).download(str(tmp))
    raw = tmp.read_bytes()
    files = []
    if raw[:2] == b"PK":  # zip com vários .nc (variáveis instantâneas x acumuladas)
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            for k, n in enumerate(z.namelist()):
                p = target.with_name(f"{target.stem}_{k}.nc")
                p.write_bytes(z.read(n))
                files.append(p)
        tmp.unlink()
    else:
        tmp.replace(target)
        files.append(target)
    return files


def _open_merge(files: list[Path]):
    import xarray as xr
    dss = []
    for f in files:
        ds = xr.open_dataset(f)
        ren = {k: v for k, v in {"valid_time": "time", "lat": "latitude", "lon": "longitude",
                                 "pressure_level": "level"}.items() if k in ds.dims or k in ds.coords}
        ds = ds.rename(ren)
        for extra in ("number", "expver"):
            if extra in ds.coords and extra not in ds.dims:
                ds = ds.drop_vars(extra)
        dss.append(ds.load())
    return xr.merge(dss, compat="override")


def _cds_point(ec: dict, pt: dict, t0: dt.datetime, t1: dt.datetime, out: Path, tag: str) -> tuple[pd.DataFrame, dict]:
    m = float(ec.get("area_margin_deg", 0.5))
    area = [pt["lat"] + m, pt["lon"] - m, pt["lat"] - m, pt["lon"] + m]
    hours = pd.date_range(t0, t1, freq="h")
    base = {"product_type": ["reanalysis"], "year": sorted({f"{h.year}" for h in hours}),
            "month": sorted({f"{h.month:02d}" for h in hours}), "day": sorted({f"{h.day:02d}" for h in hours}),
            "time": sorted({f"{h.hour:02d}:00" for h in hours}), "area": area, "data_format": "netcdf",
            "download_format": "unarchived"}
    files = _cds_retrieve("reanalysis-era5-single-levels", {**base, "variable": ec["single_levels"]},
                          out / f"era5_single_{tag}.nc")
    levels = ec.get("pressure_levels") or []
    if levels:
        files += _cds_retrieve("reanalysis-era5-pressure-levels",
                               {**base, "variable": ["u_component_of_wind", "v_component_of_wind", "temperature"],
                                "pressure_level": [str(l) for l in levels]}, out / f"era5_pl_{tag}.nc")
    ds = _open_merge(files)
    lon = pt["lon"] + 360 if float(ds.longitude.max()) > 180 and pt["lon"] < 0 else pt["lon"]
    if ec.get("spatial_method", "bilinear") == "nearest":
        p = ds.sel(latitude=pt["lat"], longitude=lon, method="nearest")
        cell = (float(p.latitude), float(p.longitude))
    else:
        p = ds.interp(latitude=pt["lat"], longitude=lon)
        near = ds.sel(latitude=pt["lat"], longitude=lon, method="nearest")
        cell = (float(near.latitude), float(near.longitude))
    df = pd.DataFrame({"time_utc": pd.to_datetime(p["time"].values)})
    get = lambda n: p[n].values.astype(float) if n in p else None  # noqa: E731
    for src, dst in (("u10", "u10"), ("v10", "v10"), ("u100", "u100"), ("v100", "v100")):
        if get(src) is not None:
            df[dst] = get(src)
    if get("t2m") is not None:
        df["t2m_C"] = get("t2m") - 273.15
    if get("d2m") is not None:
        df["d2m_C"] = get("d2m") - 273.15
    if get("tp") is not None:
        df["tp_mm"] = get("tp") * 1000
    if get("sp") is not None:
        df["sp_hPa"] = get("sp") / 100
    if "level" in p.dims:
        for lev in p["level"].values:
            sub = p.sel(level=lev)
            L = int(lev)
            for v in ("u", "v"):
                if v in sub:
                    df[f"{v}_{L}"] = sub[v].values.astype(float)
            if "t" in sub:
                df[f"t_{L}_C"] = sub["t"].values.astype(float) - 273.15
    info = {"product": ["reanalysis-era5-single-levels"] + (["reanalysis-era5-pressure-levels"] if levels else []),
            "variables": ec["single_levels"] + (["u", "v", "t"] if levels else []),
            "pressure_levels_hPa": levels, "spatial_resolution": "0.25° x 0.25° (~28 km)", "temporal_resolution": "1 h",
            "area_NWSE": area, "files": [f.name for f in files], "nearest_grid_cell": cell}
    return df, info


# ----------------------------------------------------------------------------- Open-Meteo (ERA5)
def _openmeteo_point(pt: dict, t0: dt.datetime, t1: dt.datetime, out: Path, tag: str) -> tuple[pd.DataFrame, dict]:
    import requests
    hourly = ["temperature_2m", "dew_point_2m", "relative_humidity_2m", "precipitation", "wind_speed_10m",
              "wind_direction_10m", "wind_speed_100m", "wind_direction_100m"]
    params = {"latitude": pt["lat"], "longitude": pt["lon"], "start_date": t0.strftime("%Y-%m-%d"),
              "end_date": t1.strftime("%Y-%m-%d"), "hourly": ",".join(hourly), "models": "era5",
              "wind_speed_unit": "ms", "timezone": "GMT"}
    r = requests.get("https://archive-api.open-meteo.com/v1/archive", params=params, timeout=60)
    r.raise_for_status()
    js = r.json()
    write_json(out / f"openmeteo_era5_{tag}.json", js)
    h = js["hourly"]
    df = pd.DataFrame({"time_utc": pd.to_datetime(h["time"])})
    for lev in ("10m", "100m"):
        ws, wd = np.array(h[f"wind_speed_{lev}"], float), np.radians(np.array(h[f"wind_direction_{lev}"], float))
        suf = lev[:-1]
        df[f"u{suf}"] = -ws * np.sin(wd)   # direção meteorológica (de onde vem) -> componentes
        df[f"v{suf}"] = -ws * np.cos(wd)
    df["t2m_C"] = h["temperature_2m"]
    df["d2m_C"] = h["dew_point_2m"]
    df["tp_mm"] = h["precipitation"]
    info = {"product": "ERA5 via Open-Meteo Historical Weather API (models=era5)",
            "variables": hourly, "pressure_levels_hPa": [], "spatial_resolution": "0.25° (~28 km), célula mais próxima",
            "temporal_resolution": "1 h", "nearest_grid_cell": (js.get("latitude"), js.get("longitude")),
            "request": params}
    return df, info


# ----------------------------------------------------------------------------- integração
def _interp_time(hourly: pd.DataFrame, times: pd.DatetimeIndex) -> pd.DataFrame:
    h = hourly.set_index("time_utc").sort_index()
    h = h[~h.index.duplicated()]
    x = pd.DatetimeIndex(h.index).as_unit("ns").asi8.astype(float)
    xi = times.as_unit("ns").asi8.astype(float)
    out = pd.DataFrame(index=times)
    for c in h.columns:
        y = h[c].to_numpy(float)
        ok = ~np.isnan(y)
        out[c] = np.interp(xi, x[ok], y[ok], left=np.nan, right=np.nan) if ok.sum() >= 2 else np.nan
    return out


def fetch_era5(cfg, source: str | None = None) -> None:
    ec = cfg.section("era5")
    src = source or ec.get("source", "auto")
    if src == "auto":
        src = "cds" if (Path.home() / ".cdsapirc").exists() else "openmeteo"
    out = cfg.p("era5")
    out.mkdir(parents=True, exist_ok=True)
    man = load_manifest(cfg)
    pad = dt.timedelta(hours=int(ec.get("pad_hours", 2)))
    vids = analysis_videos(cfg)
    for meta in load_metadata(cfg):
        vid = str(meta["id"])
        if vid not in vids:
            continue
        fr = man[(man["video_id"] == vid) & man["timestamp_utc"].notna()]
        pt = meteo_point(meta)
        if fr.empty or pt is None:
            print(f"  {vid}: sem horário ou coordenadas — ERA5 ignorado.")
            continue
        times = pd.DatetimeIndex(pd.to_datetime(fr["timestamp_utc"], utc=True).dt.tz_convert(None))
        t0 = (times.min() - pad).floor("h").to_pydatetime()
        t1 = (times.max() + pad).ceil("h").to_pydatetime()
        age = dt.datetime.utcnow() - t1
        if age < dt.timedelta(days=6):
            print(f"  [aviso] {vid}: o ERA5 é publicado com ~5 dias de atraso; dados recentes podem faltar.")
        try:
            if src == "cds":
                hourly, info = _cds_point(ec, pt, t0, t1, out, vid)
            else:
                hourly, info = _openmeteo_point(pt, t0, t1, out, vid)
        except Exception as e:  # noqa: BLE001
            print(f"  [erro] {vid}: falha ao obter ERA5 ({src}): {e}")
            continue
        if "d2m_C" in hourly and "t2m_C" in hourly:
            hourly["rh_pct"] = rh_from_t_td(hourly["t2m_C"], hourly["d2m_C"])
        hourly.to_csv(out / f"era5_hourly_{vid}.csv", index=False)
        per = _interp_time(hourly, times)
        per.insert(0, "image_id", fr["image_id"].to_numpy())
        per.insert(1, "timestamp_utc", fr["timestamp_utc"].to_numpy())
        per = per.reset_index(drop=True)
        if {"u10", "v10"} <= set(per):
            per["ws10"] = np.hypot(per["u10"], per["v10"])
            per["wdir10_from_deg"] = wind_from_dir(per["u10"], per["v10"])
        per.to_csv(out / f"era5_frames_{vid}.csv", index=False)
        # níveis de pressão com p > pressão à superfície estão abaixo do terreno (valores extrapolados)
        below = []
        if "sp_hPa" in per:
            sp = float(per["sp_hPa"].mean())
            below = [int(c[2:]) for c in per.columns if c.startswith("u_") and int(c[2:]) > sp]
            if below:
                print(f"  {vid}: pressão à superfície ~{sp:.0f} hPa -> níveis {below} hPa abaixo do terreno (ignorar)")
        cell = info.get("nearest_grid_cell")
        dist = None
        if cell and cell[0] is not None:
            from .metadata import haversine_m
            dist = haversine_m(pt["lat"], pt["lon"], float(cell[0]), float(cell[1]))
        info.update(source=src, video_id=vid, point=pt, distance_point_to_grid_cell_m=dist,
                    period_utc=[t0.isoformat() + "Z", t1.isoformat() + "Z"], n_frames=len(per),
                    spatial_method=ec.get("spatial_method", "bilinear") if src == "cds" else "célula mais próxima (Open-Meteo)",
                    temporal_method="interpolação linear no tempo das componentes u, v e escalares",
                    units=_units(per.columns),
                    levels_below_ground_hPa=below,
                    conventions="u>0 para Leste, v>0 para Norte (direção PARA onde o vento sopra); "
                                "wdir10_from_deg = direção meteorológica DE onde sopra",
                    retrieved_utc=utc_now_iso(),
                    caveat="ERA5 representa a média em células de ~28 km e 1 h; não descreve o microambiente local.")
        write_json(out / f"era5_info_{vid}.json", info)
        log_experiment(cfg, "era5", video_id=vid, **{k: info[k] for k in ("source", "product", "variables", "pressure_levels_hPa",
                                                                              "spatial_resolution", "temporal_resolution", "period_utc",
                                                                              "spatial_method", "temporal_method")})
        if "u10" in per:  # média vetorial (nunca média de ângulos)
            u, v = per["u10"].mean(), per["v10"].mean()
            print(f"  {vid}: {len(per)} quadros associados ({src}); vento 10 m médio "
                  f"{math.hypot(u, v):.1f} m/s vindo de {float(wind_from_dir(u, v)):.0f}°")
