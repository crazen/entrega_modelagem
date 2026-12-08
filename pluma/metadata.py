"""Metadados geográficos e temporais dos vídeos (seção 3.2)."""
from __future__ import annotations

import datetime as dt
import math
from zoneinfo import ZoneInfo

import yaml

REQUIRED = ("id", "file")


def load_metadata(cfg) -> list[dict]:
    path = cfg.p("metadata")
    if not path.exists():
        return []
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    vids = data.get("videos") or []
    seen = set()
    for v in vids:
        for k in REQUIRED:
            if not v.get(k):
                raise SystemExit(f"Metadado sem campo obrigatório '{k}': {v}")
        if v["id"] in seen:
            raise SystemExit(f"id de vídeo repetido: {v['id']}")
        seen.add(v["id"])
        v.setdefault("role", "plume")
    return vids


def meta_by_id(cfg) -> dict[str, dict]:
    return {str(v["id"]): v for v in load_metadata(cfg)}


def _parse_dt(value) -> dt.datetime:
    if isinstance(value, dt.datetime):
        return value
    s = str(value).strip().replace("Z", "+00:00")
    return dt.datetime.fromisoformat(s)


def start_time_utc(meta: dict) -> dt.datetime | None:
    """Horário UTC do primeiro quadro (aware)."""
    if meta.get("start_time_utc"):
        t = _parse_dt(meta["start_time_utc"])
        return t.replace(tzinfo=dt.timezone.utc) if t.tzinfo is None else t.astimezone(dt.timezone.utc)
    if meta.get("start_time_local"):
        t = _parse_dt(meta["start_time_local"])
        if t.tzinfo is None:
            tz = meta.get("timezone")
            if not tz:
                raise SystemExit(f"[{meta['id']}] start_time_local sem 'timezone'.")
            t = t.replace(tzinfo=ZoneInfo(tz))
        return t.astimezone(dt.timezone.utc)
    return None


def to_local_iso(t_utc: dt.datetime | None, tz: str | None) -> str | None:
    if t_utc is None:
        return None
    if not tz:
        return None
    return t_utc.astimezone(ZoneInfo(tz)).isoformat(timespec="milliseconds")


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Rumo (azimute) do ponto 1 ao ponto 2, graus a partir do Norte, horário."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    x = math.sin(dl) * math.cos(p2)
    y = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(x, y)) + 360) % 360


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _num(v):
    return None if v is None or v == "" else float(v)


def camera_azimuth(meta: dict) -> tuple[float | None, float, str]:
    """(azimute, incerteza, origem) da LINHA DE VISADA câmera -> pluma.

    Prioridade: (1) rumo geodésico câmera -> fonte da pluma, quando ambas as
    posições são conhecidas (incerteza = atan(incerteza da fonte / distância),
    mín. 2°); (2) azimute medido com bússola (`camera_azimuth_deg`), supondo a
    pluma perto do centro da imagem."""
    sigma = _num(meta.get("azimuth_uncertainty_deg")) or 15.0
    if all(_num(meta.get(k)) is not None for k in ("camera_lat", "camera_lon", "target_lat", "target_lon")):
        az = bearing_deg(meta["camera_lat"], meta["camera_lon"], meta["target_lat"], meta["target_lon"])
        d = haversine_m(meta["camera_lat"], meta["camera_lon"], meta["target_lat"], meta["target_lon"])
        unc_t = (_num(meta.get("target_uncertainty_m")) or 0.0) + (_num(meta.get("location_uncertainty_m")) or 0.0)
        sig = math.degrees(math.atan2(unc_t, max(d, 1.0))) if unc_t else sigma
        return az, max(sig, 2.0), "rumo câmera→fonte (coordenadas)"
    if _num(meta.get("camera_azimuth_deg")) is not None:
        return float(meta["camera_azimuth_deg"]) % 360, sigma, "bússola (metadado)"
    return None, sigma, "indisponível"


def pixel_azimuth(meta: dict, u: float, width: int) -> float | None:
    """Azimute aproximado da coluna `u` da imagem (modelo pinhole), a partir do eixo
    óptico `camera_axis_azimuth_deg` e do campo de visão horizontal `hfov_deg`.
    Ignora a distorção da lente (grande-angulares/olho de peixe comprimem as bordas)."""
    axis, fov = _num(meta.get("camera_axis_azimuth_deg")), _num(meta.get("hfov_deg"))
    if axis is None or fov is None or not width:
        return None
    x = (u / width - 0.5) * 2 * math.tan(math.radians(fov / 2))
    return (axis + math.degrees(math.atan(x))) % 360


def analysis_videos(cfg) -> list[str]:
    """Vídeos/sequências analisados nas etapas temporais (predict, segment, era5...):
    os marcados com `analyze: true`; se nenhum estiver marcado, todos com pluma."""
    metas = load_metadata(cfg)
    flagged = [str(m["id"]) for m in metas if m.get("analyze")]
    return flagged or [str(m["id"]) for m in metas if m.get("role", "plume") == "plume"]


def meteo_point(meta: dict) -> dict | None:
    """Ponto usado para extrair o ERA5: a fonte da pluma, se conhecida; senão a câmera."""
    if _num(meta.get("target_lat")) is not None and _num(meta.get("target_lon")) is not None:
        return {"lat": float(meta["target_lat"]), "lon": float(meta["target_lon"]),
                "uncertainty_m": _num(meta.get("target_uncertainty_m")), "reference": "fonte da pluma"}
    if _num(meta.get("camera_lat")) is not None and _num(meta.get("camera_lon")) is not None:
        return {"lat": float(meta["camera_lat"]), "lon": float(meta["camera_lon"]),
                "uncertainty_m": _num(meta.get("location_uncertainty_m")), "reference": "câmera"}
    return None
