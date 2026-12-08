"""Aquisição dos dados públicos usados no projeto (seção 3).

Fontes (todas com uso acadêmico permitido; ver README > "Fontes de dados e licenças"):

* HPWREN FIgLib — Fire Ignition images Library (UC San Diego). Sequências de
  câmeras FIXAS em topos de montanha no sul da Califórnia, ~1 imagem/min, de 40 min
  antes a 40 min depois do aparecimento visível da fumaça. Nome dos arquivos:
  ``<epoch UNIX UTC>_<segundos desde o aparecimento visível da pluma>.jpg``.
  Licença CC BY-NC 4.0. Crédito: "Data courtesy of HPWREN, University of
  California San Diego (https://www.hpwren.ucsd.edu/)". Não redistribuir as imagens.
* HPWREN sites.js — posição (lat/lon/altitude), azimute nominal e campo de visão
  de cada câmera; usado para documentar/verificar os metadados geográficos.
* Pyro-SDIS (Pyronear + SDIS, França) — imagens de câmeras fixas com caixas de
  fumaça no formato YOLO e falsos alarmes reais (nuvens, névoa...). Apache-2.0.
* Pyronear YOLO11s ("rapid-raccoon" v8.1.0) — detector de fumaça pronto, usado
  SOMENTE como assistente de anotação (sugestões que o anotador confirma/corrige).
  Ele pode ter sido treinado com imagens do HPWREN, por isso NÃO é usado como
  detector avaliado nem como inicialização do treino. AGPL-3.0.
"""
from __future__ import annotations

import json
import random
import re
import time
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from .metadata import haversine_m, load_metadata
from .preprocess import image_stats
from .utils import imread, label_path, log_experiment, sha256_file, utc_now_iso, write_json

FIGLIB_BASE = "https://cdn.hpwren.ucsd.edu/HPWREN-FIgLib-Data"
HPWREN_SITES = "https://www.hpwren.ucsd.edu/cameras/sites.js"
PYRO_PARQUET = "https://huggingface.co/datasets/pyronear/pyro-sdis/resolve/{rev}/data/{split}-00000-of-00001.parquet"
PYRONEAR_MODEL = "https://huggingface.co/pyronear/{repo}/resolve/main/best.pt"
FIGLIB_RE = re.compile(r"(\d{9,11})_([-+]\d{5})\.jpg")
UA = {"User-Agent": "pluma-deteccao/1.0 (projeto academico)"}


def _session():
    import requests
    s = requests.Session()
    s.headers.update(UA)
    return s


def _download(sess, url: str, dst: Path, desc: str | None = None, retries: int = 3) -> bool:
    """Baixa `url` para `dst` (pula se já existir). Retorna True se baixou agora."""
    if dst.exists() and dst.stat().st_size > 0:
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    for k in range(retries):
        try:
            with sess.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                total = int(r.headers.get("content-length") or 0)
                bar = tqdm(total=total or None, unit="B", unit_scale=True, desc=desc, leave=False) if desc else None
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        if bar:
                            bar.update(len(chunk))
                if bar:
                    bar.close()
            tmp.replace(dst)
            return True
        except Exception as e:  # noqa: BLE001
            if k == retries - 1:
                raise RuntimeError(f"falha ao baixar {url}: {e}") from e
            time.sleep(2 * (k + 1))
    return False


# ----------------------------------------------------------------------------- HPWREN FIgLib
def figlib_listing(sess, seq: str) -> list[tuple[int, int, str]]:
    """Lista (epoch, offset_s, arquivo) de uma sequência FIgLib, em ordem temporal."""
    r = sess.get(f"{FIGLIB_BASE}/{seq}/index.html", timeout=60)
    r.raise_for_status()
    found = {(int(a), int(b), f"{a}_{b}.jpg") for a, b in FIGLIB_RE.findall(r.text)}
    if not found:
        raise RuntimeError(f"Nenhuma imagem encontrada na sequência FIgLib '{seq}'.")
    return sorted(found)


def fetch_figlib(cfg, only: list[str] | None = None) -> None:
    """Baixa as sequências FIgLib descritas em videos.yaml (campo `figlib_sequence`).
    Respeita `frame_step` (baixa 1 a cada N imagens). Os originais ficam em
    data/raw/figlib/<sequência>/ e nunca são alterados."""
    sess = _session()
    metas = [m for m in load_metadata(cfg) if m.get("figlib_sequence")]
    if only:
        metas = [m for m in metas if str(m["id"]) in only]
    if not metas:
        print("Nenhuma entrada com `figlib_sequence` em data/metadata/videos.yaml.")
        return
    for m in metas:
        seq, step = m["figlib_sequence"], max(1, int(m.get("frame_step") or 1))
        dst = cfg.abs(m["file"])
        log_path = dst.parent / f"{dst.name}.download.json"
        prev = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else None
        if prev and prev.get("frame_step") == step and prev.get("files"):
            # reprodutibilidade: baixa exatamente os mesmos arquivos do registro anterior
            # (os rótulos em data/labels dependem da lista e da ordem das imagens)
            sel = [(f["epoch_utc"], f["offset_s"], f["file"]) for f in prev["files"]]
            items = [None] * int(prev.get("n_available") or len(sel))
            expected = {f["file"]: f.get("sha256") for f in prev["files"]}
        else:
            items = figlib_listing(sess, seq)
            # o quadro do aparecimento visível (offset 0) é sempre mantido na subamostragem
            k0 = min(range(len(items)), key=lambda k: abs(items[k][1]))
            sel = [it for k, it in enumerate(items) if (k - k0) % step == 0]
            expected = {}
        new = 0
        for ep, off, name in tqdm(sel, desc=f"FIgLib {m['id']}", unit="img"):
            new += _download(sess, f"{FIGLIB_BASE}/{seq}/{name.replace('+', '%2B')}", dst / name)
        bad = [n for n, h in expected.items() if h and sha256_file(dst / n) != h]
        if bad:
            print(f"  [aviso] {m['id']}: {len(bad)} imagens diferem do SHA-256 registrado: {bad[:3]}")
        log = {"source": "HPWREN FIgLib", "sequence": seq, "url": f"{FIGLIB_BASE}/{seq}/",
               "license": "CC BY-NC 4.0 (https://www.hpwren.ucsd.edu/cc.html)",
               "credit": "Data courtesy of HPWREN, University of California San Diego (https://www.hpwren.ucsd.edu/).",
               "n_available": len(items), "frame_step": step, "n_selected": len(sel),
               "files": [{"file": n, "epoch_utc": e, "offset_s": o, "sha256": sha256_file(dst / n)} for e, o, n in sel],
               "retrieved_utc": utc_now_iso()}
        write_json(dst.parent / f"{dst.name}.download.json", log)
        print(f"  {m['id']}: {len(sel)}/{len(items)} imagens ({new} novas) -> {cfg.rel(dst)}")
    log_experiment(cfg, "fetch_figlib", sequences=[m["figlib_sequence"] for m in metas])


def fetch_hpwren_sites(cfg) -> dict:
    """Baixa o cadastro de câmeras do HPWREN e confere lat/lon/azimute dos metadados."""
    sess = _session()
    out = cfg.p("external") / "hpwren"
    out.mkdir(parents=True, exist_ok=True)
    r = sess.get(HPWREN_SITES, timeout=60)
    r.raise_for_status()
    (out / "sites.js").write_text(r.text, encoding="utf-8")
    t = r.text
    sites = json.loads(t[t.index("{"):t.rindex("}") + 1])
    write_json(out / "sites.json", sites)
    print(f"Cadastro HPWREN: {len(sites)} estações -> {cfg.rel(out / 'sites.json')}")
    for m in load_metadata(cfg):
        cam = m.get("hpwren_camera")
        if not cam:
            continue
        site = sites.get(cam.split("-")[0])
        c = (site or {}).get("cams", {}).get(cam)
        if not site or not c:
            print(f"  [aviso] {m['id']}: câmera {cam} não está no cadastro atual.")
            continue
        d = haversine_m(site["lat"], site["long"], float(m["camera_lat"]), float(m["camera_lon"]))
        print(f"  {m['id']}: {site['name']} ({site['lat']}, {site['long']}, {site['elev']} m) | "
              f"metadado a {d:.0f} m | azimute nominal {c['azimuth']}° (metadado {m.get('camera_axis_azimuth_deg')}°), "
              f"HFOV {c['horizontalView']}°")
    log_experiment(cfg, "fetch_hpwren_sites", url=HPWREN_SITES, n_sites=len(sites))
    return sites


# ----------------------------------------------------------------------------- Pyro-SDIS
def _site_of(camera: str) -> str:
    """Sítio (mastro) da câmera: remove azimute e número da câmera no mastro.
    'brison-110' -> 'brison'; 'salaunes-1-180' -> 'salaunes'; 'croix-augas-01-59' -> 'croix-augas'.
    Assim todas as direções/câmeras de um mesmo local ficam no mesmo grupo."""
    return re.sub(r"(-\d+)+$", "", str(camera))


def fetch_pyro_sdis(cfg) -> None:
    """Baixa o Pyro-SDIS (parquet), exporta imagens + rótulos YOLO originais para
    data/external/pyro-sdis/ e registra uma amostra no manifesto, agrupada por
    SÍTIO de câmera (todas as direções de um mesmo mastro ficam no mesmo grupo)."""
    import pyarrow.parquet as pq
    pc = cfg.section("datasets").get("pyro_sdis", {})
    split, rev = pc.get("split", "val"), pc.get("revision", "main")
    max_images = int(pc.get("max_images") or 0)
    root = cfg.p("external") / "pyro-sdis"
    pq_path = root / "raw" / f"{split}-00000-of-00001.parquet"
    url = PYRO_PARQUET.format(rev=rev, split=split)
    _download(_session(), url, pq_path, desc=f"Pyro-SDIS {split}")
    meta = pq.read_table(pq_path, columns=["image_name", "annotations", "partner", "camera", "date"]).to_pandas()
    meta["has_smoke"] = meta["annotations"].fillna("").str.strip() != ""
    meta["site"] = meta["camera"].map(_site_of)  # sem o parceiro: o mesmo mastro aparece sob 2 parceiros
    if max_images and len(meta) > max_images:
        # amostra estratificada: mantém a proporção de negativos (falsos alarmes reais)
        rng = random.Random(int(cfg["project"]["seed"]))
        pos, neg = meta.index[meta["has_smoke"]].tolist(), meta.index[~meta["has_smoke"]].tolist()
        n_neg = round(max_images * len(neg) / len(meta))
        keep = sorted(rng.sample(pos, max_images - n_neg) + rng.sample(neg, n_neg))
    else:
        keep = list(meta.index)
    keep_set = set(keep)
    img_dir, lab_dir, frames = root / "images", root / "labels", cfg.p("interim") / "frames" / "pyro"
    rows = []
    pf = pq.ParquetFile(pq_path)
    offset = 0
    bar = tqdm(total=len(keep), desc="exportando Pyro-SDIS", unit="img")
    for batch in pf.iter_batches(batch_size=64, columns=["image", "image_name", "annotations"]):
        b = batch.to_pandas()
        for j, r in b.iterrows():
            gi = offset + j
            if gi not in keep_set:
                continue
            name = r["image_name"]
            stem = Path(name).stem
            raw = r["image"]["bytes"]
            src = img_dir / name
            if not src.exists():
                src.parent.mkdir(parents=True, exist_ok=True)
                src.write_bytes(raw)
            ann = (r["annotations"] or "").strip()
            (lab_dir / f"{stem}.txt").parent.mkdir(parents=True, exist_ok=True)
            (lab_dir / f"{stem}.txt").write_text(ann + ("\n" if ann else ""), encoding="utf-8")
            image_id = "pyro_" + re.sub(r"[^A-Za-z0-9_-]", "_", stem)
            dst = frames / f"{image_id}.jpg"
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(raw)
            lines = [ln for ln in ann.splitlines() if ln.split() and ln.split()[0] == "0"]
            label_path(cfg, image_id).parent.mkdir(parents=True, exist_ok=True)
            label_path(cfg, image_id).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            img = imread(dst)
            m = meta.loc[gi]
            rows.append({"image_id": image_id, "path": cfg.rel(dst), "group": f"pyro_{m['site']}",
                         "source_type": "external", "video_id": None, "role": "plume" if lines else "negative",
                         "frame_idx": None, "t_video_s": None, "timestamp_utc": None, "timestamp_local": None,
                         "timezone": None, "width": img.shape[1], "height": img.shape[0], "sha256": sha256_file(dst),
                         "external_source": f"Pyro-SDIS/{split}/{name}", "camera": m["camera"],
                         "partner": m["partner"], "capture_time_raw": m["date"], **image_stats(img)})
            bar.update(1)
        offset += len(b)
    bar.close()
    man = pd.DataFrame(rows)
    out = cfg.p("interim") / "manifest_ext_pyro.csv"
    man.to_csv(out, index=False)
    info = {"source": "Pyro-SDIS (Pyronear)", "url": url, "license": "Apache-2.0", "split": split, "revision": rev,
            "parquet_sha256": sha256_file(pq_path), "n_total": int(len(meta)), "n_selected": int(len(man)),
            "n_with_smoke": int((man["role"] == "plume").sum()), "n_negatives": int((man["role"] == "negative").sum()),
            "n_sites": int(man["group"].nunique()), "grouping": "sítio/mastro da câmera (azimute e nº da câmera removidos)",
            "retrieved_utc": utc_now_iso()}
    write_json(root / "import_info.json", info)
    log_experiment(cfg, "fetch_pyro_sdis", **info)
    print(f"Pyro-SDIS: {info['n_selected']} imagens ({info['n_with_smoke']} com fumaça, {info['n_negatives']} negativas) "
          f"em {info['n_sites']} sítios -> {cfg.rel(out)}")


# ----------------------------------------------------------------------------- modelo assistente
def fetch_assistant_model(cfg) -> Path:
    pc = cfg.section("datasets").get("assistant_model", {})
    repo = pc.get("repo", "yolo11s_rapid-raccoon_v8.1.0")
    dst = cfg.p("models") / "external" / f"pyronear_{repo}.pt"
    _download(_session(), PYRONEAR_MODEL.format(repo=repo), dst, desc="modelo Pyronear")
    info = {"model": f"pyronear/{repo}", "url": PYRONEAR_MODEL.format(repo=repo), "license": "AGPL-3.0",
            "sha256": sha256_file(dst), "use": "apenas pré-anotação (sugestões revisadas por humano)",
            "warning": "pode ter sido treinado com imagens HPWREN/FIgLib: não usar como detector avaliado.",
            "retrieved_utc": utc_now_iso()}
    write_json(dst.with_suffix(".json"), info)
    log_experiment(cfg, "fetch_assistant_model", **info)
    print(f"Modelo assistente -> {cfg.rel(dst)}")
    return dst


def fetch(cfg, what: list[str]) -> None:
    what = set(what or ["all"])
    bad = what - {"all", "sites", "figlib", "pyro", "model"}
    if bad:
        raise SystemExit(f"fetch: opção inválida {sorted(bad)} (use all, sites, figlib, pyro, model)")
    if what & {"all", "sites"}:
        fetch_hpwren_sites(cfg)
    if what & {"all", "figlib"}:
        fetch_figlib(cfg)
    if what & {"all", "pyro"}:
        fetch_pyro_sdis(cfg)
    if what & {"all", "model"}:
        fetch_assistant_model(cfg)

