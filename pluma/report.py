"""Gera o relatório (Markdown) reunindo dados, métodos, métricas, figuras,
respostas às perguntas de pesquisa e incertezas (seções 2 e 10)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .metadata import camera_azimuth, load_metadata, start_time_utc, to_local_iso
from .utils import base_run, env_info, imread, imwrite, read_json, resolve_run, run_out, utc_now_iso


def _rj(p: Path):
    return read_json(p) if p.exists() else None


def _f(x, nd=3):
    if x is None:
        return "—"
    try:
        if x != x:
            return "—"
        if isinstance(x, float):
            # precisão útil: valores grandes (px, m) sem casas decimais vazias
            if abs(x) >= 1000 or (abs(x) >= 100 and nd >= 3):
                nd = 0 if float(x).is_integer() or abs(x) >= 1000 else 1
            elif float(x).is_integer() and abs(x) >= 10:
                nd = 0
            return f"{x:.{nd}f}"
        return str(x)
    except TypeError:
        return str(x)


def _img(rep: Path, p: Path, alt: str) -> str:
    if not p.exists():
        return ""
    return f"![{alt}]({Path(os.path.relpath(p, rep)).as_posix()})\n"


def _table(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "_(sem dados)_\n"
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df[c] = df[c].map(lambda v: _f(v))
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def _sources(cfg, metas: list) -> list[str]:
    out = []
    figlib = [m for m in metas if m.get("figlib_sequence")]
    if figlib:
        out.append("- **HPWREN FIgLib** (UC San Diego), CC BY-NC 4.0 — sequências: "
                   + ", ".join(f"`{m['figlib_sequence']}`" for m in figlib)
                   + ". _Data courtesy of HPWREN, University of California San Diego (https://www.hpwren.ucsd.edu/)._")
        out.append("- Posição/azimute nominal/campo de visão das câmeras: cadastro HPWREN `cameras/sites.js`.")
    pi = _rj(cfg.p("external") / "pyro-sdis" / "import_info.json") if "external" in cfg.data["paths"] else None
    if pi:
        out.append(f"- **Pyro-SDIS** (Pyronear/SDIS, França), {pi.get('license')}: {pi.get('n_selected')} de {pi.get('n_total')} imagens "
                   f"({pi.get('n_with_smoke')} com fumaça, {pi.get('n_negatives')} falsos alarmes reais), {pi.get('n_sites')} sítios; "
                   f"agrupadas por {pi.get('grouping')}.")
    am = sorted((cfg.p("models") / "external").glob("pyronear_*.json")) if (cfg.p("models") / "external").exists() else []
    if am:
        a = read_json(am[0])
        out.append(f"- **Assistente de anotação**: `{a.get('model')}` ({a.get('license')}), usado só para sugerir caixas revisadas "
                   "manualmente; não é o detector avaliado (pode ter visto imagens HPWREN no treino).")
    prov_p = cfg.root / "data" / "metadata" / "anotacao_procedencia.yaml"
    if prov_p.exists():
        import yaml
        pv = yaml.safe_load(prov_p.read_text(encoding="utf-8")) or {}
        rg = pv.get("regras", {})
        out.append(f"- **Procedência dos rótulos HPWREN**: {len(pv.get('quadros_anotados_por_ia', []))} quadros pós-ignição "
                   f"com anotação assistida por IA ({str(rg.get('anotacao_assistida_por_ia', '')).rstrip('.')}). "
                   f"Revisão humana: {str(rg.get('revisao_humana', '—')).rstrip('.')}. Detalhes em `data/metadata/anotacao_procedencia.yaml`.")
        ac = pv.get("acrescimo_2026_12_06")
        if ac:
            out.append(f"- **Acréscimo de 06/12/2026** ({ac.get('motivo')}): {len(ac.get('quadros_com_caixa', []))} quadros com "
                       f"caixa, {len(ac.get('quadros_vazios', []))} vazios e {len(ac.get('quadros_excluidos', []))} excluídos por "
                       f"ambiguidade. Método: {str(ac.get('metodo', '')).rstrip('.')}. Revisão humana: {ac.get('revisao_humana')}.")
    tz = {m.get("target_lat") for m in metas if m.get("target_lat") is not None}
    if tz:
        out.append("- Fonte da pluma (ponto de origem do incêndio): Cal Fire, página do incidente (ver `data/metadata/videos.yaml`).")
    return out


def _load_interp(rep: Path) -> dict:
    """Textos de interpretação escritos pelo autor (report/interpretacao.yaml).
    Ficam fora do RELATORIO.md para não serem apagados quando o relatório é refeito."""
    p = rep / "interpretacao.yaml"
    if not p.exists():
        return {}
    import yaml
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def make_report(cfg, run_id: str | None = None) -> Path:
    run_id = resolve_run(cfg, run_id)
    base = cfg.p("outputs") / run_id
    rep = run_out(cfg, run_id, "report")
    interp = _load_interp(rep)

    def say(key: str, placeholder: str) -> str:
        txt = (interp.get(key) or "").strip()
        return f"**Interpretação.** {txt}\n" if txt else placeholder
    info = _rj(cfg.p("models") / base_run(run_id) / "run_info.json") or {}
    ds = cfg.p("dataset") / info.get("data_version", "")
    split_info = _rj(ds / "split_info.json") or {}
    det = _rj(base / "detection_eval" / "metrics.json") or {}
    sr = _rj(base / "superres" / "superres_results.json") or {}
    transforms = _rj(cfg.p("interim") / "transforms_log.json") or {}
    metas = load_metadata(cfg)
    P = cfg["project"]
    L: list[str] = []
    add = L.append
    A: list[str] = []  # anexos: tabelas completas e figuras extras (o corpo fica só com o essencial)
    anx = A.append

    add(f"# Detecção e análise de pluma — relatório do experimento `{run_id}`\n")
    if interp:
        add(f"_Tabelas e figuras geradas em {utc_now_iso()} por `python run.py report`; textos de interpretação "
            "escritos em `report/interpretacao.yaml`._\n")
    else:
        add(f"_Gerado automaticamente em {utc_now_iso()} por `python run.py report`. "
            "Revise e complemente as interpretações marcadas com ✍️._\n")
    if (interp.get("resumo") or "").strip():
        add("## Resumo\n")
        add(interp["resumo"].strip() + "\n")

    # 1 ---------------------------------------------------------------------
    add("## 1. Objetivo e definição de pluma\n")
    add(f"**Definição operacional adotada:** {P.get('definition', '').strip()}\n")
    if P.get("included_variations"):
        add("**Variações incluídas:** " + "; ".join(P["included_variations"]) + ".\n")
    if P.get("excluded"):
        add("**Não considerado pluma:** " + "; ".join(P["excluded"]) + ".\n")

    # 3 ---------------------------------------------------------------------
    add("## 2. Dados e metadados\n")
    rows, conds = [], []
    cond_names = {"illumination": "iluminação", "sky": "céu", "background": "fundo", "plume_color": "cor da pluma",
                  "distance": "distância", "zoom": "zoom", "tripod": "câmera fixa"}
    for m in metas:
        az, saz, azs = camera_azimuth(m)
        cc = m.get("capture_conditions") or {}
        t0 = start_time_utc(m)
        uso = "teste + análise" if m.get("analyze") else "treino/val."
        rows.append({"id": m["id"], "grupo": m.get("group") or m["id"], "uso": uso,
                     "câmera": str(m.get("camera", "")).split(",")[0],
                     "resolução": m.get("resolution", "—"),
                     "início (UTC)": t0.strftime("%Y-%m-%d %H:%M:%S") if t0 else "—",
                     "início (local)": (to_local_iso(t0, m.get("timezone")) or "—")[:19].replace("T", " "),
                     "fuso": m.get("timezone"), "± tempo (s)": m.get("time_uncertainty_s"),
                     "câmera lat, lon": f"{m.get('camera_lat')}, {m.get('camera_lon')}",
                     "± loc. (m)": m.get("location_uncertainty_m"),
                     "visada": f"{_f(az, 1)}° ± {_f(saz, 1)}° ({azs})" if az is not None
                     else f"eixo {m.get('camera_axis_azimuth_deg', '—')}° ± {_f(saz, 0)}°"})
        conds.append({"id": m["id"], **{cond_names.get(k, k): ("sim" if v is True else v) for k, v in cc.items()
                                        if k != "tripod"}, "notas": m.get("notes", "")})
    ana = [m["id"] for m in metas if m.get("analyze")]
    rows_df, conds_df = pd.DataFrame(rows), pd.DataFrame(conds).fillna("—")
    add("**Vídeo de teste e análise** (metadados completos de todas as sequências no Anexo A):\n")
    add(_table(rows_df[rows_df["id"].isin(ana)]))
    add("\n**Condições de captura** (`data/metadata/videos.yaml`):\n")
    add(_table(conds_df[conds_df["id"].isin(ana)]))
    oth = [m for m in metas if not m.get("analyze")]
    if oth:
        add(f"\nTreino e validação: {len(oth)} sequências HPWREN de outros incêndios, em "
            f"{len({m.get('group') for m in oth})} sítios de câmera diferentes dos do teste (Anexo A), mais as imagens do "
            "Pyro-SDIS. Elas incluem estruturas parecidas com pluma que não são pluma (cúmulos, névoa, pirocúmulo isolado) "
            "e os quadros anteriores à ignição como exemplos negativos.\n")
    anx("### Anexo A. Metadados, condições de captura e pré-processamento\n")
    anx(_table(rows_df))
    anx("\n**Condições de captura de todas as sequências:**\n")
    anx(_table(conds_df))
    tr = pd.DataFrame(transforms.get("transforms", []))
    if not tr.empty:
        keep = [c for c in ("video_id", "fps_video", "frame_interval_s_median", "duration_s", "extract_fps_effective", "original_size", "output_size",
                            "n_extracted", "n_auto_negative", "start_time_utc") if c in tr]
        sizes = sorted({str(s) for s in tr.get("output_size", [])})
        add(f"\n**Pré-processamento registrado** (`data/interim/transforms_log.json`): {int(tr['n_extracted'].sum())} quadros "
            f"extraídos de {len(tr)} sequências, redimensionados para 1280 px de largura ({', '.join(sizes)}), com o SHA-256 "
            "de cada original; os originais ficam intocados em `data/raw`. Tabela por sequência no Anexo A.\n")
        anx("\n**Pré-processamento por sequência** (`data/interim/transforms_log.json`):\n")
        anx(_table(tr[keep]))
    add("\nHorários armazenados em UTC (`timestamp_utc`) e no fuso original (`timestamp_local`) no manifesto "
        "`data/interim/manifest_*.csv`.\n")
    if (interp.get("dados") or "").strip():
        add(interp["dados"].strip() + "\n")
    src_lines = _sources(cfg, metas)
    if src_lines:
        add("\n**Fontes de dados e licenças:**\n")
        add("\n".join(src_lines) + "\n")

    # 4 ---------------------------------------------------------------------
    add("## 3. Divisão dos dados\n")
    add(f"Versão dos dados: **`{info.get('data_version', '—')}`** (hash de imagens + rótulos + divisão). "
        f"Estratégia: {json.dumps(split_info.get('strategy', {}), ensure_ascii=False)}.\n")
    add(f"Imagens por conjunto: {split_info.get('counts')}; com pluma: {split_info.get('with_plume')}; "
        f"descartadas no intervalo entre blocos: {split_info.get('excluded_gap', 0)}.\n")
    gps = split_info.get("groups_per_split") or {}
    for s in ("train", "val", "test"):
        gl = [str(g) for g in gps.get(s, [])]
        pyro = [g for g in gl if g.startswith("pyro_")]
        other = [g for g in gl if not g.startswith("pyro_")]
        add(f"- **{s}**: {', '.join(other) or '—'}" + (f" + {len(pyro)} sítios de câmera do Pyro-SDIS" if pyro else ""))
    add("\nQuadros de uma mesma sequência nunca são separados entre treino e teste (divisão por grupo). "
        "Detalhes: `" + cfg.rel(ds / "split_summary.csv") + "`.\n")

    # 6 ---------------------------------------------------------------------
    add("## 4. Detector YOLO\n")
    pr = info.get("params", {})
    add(f"Modelo base `{info.get('base_model')}`, Ultralytics {info.get('ultralytics')}, entrada {pr.get('imgsz')} px, "
        f"{pr.get('epochs')} épocas (paciência {pr.get('patience')}), lote {pr.get('batch')}, semente {pr.get('seed')}, "
        f"determinístico={pr.get('deterministic')}.\n")
    aug = {k: pr[k] for k in ("hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "fliplr", "flipud", "mosaic", "mixup") if k in pr}
    add(f"Aumento de dados: `{aug}` — sem rotação e sem inversão vertical, pois uma pluma invertida ou girada não é "
        "uma variação plausível; brilho/saturação e escala simulam horários e distâncias diferentes.\n")
    za = split_info.get("zoom_augment")
    if za:
        add(f"Aumento offline por **zoom digital** (só treino): {za.get('n_with_plume')} recortes com pluma + "
            f"{za.get('n_without_plume')} sem pluma, zoom de {_f(za['zoom_range'][0], 1)}× a {_f(za['zoom_range'][1], 1)}×, "
            f"recortados dos originais HPWREN em alta resolução (alvos de ocupação da caixa {za.get('targets')}); treino com "
            f"{za.get('train_total_with_augmentation')} imagens. Simula uma câmera mais próxima ou com campo de visão mais "
            "estreito (ver justificativa abaixo; exemplos no Anexo B).\n")
    sel = _rj(cfg.p("models") / "model_selection.json")
    if sel:
        # treinos anteriores podem não estar na pasta (entrega só com a execução final):
        # usa então o histórico gravado em models/historico_treinos.csv
        hp = cfg.p("models") / "historico_treinos.csv"
        hist = pd.read_csv(hp).set_index("run_id") if hp.exists() else pd.DataFrame()
        rows_sel = []
        for c in sel.get("candidatos", []):
            tm = _rj(cfg.p("outputs") / c["run_id"] / "detection_eval" / "metrics.json") or {}
            vb = ((tm.get("test") or {}).get("by_domain") or {}).get("vídeo:valley2020") or {}
            negv = (((tm.get("negatives") or {}).get("test") or {}).get("by_domain") or {}).get("vídeo:valley2020") or {}
            t_all, t_val = (tm.get("test") or {}).get("AP50"), vb.get("AP50")
            neg_s = f"{negv.get('images_with_false_detection')}/{negv.get('n_images')}" if negv else None
            if not tm and c["run_id"] in hist.index:
                h = hist.loc[c["run_id"]]
                t_all = None if pd.isna(h["teste_AP50_todos"]) else float(h["teste_AP50_todos"])
                t_val = None if pd.isna(h["teste_AP50_valley"]) else float(h["teste_AP50_valley"])
                neg_s = None if pd.isna(h["valley_negativas_det_falsa"]) else str(h["valley_negativas_det_falsa"])
            rows_sel.append({"treino": c["run_id"], "dados": c["data_version"], "modelo": c["base_model"], "entrada (px)": c["imgsz"],
                             "val mAP50": c["val_mAP50"], "val mAP50-95": c["val_mAP50_95"],
                             "teste AP50 (todos)": t_all, "teste AP50 Valley": t_val,
                             "Valley: negativas c/ det. falsa": neg_s or "não avaliado",
                             "escolhido": "✔" if c["run_id"] == sel.get("escolhido") else ""})
        add(f"\n**Treinos comparados e seleção** ({sel.get('criterio')}; `models/model_selection.json`):\n")
        add(_table(pd.DataFrame(rows_sel)))
    if (interp.get("detector") or "").strip():
        add(interp["detector"].strip() + "\n")
    if det:
        tab = []
        for s in ("val", "test"):
            if s not in det:
                continue
            d = det[s]
            k1 = next(k for k in d if k.startswith("conf_") and "val" not in k)
            k2 = next(k for k in d if k.startswith("conf_val"))
            u = det.get(f"ultralytics_{s}", {})
            tab.append({"conjunto": s, "imagens": d["n_images"], "caixas": d["n_gt_boxes"], "AP50": d["AP50"],
                        "mAP50-95 (Ultra.)": u.get("mAP50_95"), f"P@{det['threshold_default']}": d[k1]["precision"],
                        f"R@{det['threshold_default']}": d[k1]["recall"],
                        f"F1@{det['threshold_val_bestF1']} (limiar da val.)": d[k2]["f1"]})
        add(_table(pd.DataFrame(tab)))
        dom_rows = []
        for s in ("val", "test"):
            for dom, dd in ((det.get(s) or {}).get("by_domain") or {}).items():
                k1 = next((k for k in dd if k.startswith("conf_") and "val" not in k), None)
                negd = ((det.get("negatives", {}).get(s) or {}).get("by_domain") or {}).get(dom, {})
                dom_rows.append({"conjunto": s, "fonte": dom, "imagens": dd["n_images"], "caixas": dd["n_gt_boxes"],
                                 "AP50": dd["AP50"], f"P@{det['threshold_default']}": (dd.get(k1) or {}).get("precision"),
                                 f"R@{det['threshold_default']}": (dd.get(k1) or {}).get("recall"),
                                 "negativas c/ detecção falsa": f"{negd.get('images_with_false_detection', 0)}/{negd.get('n_images', 0)}"})
        if dom_rows:
            add("\n**Por fonte de dados** (o número principal do projeto é o do vídeo de teste HPWREN):\n")
            add(_table(pd.DataFrame(dom_rows)))
        neg = det.get("negatives", {})
        add(f"\nImagens negativas (estruturas semelhantes, ex. nuvens) com detecção falsa: "
            f"val {neg.get('val', {}).get('images_with_false_detection')}/{neg.get('val', {}).get('n_images')}, "
            f"teste {neg.get('test', {}).get('images_with_false_detection')}/{neg.get('test', {}).get('n_images')}.\n")
    ev = base / "detection_eval"
    add("\nAnotações × predições no teste (verde: anotação; vermelho: predição). Galeria de erros e curvas de treino no Anexo B.\n")
    add(_img(rep, ev / "galeria_test_verde=anotacao_vermelho=predicao.jpg", "teste: anotação x predição"))
    anx("### Anexo B. Detector: aumento por zoom, erros, curvas de treino e revocação por condição\n")
    anx(_img(rep, ds / "zoom_augment_preview.jpg", "exemplos de recortes por zoom digital"))
    anx(_img(rep, ev / "galeria_test_erros.jpg", "erros no teste"))
    anx(_img(rep, cfg.p("models") / base_run(run_id) / "results.png", "curvas de treino"))

    # Q1 --------------------------------------------------------------------
    add("## 5. Perguntas de pesquisa\n")
    add("### Q1. O detector identifica a pluma em diferentes condições de iluminação, distância, contraste e fundo?\n")
    cond_lab = {"brightness": "brilho médio da imagem (terços)", "contrast": "contraste global da imagem (terços)",
                "plume_bg_contrast": "contraste pluma-fundo (terços)",
                "box_rel_area": "fração da imagem ocupada pela caixa anotada (terços; tamanho aparente/distância)",
                "tag_fonte": "fonte dos dados", "tag_illumination": "iluminação", "tag_sky": "céu", "tag_background": "fundo",
                "tag_plume_color": "cor da pluma", "tag_distance": "distância câmera-pluma"}
    add(f"Revocação a IoU ≥ {cfg.section('detect').get('match_iou', 0.5)} e confiança ≥ {det.get('threshold_default')}, "
        "por caixa anotada (validação + teste). As faixas contínuas são terços da distribuição (da menor para a maior); "
        "entre parênteses, o número de caixas. Tabelas completas, com o IoU médio, e o gráfico no Anexo B.\n")
    comp = []
    for k, rows_ in (det.get("conditions") or {}).items():
        t = pd.DataFrame(rows_)
        if len(t) < 2:  # condição constante (ex.: todas as câmeras fixas): nada a comparar
            continue
        comp.append({"condição": cond_lab.get(k, k.replace("tag_", "")),
                     "revocação por faixa": "; ".join(f"{r['bin']}: {_f(r['recall'], 2)} ({int(r['n'])})" for _, r in t.iterrows())})
        anx(f"**Revocação por {cond_lab.get(k, k.replace('tag_', ''))}:**\n")
        anx(_table(t.rename(columns={"bin": "faixa", "n": "caixas", "recall": "revocação", "iou_medio": "IoU médio"})))
    if comp:
        add(_table(pd.DataFrame(comp)))
    anx(_img(rep, ev / "recall_por_condicao.png", "revocação por condição"))
    for p in sorted(ev.glob("galeria_test_video_*.jpg")):
        add(f"\nVídeo de teste (`{p.stem.replace('galeria_test_video_', '')}`), quadros com pluma espaçados no tempo — verde: "
            "anotação; vermelho: predição com confiança ≥ limiar:\n")
        add(_img(rep, p, p.stem))
    add(say("q1", "✍️ _Interpretação: compare as faixas; revocação menor com baixo contraste pluma-fundo ou em caixas "
                  "pequenas (pluma distante) indica limitação do detector nessas condições._\n"))

    # Cadeias de análise: A = caixas do YOLO (operacional); B = caixas anotadas (referência)
    chains = [("A", "caixas do YOLO (cadeia operacional)", base)]
    bvar = cfg.p("outputs") / f"{base_run(run_id)}__anotacao"
    if bvar.exists() and bvar != base:
        chains.append(("B", "caixas anotadas (referência)", bvar))
    ref = chains[-1][2]  # figuras detalhadas: cadeia de referência, se existir
    if len(chains) > 1:
        add("### Duas cadeias de análise (Q2–Q4)\n")
        add("O detector encontra a pluma em poucos quadros do vídeo de teste (Q1). Para que segmentação, rastreamento e "
            "comparação com o vento não fiquem limitados pelos erros do detector, a análise foi feita duas vezes, com os "
            "mesmos parâmetros: **A** usa como prompt do SAM a caixa do YOLO (o fluxo automático pedido no enunciado); "
            "**B** usa a caixa anotada (referência que isola as etapas seguintes). Saídas: `outputs/<run>/` (A) e "
            "`outputs/<run>__anotacao/` (B).\n")

    def _load(b):
        rd = lambda p: pd.read_csv(p) if p.exists() else pd.DataFrame()  # noqa: E731
        return dict(segs=rd(b / "segmentation" / "segments.csv"), feats=rd(b / "features" / "features.csv"),
                    review=rd(b / "segmentation" / "review.csv"), trk=_rj(b / "tracking" / "tracking_summary.json") or {},
                    wnd=_rj(b / "wind" / "wind_comparison.json") or {}, wsum=_rj(b / "wind" / "wind_summary_by_level.json") or {})
    C = {k: _load(b) for k, _, b in chains}

    # Q2 --------------------------------------------------------------------
    add("### Q2. A segmentação representa de maneira consistente a forma visível da pluma?\n")
    rows_q2 = []
    for k, lab, b in chains:
        s_, f_, r_ = C[k]["segs"], C[k]["feats"], C[k]["review"]
        if s_.empty:
            continue
        st = r_["status"].value_counts().to_dict() if not r_.empty else {}
        rows_q2.append({"cadeia": f"{k}: {lab}", "máscaras": len(s_), "estabilidade média": s_["stability"].mean(),
                        "estab. mediana": s_["stability"].median(), "QC ok (%)": 100 * s_["qc_pass"].mean(),
                        "revisadas": len(r_), "aceitas": st.get("accepted", 0), "refeitas": st.get("revised", 0),
                        "rejeitadas": st.get("rejected", 0),
                        "IoU auto×final": r_["iou_auto_vs_final"].mean() if not r_.empty else None,
                        "validadas p/ atributos": int(f_["validated"].sum()) if "validated" in f_ else None})
    if rows_q2:
        add(f"Máscaras do SAM (`{cfg.section('sam').get('model')}`), prompt = caixa expandida em "
            f"{cfg.section('sam').get('box_margin')}; estabilidade = IoU médio entre a máscara base e as obtidas com 4 caixas "
            f"perturbadas (±{cfg.section('sam').get('jitter')}) e com caixa + ponto central.\n")
        add(_table(pd.DataFrame(rows_q2)))
        def _who(x):
            x = str(x) if isinstance(x, str) else "autor (janela interativa)"
            return "assistente de IA (Claude)" if "Claude" in x else x
        partes = []
        for k, _, _ in chains:
            r_ = C[k]["review"]
            if r_.empty:
                continue
            quem = (r_["reviewer"] if "reviewer" in r_ else pd.Series([None] * len(r_))).map(_who).value_counts()
            partes.append(f"cadeia {k}: " + ", ".join(f"{n} por {q}" for q, n in quem.items()))
        if partes:
            add("\nQuem revisou: " + "; ".join(partes) + ". Critério e decisões do assistente em "
                "`segmentation/review_decisions*.yaml`; todas as decisões em `segmentation/review.csv`.\n")
        cons = []
        for k, _, _ in chains:
            for v, s in C[k]["trk"].items():
                cons.append({"cadeia": k, "vídeo": v, "IoU máscaras consecutivas": s.get("mask_iou_consecutive_mean"),
                             "CV da área": s.get("area_cv"), "observações": s.get("n_observed_main")})
        if cons:
            add("**Consistência temporal da forma** (pluma principal rastreada):\n")
            add(_table(pd.DataFrame(cons)))
    rref = C[chains[-1][0]]["review"]
    final_rev = set(rref.loc[rref["status"] == "revised", "seg_id"]) if not rref.empty else set()
    rov = [p for p in sorted((ref / "segmentation" / "review_overlays").glob("*.jpg")) if p.stem in final_rev]
    anx("### Anexo C. Máscaras: revisões e exemplos\n")
    if rov:
        # no corpo, um exemplo por câmera; as demais no anexo
        main_rov = [p for v in ("lp_n", "sm_e", "pi_w") for p in [q for q in rov if v in q.name][:1]]
        add("\nExemplos de máscaras refeitas na revisão (esquerda: proposta automática; direita: revisada; pontos verde = "
            "positivo, vermelho = negativo). As demais estão no Anexo C:\n")
        add("".join(_img(rep, p, p.stem) for p in main_rov))
        rest = [p for p in rov if p not in main_rov]
        if rest:
            anx("Demais máscaras refeitas na cadeia de referência (esquerda: automática; direita: revisada):\n")
            anx("".join(_img(rep, p, p.stem) for p in rest))
    ov = sorted((ref / "segmentation" / "overlays").glob("*.jpg"))
    pick = [p for v in ("lp_n", "pi_w", "sm_e") for p in [q for q in ov if v in q.name][-1:]]
    if pick:
        anx("\nExemplos de máscaras no fim da sequência (imagem | máscara | sobreposição):\n")
        anx("".join(_img(rep, p, p.stem) for p in pick))
    add(say("q2", "✍️ _Interpretação: bordas difusas e baixo contraste reduzem a estabilidade; observe nos overlays se o "
                  "SAM inclui céu/nuvem ou corta a fumaça rala._\n"))

    # Q3 --------------------------------------------------------------------
    add("### Q3. Como a área aparente, a orientação e o centroide variam entre imagens consecutivas?\n")
    rows_q3 = []
    for k, _, _ in chains:
        for v, s in C[k]["trk"].items():
            rows_q3.append({"cadeia": k, "vídeo": v, "quadros": s.get("n_frames"), "c/ pluma (anot.)": s.get("n_frames_plume_annot"),
                            "observados": s.get("n_observed_main"), "cobertura dos c/ pluma": s.get("coverage_plume_frames"),
                            "lacunas longas": s.get("n_long_gaps"), "área média (px)": s.get("area_px_mean"),
                            "CV área": s.get("area_cv"), "inclinação média (°)": s.get("tilt_mean_deg"),
                            "desvio incl. (°)": s.get("tilt_std_deg"), "Δu médio (px/s)": s.get("du_mean_px_s"),
                            "Δv médio (px/s)": s.get("dv_mean_px_s"), "direção líquida na imagem (°)": s.get("net_direction_img_deg")})
    if rows_q3:
        add(_table(pd.DataFrame(rows_q3)))
        add("\nConvenções: inclinação = ângulo do eixo principal da máscara com a vertical (+ = topo para a direita da "
            "imagem); Δu > 0 = centroide para a direita; Δv > 0 = para baixo; direção na imagem: 0° = direita, 90° = para "
            "cima. Medidas em **pixels** (projeção na imagem). Δc = c(t+1) − c(t) é deslocamento aparente, não velocidade "
            "física. Lacunas maiores que o intervalo máximo não são interpoladas (`tracking/gaps.csv`).\n")
        attr = []
        for v in C[chains[-1][0]]["trk"]:
            tp = ref / "tracking" / f"timeseries_{v}.csv"
            if not tp.exists():
                continue
            ts = pd.read_csv(tp)
            ts = ts[ts["main_track"].astype(bool)].dropna(subset=["area_px"]).sort_values("frame_idx")
            if len(ts) < 6:
                continue
            for nome, part in (("início (3 primeiras obs.)", ts.head(3)), ("fim (3 últimas obs.)", ts.tail(3))):
                md = part.median(numeric_only=True)
                attr.append({"vídeo": v, "momento": nome,
                             "horário (UTC)": f"{part['timestamp_utc'].iloc[0][11:16]}–{part['timestamp_utc'].iloc[-1][11:16]}",
                             "área (px)": md["area_px"], "largura (px)": md["width_px"], "altura (px)": md["height_px"],
                             "razão largura/altura": md["aspect_w_h"],
                             "centroide (u, v) px": f"({md['centroid_u']:.0f}, {md['centroid_v']:.0f})",
                             "orientação (° da vertical)": md["tilt_from_vertical_deg"],
                             "fração da imagem (%)": 100 * md["image_fraction"],
                             "altura aprox. (km)": md.get("height_m_aprox", float("nan")) / 1000})
        if attr:
            add("**Atributos visuais da máscara validada** (cadeia de referência; medianas das 3 primeiras e das 3 últimas "
                "observações da pluma principal; série completa em `tracking/timeseries_*.csv`). Largura e altura são as do "
                "retângulo que envolve a máscara. A altura em km é só uma ordem de grandeza (pinhole, distância até a fonte, "
                "sem calibração da lente):\n")
            add(_table(pd.DataFrame(attr)))
        vids = list(C[chains[-1][0]]["trk"])
        if vids:
            add(f"\nSérie temporal da pluma principal em `{vids[0]}` (cadeia de referência). As séries das outras câmeras e "
                "as trajetórias do centroide desenhadas sobre a imagem estão no Anexo D.\n")
            add(_img(rep, ref / "tracking" / f"serie_temporal_{vids[0]}.png", f"série {vids[0]}"))
        anx("### Anexo D. Séries temporais e trajetórias do centroide\n")
        for i, v in enumerate(vids):
            if i:
                anx(_img(rep, ref / "tracking" / f"serie_temporal_{v}.png", f"série {v}"))
            anx(_img(rep, ref / "tracking" / f"trajetoria_{v}.jpg", f"trajetória {v}"))
    add(say("q3", "✍️ _Interpretação._\n"))

    # Q4 --------------------------------------------------------------------
    add("### Q4. A direção de deslocamento observada é compatível com o vento associado ao local e horário?\n")
    wnd = C[chains[-1][0]]["wnd"]
    anx("### Anexo E. Vento × imagem por câmera (cadeia de referência)\n")
    short = lambda s: str(s).split(" (")[0]  # noqa: E731
    if wnd:
        add("A comparação usa só a componente do vento perpendicular à linha de visada (w_lat), que é a única que desloca "
            "a pluma para os lados na imagem; w_lat > 0 empurra para a direita. A linha de visada vem do rumo câmera → origem "
            "do fogo e foi conferida com o azimute da base da pluma medido no pixel.\n")
        geo = []
        for v, r in wnd.items():
            gc = r.get("geometry_check") or {}
            geo.append({"vídeo": v, "linha de visada (°)": f"{_f(r['camera_azimuth_deg'], 1)} ± {_f(r['azimuth_uncertainty_deg'], 1)}",
                        "direita da imagem (°)": _f(r["image_right_azimuth_deg"], 0),
                        "azimute pelo pixel (°)": _f(gc.get("azimuth_from_pixel_deg"), 1) if gc else "—",
                        "diferença (°)": _f(gc.get("difference_deg"), 1) if gc else "—"})
        add(_table(pd.DataFrame(geo)))
        piv = {}
        for v, r in wnd.items():
            for lev, Lv in r["levels"].items():
                piv.setdefault(lev, {"nível": lev})[v] = (f"w_lat {_f(Lv['w_lat_ms'], 1)} m/s → "
                                                          f"{short(r['verdicts'][lev]['lean_du_px'])}")
        add("\n**Inclinação da pluma × vento por nível e câmera** (cadeia de referência; detalhes, incerteza do azimute e "
            "deslocamento do centroide no Anexo E):\n")
        add(_table(pd.DataFrame(list(piv.values()))))
    for v, r in wnd.items():
        anx(f"**{v}** — linha de visada câmera→pluma {_f(r['camera_azimuth_deg'], 1)}° ± {_f(r['azimuth_uncertainty_deg'], 1)}° "
            f"({r['azimuth_source']}); direita da imagem = {_f(r['image_right_azimuth_deg'], 0)}°.\n")
        gc = r.get("geometry_check")
        if gc:
            anx(f"Verificação da georreferência: o azimute da base da pluma estimado pelo pixel (eixo {gc['axis_azimuth_deg']}°, "
                f"HFOV {gc['hfov_deg']}°, modelo pinhole) é {_f(gc['azimuth_from_pixel_deg'], 1)}°, contra "
                f"{_f(gc['azimuth_from_coordinates_deg'], 1)}° pelas coordenadas (diferença {_f(gc['difference_deg'], 1)}°; "
                "inclui a distorção da lente grande-angular e a incerteza do eixo).\n")
        tab = []
        for lev, Lv in r["levels"].items():
            tab.append({"nível": lev, "vel. (m/s)": Lv["speed_ms"], "de (°)": Lv["dir_from_deg"],
                        "w_lat (m/s)": Lv["w_lat_ms"], "w_los (m/s)": Lv["w_los_ms"],
                        "w_lat c/ incerteza az.": str([round(x, 2) for x in Lv["w_lat_range_az_unc"]]),
                        "centroide": r["verdicts"][lev]["centroid_du_px_s"], "inclinação": r["verdicts"][lev]["lean_du_px"],
                        "concord. quadro a quadro": r["verdicts"][lev].get("frame_sign_agreement")})
        anx(_table(pd.DataFrame(tab)))
        o = r["observed"]
        ci = lambda c: "—" if not c else f"[{c[0]:.2f}, {c[1]:.2f}]"  # noqa: E731
        anx(f"\nObservado: Δu/Δt médio {_f(o['centroid_du_px_s'].get('mean'), 2)} px/s (IC95 bootstrap {ci(o['centroid_du_px_s'].get('ci95_mean'))}); "
            f"inclinação base→centroide média {_f(o['lean_du_px'].get('mean'), 1)} px (IC95 {ci(o['lean_du_px'].get('ci95_mean'))}). "
            "Valores positivos = para a direita da imagem.\n")
        anx(_img(rep, ref / "wind" / f"vento_vs_deslocamento_{v}.png", f"vento x deslocamento {v}"))
    if wnd:
        bus = [ref / "wind" / f"bussola_{v}.png" for v in wnd if (ref / "wind" / f"bussola_{v}.png").exists()]
        if bus:
            ims = [imread(p) for p in bus]
            hh = min(i.shape[0] for i in ims)
            ims = [cv2.resize(i, (int(i.shape[1] * hh / i.shape[0]), hh)) for i in ims]
            imwrite(rep / "bussolas_vistas.png", np.hstack(ims))
            add("\nBússolas (da esquerda para a direita: " + ", ".join(wnd) + "): vento ERA5 por nível e direções "
                "da direita e da esquerda da imagem em cada câmera.\n")
            add(_img(rep, rep / "bussolas_vistas.png", "bússolas das três vistas"))
    rows_s = {}
    for k, _, _ in chains:
        for lev, d in C[k]["wsum"].items():
            r_ = rows_s.setdefault(lev, {"nível": lev})
            r_[f"inclinação ({k})"] = "/".join(str(d["lean_du_px"][x]) for x in ("compatível", "incompatível", "inconclusivo"))
            r_[f"centroide ({k})"] = "/".join(str(d["centroid_du_px_s"][x]) for x in ("compatível", "incompatível", "inconclusivo"))
    rows_s = list(rows_s.values())
    if rows_s:
        add("**Resumo entre as vistas** (número de câmeras compatível/incompatível/inconclusivo; A = caixas do detector, "
            "B = caixas anotadas; o mesmo evento visto de direções diferentes projeta o vento de formas diferentes, então "
            "concordância entre vistas é um teste mais forte que uma vista só):\n")
        add(_table(pd.DataFrame(rows_s)))
    if not wnd:
        add("_Comparação não disponível (rode `era5` e `wind`; requer horário, coordenadas e azimute da câmera)._\n")
    add("Distinção explícita: (i) deslocamento aparente na imagem (px); (ii) vento ERA5 em escala de grade (~28 km, 1 h); "
        "(iii) nenhuma trajetória foi prevista — isso exigiria modelo físico, condições iniciais e validação independente. "
        "Compatibilidade de direção é evidência de associação possível, não de causalidade.\n")
    era = [read_json(cfg.p("era5") / f"era5_info_{m['id']}.json") for m in metas
           if (cfg.p("era5") / f"era5_info_{m['id']}.json").exists()]
    if era:
        e0 = era[0]
        add("\n**Dados ERA5 usados** (`data/era5/`):\n")
        add(f"- Fonte: `{e0.get('source')}`; produto: {e0.get('product')}.")
        add(f"- Variáveis: {', '.join(map(str, e0.get('variables', [])))}; níveis de pressão: {(str(e0.get('pressure_levels_hPa')) + ' hPa') if e0.get('pressure_levels_hPa') else 'nenhum (apenas superfície: 2 m, 10 m e 100 m)'}.")
        add(f"- Resolução: {e0.get('spatial_resolution')} no espaço, {e0.get('temporal_resolution')} no tempo.")
        add(f"- Associação: espacial = {e0.get('spatial_method')}; temporal = {e0.get('temporal_method')}.")
        add(f"- Unidades: {', '.join(f'{k} [{v}]' for k, v in (e0.get('units') or {}).items())}.")
        add(f"- Convenção: {e0.get('conventions')}.")
        add(f"- Ressalva: {e0.get('caveat')}")
        bl = sorted({lv for e in era for lv in (e.get("levels_below_ground_hPa") or [])})
        if bl:
            add(f"- Níveis abaixo do terreno no ponto (pressão à superfície menor que o nível; valores extrapolados), "
                f"ignorados na comparação: {bl} hPa.")
        add("")
        add(_table(pd.DataFrame([{
            "vídeo": e.get("video_id"), "período UTC": " → ".join(e.get("period_utc", [])),
            "ponto": f"{e.get('point', {}).get('reference')} ({e.get('point', {}).get('lat')}, {e.get('point', {}).get('lon')})",
            "incerteza ponto (m)": e.get("point", {}).get("uncertainty_m"),
            "célula da grade": str(e.get("nearest_grid_cell")),
            "dist. até célula (m)": e.get("distance_point_to_grid_cell_m"), "quadros": e.get("n_frames")} for e in era])))
    add(say("q4", "✍️ _Interpretação._\n"))
    if (interp.get("modelo_fisico") or "").strip():
        add("#### Relação com o modelo de pluma gaussiana\n")
        add(interp["modelo_fisico"].strip() + "\n")

    # Q5 --------------------------------------------------------------------
    add("### Q5. A super-resolução melhora a detecção ou a segmentação em baixa resolução sem introduzir erros relevantes?\n")
    if sr:
        add(f"Imagens de teste ({sr['n_images']}, {sr['n_with_plume']} com pluma) reduzidas {sr['factor']}× e reampliadas.\n")
        add(_table(pd.DataFrame(sr["methods"]).T.reset_index().rename(columns={"index": "método", "precision": "precisão", "recall": "revocação"})))
        add(_img(rep, base / "superres" / "superres_resumo.png", "resumo super-resolução"))
        comps = sorted((base / "superres").glob("comparacao_*.jpg"))
        vid_c = [p for p in comps if not p.stem.startswith("comparacao_pyro")]
        sel_c = vid_c[:2] + [p for p in comps if p not in vid_c][:1]
        if sel_c:
            add(_img(rep, sel_c[0], sel_c[0].stem))
            if len(sel_c) > 1:
                anx("### Anexo F. Super-resolução: outras comparações\n")
                for p in sel_c[1:]:
                    anx(_img(rep, p, p.stem))
        add("Figura: recorte em volta da pluma no original e em cada método, com o contorno da máscara do SAM "
            "(amarelo), seguido do mapa |método − original| ×4 (outras comparações no Anexo F).\n")
        add("Leitura: compare cada método de SR com a **bicúbica** (mesma informação de entrada). `edge_ratio_plume` > 1 "
            "indica mais detalhe de alta frequência que o original, ou seja, textura inventada; `sam_iou_vs_original` mede "
            "o quanto a máscara se afasta da obtida na imagem original.\n")
        add(say("q5", "✍️ _Interpretação._\n"))

    # Limitações ------------------------------------------------------------
    add("## 6. Incertezas e limitações\n")
    add("- **Resolução**: atributos em pixels dependem da distância e do zoom; plumas distantes ocupam poucos pixels e têm bordas difusas.")
    uniq = lambda k: ", ".join(sorted({str(m.get(k)) for m in metas if m.get(k) is not None})) or "não informada"  # noqa: E731
    add(f"- **Geolocalização**: incerteza da posição da câmera ±{uniq('location_uncertainty_m')} m; azimute da câmera "
        f"±{uniq('azimuth_uncertainty_deg')}°, propagado para w_lat (coluna 'w_lat c/ incerteza az.' no Anexo E).")
    add(f"- **Tempo**: incerteza do relógio de {uniq('time_uncertainty_s')} s, desprezível frente à resolução horária do ERA5.")
    add("- **Escala meteorológica**: o ERA5 (~28 km, 1 h) não representa rajadas nem efeitos locais (prédios, relevo); o vento "
        "a 10 m pode diferir do vento na altura da pluma — por isso são comparados vários níveis.")
    add("- **Perspectiva**: só a componente lateral do vento é observável; deslocamento na linha de visada é invisível.")
    add("- **Máscaras**: propostas do SAM; somente máscaras validadas (revisão manual ou QC) entram nos atributos.")
    add("- **Generalização**: as métricas valem para os cenários do conjunto de teste; poucos vídeos implicam intervalos de confiança largos.")
    for item in interp.get("limitacoes") or []:
        add(f"- {item.strip()}")
    add("")

    # Reprodutibilidade -----------------------------------------------------
    add("## 7. Reprodutibilidade\n")
    import hashlib
    code_files = [cfg.root / "run.py", *sorted((cfg.root / "pluma").glob("*.py"))]
    hcode = hashlib.sha256()
    for p in code_files:
        hcode.update(p.name.encode())
        hcode.update(p.read_bytes().replace(b"\r\n", b"\n"))
    add(f"- Código: `run.py` + `pluma/*.py` (SHA-256 do conteúdo `{hcode.hexdigest()[:12]}`); configuração "
        f"`{cfg.rel(cfg.path)}` (sha {cfg.sha}).")
    add(f"- Ambiente: `{env_info()}`.")
    add(f"- Dados: versão `{info.get('data_version')}`; pesos `{info.get('weights')}`; previsões em `outputs/{run_id}/`.")
    add("- Registro de todas as etapas: `experiments/registry.jsonl`.")
    add("- Para repetir: `python run.py fetch && python run.py extract && python run.py split && python run.py train "
        "&& python run.py evaluate && python run.py analyze` (rótulos versionados em `data/labels/`).\n")

    if (interp.get("conclusao") or "").strip():
        add("## 8. Conclusões\n")
        add(interp["conclusao"].strip() + "\n")

    if any(a.strip() for a in A):
        add("## Anexos\n")
        add("Tabelas completas e figuras complementares das seções 2 a 5. Os números citados no texto vêm destas tabelas "
            "e dos arquivos indicados em cada uma.\n")
        L.extend(A)

    path = rep / "RELATORIO.md"
    path.write_text("\n".join(L), encoding="utf-8")
    print(f"Relatório: {cfg.rel(path)}")
    return path
