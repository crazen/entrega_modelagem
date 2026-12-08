"""Ponto de entrada único do pipeline de detecção e análise de pluma.

Uso:  python run.py <etapa> [opções]        (python run.py -h para ajuda)

Fluxo com dados reais (ver README):
  fetch        baixa os dados públicos (HPWREN FIgLib, Pyro-SDIS, cadastro de câmeras, modelo assistente)
  extract      extrai quadros dos vídeos/sequências descritos em data/metadata/videos.yaml (+ UTC)
  preannotate  sugestões de caixas (--assistant: modelo Pyronear; ou um treino anterior)
  annotate     anota/corrige caixas da pluma (janela interativa)
  split        divide treino/val/teste por vídeo e congela uma versão dos dados
  train        treina o YOLO
  evaluate     métricas no val/teste, análise por condição, galerias
  analyze      predict -> segment -> features -> track -> era5 -> wind -> superres -> report -> export
  review       revisão das máscaras do SAM (janela, ou --from-file decisoes.yaml); depois `analyze --from features`
  export       relatório em HTML autocontido e PDF (Chrome/Edge headless)

  pack         gera pluma_colab.zip (código + rótulos + metadados) para o Google Colab
  demo         gera vídeos sintéticos e roda TUDO (teste de ponta a ponta)
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
for _s in (sys.stdout, sys.stderr):  # acentos/setas no console do Windows
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ANALYSIS = ["predict", "segment", "features", "track", "era5", "wind", "superres", "report", "export"]


def step(cfg, name: str, args) -> None:
    t0 = time.time()
    print(f"\n=== {name} ===")
    run = getattr(args, "run", None)
    if name == "pack":
        from pluma.pack import make_pack
        make_pack(cfg, args.out, args.with_data)
    elif name == "fetch":
        from pluma.datasets import fetch
        fetch(cfg, args.what)
    elif name == "extract":
        from pluma.preprocess import extract_all
        extract_all(cfg, args.only)
    elif name == "import-external":
        from pluma.preprocess import import_external
        cmap = {int(a): int(b) for a, b in (p.split(":") for p in args.class_map.split(","))}
        import_external(cfg, args.src, args.name, cmap, args.max_images)
    elif name == "annotate":
        from pluma.annotate import annotate
        annotate(cfg, args.video, args.step, args.only_missing, args.include_external)
    elif name == "preannotate":
        from pluma.annotate import preannotate
        from pluma.utils import resolve_run, weights_path
        if args.assistant:
            from pluma.datasets import fetch_assistant_model
            ac = cfg.section("datasets").get("assistant_model", {})
            preannotate(cfg, str(fetch_assistant_model(cfg)), args.conf or float(ac.get("conf", 0.15)), args.video,
                        args.imgsz or int(ac.get("imgsz", 1024)))
        else:
            preannotate(cfg, args.weights or str(weights_path(cfg, resolve_run(cfg, run))), args.conf or 0.25,
                        args.video, args.imgsz)
    elif name == "split":
        from pluma.split import make_split
        make_split(cfg)
    elif name == "train":
        from pluma.detect import train
        train(cfg, epochs=args.epochs, model=getattr(args, "model", None), imgsz=getattr(args, "imgsz", None),
              batch=getattr(args, "batch", None))
    elif name == "select":
        from pluma.detect import select_model
        select_model(cfg, args.runs)
    elif name == "evaluate":
        from pluma.detect import evaluate
        evaluate(cfg, run)
    elif name == "predict":
        from pluma.detect import predict_frames
        predict_frames(cfg, run)
    elif name == "segment":
        from pluma.segment import segment_frames
        segment_frames(cfg, run)
    elif name == "review":
        if getattr(args, "from_file", None):
            from pluma.review import review_from_file
            review_from_file(cfg, run, args.from_file)
        else:
            from pluma.review import review
            review(cfg, run, args.step, not args.all, args.qc_fail)
    elif name == "features":
        from pluma.features import compute_features
        compute_features(cfg, run)
    elif name == "track":
        from pluma.tracking import track
        track(cfg, run)
    elif name == "era5":
        from pluma.era5 import fetch_era5
        fetch_era5(cfg, getattr(args, "source", None))
    elif name == "wind":
        from pluma.wind import compare_wind
        compare_wind(cfg, run)
    elif name == "superres":
        from pluma.superres import evaluate_superres
        evaluate_superres(cfg, run)
    elif name == "report":
        from pluma.report import make_report
        make_report(cfg, run)
    elif name == "export":
        from pluma.export import export_report
        export_report(cfg, run)
    print(f"--- {name} concluído em {time.time() - t0:.1f} s")


def analyze(cfg, run: str | None, start: str, skip: list, prompts: str) -> None:
    """Etapas de análise. `prompts`:
      yolo      caixas do detector -> outputs/<run>/ (cadeia operacional)
      anotacao  caixas anotadas    -> outputs/<run>__anotacao/ (referência, isola os erros do detector)
      ambos     as duas; o relatório de <run> traz as duas cadeias lado a lado.
    ERA5 é baixado uma vez; super-resolução não depende das caixas de análise."""
    from pluma.utils import resolve_run
    base = resolve_run(cfg, run).split("__")[0]
    ids = {"yolo": [base], "anotacao": [base + "__anotacao"], "ambos": [base + "__anotacao", base]}[prompts]
    steps = [s for s in ANALYSIS[ANALYSIS.index(start):] if s not in skip]
    era_done = False
    for rid in ids:
        print(f"\n##### análise {rid} (prompts: {'anotação' if rid.endswith('__anotacao') else 'YOLO'}) #####")
        for s in steps:
            if s == "era5":
                if era_done:
                    continue
                era_done = True
            if prompts == "ambos" and rid != base and s in ("superres", "report", "export"):
                continue
            step(cfg, s, argparse.Namespace(run=rid, source=None))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config" / "config.yaml"))
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("fetch", help="baixa os dados públicos do projeto")
    p.add_argument("what", nargs="*", metavar="{all,sites,figlib,pyro,model}",
                   help="o que baixar (padrão: all)")
    p = sub.add_parser("pack", help="gera pluma_colab.zip para rodar no Google Colab")
    p.add_argument("--out")
    p.add_argument("--with-data", action="store_true", help="inclui imagens FIgLib e parquet do Pyro-SDIS (~410 MB)")
    p = sub.add_parser("extract", help="extrai quadros dos vídeos")
    p.add_argument("--only", nargs="*", help="ids de vídeo a (re)extrair")
    p = sub.add_parser("import-external", help="importa conjunto público no formato YOLO")
    p.add_argument("--src", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--class-map", required=True, help="classes de origem -> 0, ex.: '0:0' ou '1:0'")
    p.add_argument("--max-images", type=int)
    p = sub.add_parser("annotate", help="anotação interativa de caixas")
    p.add_argument("--video")
    p.add_argument("--step", type=int, default=1, help="anota 1 a cada N quadros")
    p.add_argument("--only-missing", action="store_true")
    p.add_argument("--include-external", action="store_true")
    p = sub.add_parser("preannotate", help="sugestões de caixas com um modelo")
    p.add_argument("--assistant", action="store_true", help="usa o detector Pyronear (só como sugestão)")
    p.add_argument("--weights")
    p.add_argument("--run")
    p.add_argument("--conf", type=float)
    p.add_argument("--imgsz", type=int)
    p.add_argument("--video")
    sub.add_parser("split", help="divide e versiona os dados")
    p = sub.add_parser("train", help="treina o YOLO")
    p.add_argument("--epochs", type=int)
    p.add_argument("--model", help="pesos de partida (padrão: yolo.model da config)")
    p.add_argument("--imgsz", type=int, help="resolução de entrada (padrão: yolo.imgsz)")
    p.add_argument("--batch", type=int, help="tamanho do lote (padrão: yolo.batch)")
    p = sub.add_parser("select", help="escolhe entre treinos pelo mAP50 na validação")
    p.add_argument("runs", nargs="+", help="run_ids em models/")
    for name in ("evaluate", "predict", "segment", "features", "track", "wind", "superres", "report", "export"):
        sub.add_parser(name).add_argument("--run", help="run_id (padrão: último treino)")
    p = sub.add_parser("era5", help="baixa/associa ERA5")
    p.add_argument("--source", choices=["auto", "cds", "openmeteo"])
    p = sub.add_parser("review", help="revisão manual das máscaras")
    p.add_argument("--run")
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--all", action="store_true", help="inclui as já revisadas")
    p.add_argument("--qc-fail", action="store_true", help="só as que falharam no QC")
    p.add_argument("--from-file", help="aplica decisões de um YAML (sem janela); ver pluma/review.py::review_from_file")
    p = sub.add_parser("analyze", help="predict -> ... -> report")
    p.add_argument("--run")
    p.add_argument("--from", dest="start", choices=ANALYSIS, default="predict")
    p.add_argument("--skip", nargs="*", default=[], choices=ANALYSIS)
    p.add_argument("--prompts", choices=["ambos", "yolo", "anotacao"], default="ambos",
                   help="caixas usadas como prompt do SAM: do detector, anotadas (referência) ou ambas (padrão)")
    p = sub.add_parser("all", help="split -> train -> evaluate -> analyze")
    p.add_argument("--epochs", type=int)
    p.add_argument("--skip", nargs="*", default=[], choices=ANALYSIS)
    p = sub.add_parser("demo", help="pipeline completo com vídeos sintéticos")
    p.add_argument("--skip", nargs="*", default=[], choices=ANALYSIS)

    args = ap.parse_args()
    from pluma.config import Config

    if args.cmd == "demo":
        from pluma.demo import setup_demo, write_demo_labels
        print("=== demo: gerando dados sintéticos em demo_workspace/ ===")
        cfg = Config(setup_demo(ROOT))
        os.chdir(cfg.root)
        step(cfg, "extract", argparse.Namespace(only=None))
        write_demo_labels(cfg)
        for s in ["split", "train", "evaluate"]:
            step(cfg, s, argparse.Namespace(epochs=None, run=None))
        for s in ANALYSIS:
            if s not in args.skip:
                step(cfg, s, argparse.Namespace(run=None, source=None))
        print("\nDemo concluída. Relatório em demo_workspace/outputs/<run>/report/RELATORIO.md")
        return

    cfg = Config(args.config)
    os.chdir(cfg.root)  # caminhos relativos ASCII evitam problemas do OpenCV com acentos no Windows
    if args.cmd == "analyze":
        analyze(cfg, args.run, args.start, args.skip, args.prompts)
    elif args.cmd == "all":
        for s in ["split", "train", "evaluate"]:
            step(cfg, s, argparse.Namespace(epochs=args.epochs, run=None))
        analyze(cfg, None, "predict", args.skip, "ambos")
    else:
        step(cfg, args.cmd, args)


if __name__ == "__main__":
    main()
