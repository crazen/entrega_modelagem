# Detecção e análise de pluma — YOLO + SAM + super-resolução + ERA5

Projeto final de **Modelagem Computacional** (Profa. Raquel Lobosco). Continua a atividade anterior
([pluma_mc](https://github.com/crazen/pluma_mc), segmentação com SAM) e cobre o fluxo completo:

```
vídeo + metadados ─► extração/pré-processamento ─► anotação ─► divisão por vídeo ─► YOLO
      │                                                                              │
      │                       ┌──────────────── caixas ◄─────────────────────────────┘
      ▼                       ▼
 horário UTC + GPS      SAM (prompt = caixa) ─► revisão ─► atributos ─► rastreamento / Δc
      │                                                                     │
      └──────► ERA5 (u, v, T, UR, precip.) ────────────────► vento lateral × deslocamento
                                         super-resolução: com × sem, no teste independente
```

## Onde cada item do enunciado é atendido

| Seção do enunciado | Implementação | Saídas principais |
|---|---|---|
| 1. Definição de pluma | `config/config.yaml` → `project.definition` | relatório §1 |
| 3.1 Vídeo documentado, exemplos negativos | `data/metadata/videos.yaml` (HPWREN FIgLib, Valley Fire), `pluma/datasets.py` (`fetch`); negativos pré-ignição e falsos alarmes do Pyro-SDIS | manifesto, `data/raw/figlib/*.download.json` |
| 3.2 Metadados geográficos e temporais (UTC + fuso, incerteza) | `pluma/metadata.py`, `pluma/preprocess.py` | `data/interim/manifest_videos.csv` |
| 4. Divisão por sequência/local/data | `pluma/split.py` (grupos inteiros; blocos temporais com intervalo descartado se houver poucos vídeos) | `data/dataset/<versão>/split.csv` |
| 5. Pré-processamento registrado, originais preservados | `pluma/preprocess.py` | `data/interim/transforms_log.json` |
| 5. Super-resolução (com × sem, artefatos) | `pluma/superres.py` | `outputs/<run>/superres/` |
| 6. YOLO (versão, resolução, épocas, sementes, aumento de dados) | `pluma/detect.py`, zoom digital em `pluma/split.py` | `models/<run>/`, `run_info.json` |
| 6. Escolha entre treinos só pela validação | `pluma/detect.py::select_model` (`run.py select`) | `models/model_selection.json` |
| 6. Anotações × predições | `pluma/detect.py::evaluate` | `galeria_*`, `recall_por_condicao.png` |
| 7. SAM a partir das caixas, revisão, atributos | `pluma/segment.py`, `pluma/review.py` (janela ou `--from-file`), `pluma/features.py` | `segments.csv`, `review_decisions*.yaml`, `review.csv`, `features.csv` |
| 7–9. Mesma análise com caixas do YOLO e com caixas anotadas | `run.py analyze --prompts ambos` | `outputs/<run>/` e `outputs/<run>__anotacao/` |
| 8. Associação temporal, lacunas, Δc | `pluma/tracking.py` | `timeseries_*.csv`, `gaps.csv`, gráficos |
| 9. ERA5 (produto, variáveis, unidades, níveis, resoluções, método) | `pluma/era5.py` | `data/era5/era5_frames_*.csv`, `era5_info_*.json` |
| 9. Vento × deslocamento (convenções, perspectiva, níveis) | `pluma/wind.py` | `bussola_*.png`, `wind_comparison.json` |
| 2. Perguntas Q1–Q5 | `pluma/report.py` + textos em `outputs/<run>/report/interpretacao.yaml`; `pluma/export.py` | `RELATORIO.md`, `RELATORIO.html`, `RELATORIO.pdf` |
| 10. Reprodutibilidade | `experiments/registry.jsonl`, versões de dados/pesos por hash | registro + relatório §7 |

## 1. Instalação (Windows)

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1     # cria .venv e instala tudo (CPU)
.\.venv\Scripts\Activate.ps1
```

> O experimento final rodou numa máquina com GPU (RTX 4070, 12 GB; 16 GB de RAM), com `setup.ps1 -Cuda`
> (PyTorch cu128) e `yolo.device: "0"` no `config.yaml`, que é o valor atual. Sem GPU, troque por `cpu`,
> `yolo.batch: 4` e `sam.model: sam2.1_t.pt`.

## 2. Teste rápido (sem dados reais)

```powershell
python run.py demo
```

Gera 7 vídeos **sintéticos** (5 com pluma e 2 só com nuvens) em `demo_workspace/` e roda todas as etapas,
inclusive o download do ERA5 (Open-Meteo). Leva cerca de 10 a 20 min em CPU. O relatório sai em
`demo_workspace/outputs/<run>/report/RELATORIO.md`. Os números da demo **não têm valor científico**:
ela serve para conferir que o pipeline funciona antes de usar os seus dados.

## 3. Passo a passo com os dados públicos

### 3.0 Quais dados e por quê (seção 3)

O vídeo analisado vem de câmeras **fixas** de monitoramento de incêndio, com posição, direção e horário
conhecidos. Isso é exatamente o que a integração com o ERA5 exige. Todas as imagens mostram **só fumaça
e cenário**, sem chamas visíveis.

| Papel | Fonte | Conteúdo |
|---|---|---|
| **Vídeo de teste e análise** | [HPWREN FIgLib](https://www.hpwren.ucsd.edu/FIgLib/), **Valley Fire, 05/09/2020** (Japatul Valley, San Diego, EUA) | 3 câmeras fixas vendo a mesma pluma de lados diferentes: San Miguel (olhando para leste, ~24 km), Los Pinos (oeste, ~11 km), Lyons Peak (norte, ~10 km). 1 imagem/min, 40 min antes e ~35 min depois do início. Cúmulos naturais no quadro servem de confusores. |
| Treino/validação (domínio) | HPWREN FIgLib, 10 outros incêndios em **outros sítios de câmera e datas** | Cranston 2018, Pauma 2019, Ranch2 2020, Springs 2020, Fairview 2022, Bridge 2024 (1 a cada 2 imagens); acrescentados em 06/12/2026 para cobrir plumas grandes: Holy 2018 e Bobcat 2020 (treino), Bridge 2024 por outra câmera (treino), Palisades 2025 (validação) |
| Treino/val/teste (volume) | [Pyro-SDIS](https://huggingface.co/datasets/pyronear/pyro-sdis) (Pyronear/SDIS, França) | 600 imagens de câmeras fixas com caixas YOLO; ~13% são **falsos alarmes reais** (nuvens, névoa), usados como negativos; agrupadas por sítio de câmera |
| Negativos do mesmo cenário | quadros FIgLib **antes** do aparecimento da fumaça | rótulo vazio automático para offset ≤ −120 s |
| Metadados geográficos | [cadastro de câmeras HPWREN](https://www.hpwren.ucsd.edu/cameras/) + [Cal Fire](https://www.fire.ca.gov/incidents/2020/9/5/valley-fire) | lat/lon/altitude das câmeras, eixo nominal e campo de visão (90°); ponto de origem do incêndio (32,7656 N; 116,6927 W) |
| Assistente de anotação | detector Pyronear YOLO11s (`rapid-raccoon` v8.1.0) | **só sugere caixas** para você confirmar. Pode ter sido treinado com imagens HPWREN, por isso não é o detector avaliado. |

O horário de cada imagem vem do nome do arquivo (epoch UNIX, UTC), e o fuso original é
`America/Los_Angeles`. Tudo está documentado em [`data/metadata/videos.yaml`](data/metadata/videos.yaml):
fonte, câmera, resolução, condições, UTC, fuso e incertezas de posição, azimute e tempo.

**Divisão (seção 4):**
- As três vistas do Valley Fire formam **um único grupo** (`valley2020`), que vai inteiro para o teste.
- Nenhum sítio de câmera do teste aparece no treino.
- Os sítios HPWREN de treino e validação são fixos em `split.fixed`.
- Os sítios do Pyro-SDIS são sorteados por grupo (70/15/15).

### 3.1 Baixar os dados

```powershell
python run.py fetch        # cadastro HPWREN + 9 sequências FIgLib (~400 MB) + Pyro-SDIS (122 MB) + modelo assistente
python run.py extract      # 1280 px, UTC/fuso por imagem, SHA-256 dos originais, negativos automáticos
```

### 3.2 Anotar (caixa em volta de toda a fumaça visível)

```powershell
python run.py preannotate --assistant    # sugestões amarelas do detector Pyronear
python run.py annotate --only-missing    # só os quadros sem rótulo (~200, a maioria só confirmar)
```

Na janela:

| Tecla | Ação |
|---|---|
| arrastar o mouse | desenha uma caixa |
| `d` | salva e avança (aceita a sugestão como está) |
| clique direito | apaga a caixa sob o cursor |
| `e` | marca o quadro como "sem pluma" |
| `c` | copia a caixa do quadro anterior |
| `q` | salva e sai |

A lista completa de teclas aparece no terminal. Siga a definição em `config.yaml` → `project.definition`:

- **inclua** a coluna inteira e o pirocúmulo ligado a ela;
- **não inclua** cúmulos vizinhos nem névoa difusa.

As imagens do Pyro-SDIS já vêm rotuladas, e os quadros antes da ignição já estão marcados como negativos.

### 3.3 Dividir, treinar e avaliar (seções 4 e 6)

```powershell
python run.py split              # inclui o zoom digital do treino (split.zoom_augment)
python run.py train              # yolo11n COCO -> ajuste fino (tempo em CPU: ver abaixo)
python run.py train --model yolo11s.pt --imgsz 1280 --batch 8   # (opcional) outra configuração
python run.py select <run1> <run2> ...   # escolhe pelo mAP50 do best.pt na VALIDAÇÃO -> models/latest_run.txt
python run.py evaluate           # métricas no teste, separadas por fonte (HPWREN x Pyro-SDIS), galerias
```

**Zoom digital (só treino).** Quase todas as caixas de treino ocupam menos de 2% da imagem, mas uma pluma
observada por dezenas de minutos chega a 10–30% do quadro. O `split` recorta dos originais HPWREN em
3072 px janelas em volta da pluma (zoom de 1,3× a 4,8×), o que simula uma câmera mais próxima, e gera o
mesmo número de recortes de quadros sem pluma com o mesmo zoom. Parâmetros em `split.zoom_augment`.

### 3.4 Análise (seções 7 a 9 e 5)

```powershell
python run.py analyze            # predict -> segment -> features -> track -> era5 -> wind -> superres -> report -> export
```

A análise roda em duas cadeias (`--prompts ambos`, padrão):
- **A (operacional)**: o SAM recebe a caixa do YOLO → `outputs/<run>/`;
- **B (referência)**: o SAM recebe a caixa anotada → `outputs/<run>__anotacao/`. Ela isola a segmentação, o
  rastreamento e a comparação com o vento dos erros do detector.

O relatório de `<run>` traz as duas lado a lado. Os textos de interpretação ficam em
`outputs/<run>/report/interpretacao.yaml` (chaves `resumo`, `dados`, `detector`, `q1`…`q5`,
`modelo_fisico`, `limitacoes`, `conclusao`), para não se perderem quando o relatório é refeito.
`python run.py export` gera `RELATORIO.html` (figuras embutidas) e `RELATORIO.pdf` (Chrome/Edge headless).

`predict`, `segment`, `track`, `era5` e `wind` rodam só nas sequências marcadas com `analyze: true`, que
são as 3 vistas do Valley Fire. Pontos específicos desses dados:

- **Imagens a cada 60 s**: o rastreamento liga observações separadas por até 2,5 passos (150 s).
- **Linha de visada**: vem do rumo câmera → origem do fogo, calculado pelas coordenadas. O relatório
  confere esse valor contra o azimute estimado pelo pixel da base da pluma (eixo nominal + campo de
  visão de 90°).
- **Níveis do ERA5**: 10 m, 100 m e 925, 850, 700 e 500 hPa, porque a coluna sobe vários km. Níveis
  abaixo do terreno são detectados pela pressão à superfície e ignorados.
- **Três vistas do mesmo evento**: o mesmo vento aparece projetado de forma diferente em cada câmera.
  A concordância entre as vistas é um teste mais forte da Q4 do que uma câmera só.

### 3.5 Alternativa: um vídeo gravado por você

Copie o bloco de [`data/metadata/videos_template.yaml`](data/metadata/videos_template.yaml) para
`videos.yaml`. Coloque o vídeo em `data/raw/videos/` e siga os mesmos passos: `extract` → `annotate` →
`split` → `train` → `evaluate` → `analyze`. Para um vídeo, a extração é feita a 2 quadros/s.

### Tempo de execução e revisão das máscaras

Tempos medidos:

| Etapa | CPU, 6 GB de RAM | GPU RTX 4070, 16 GB de RAM |
|---|---|---|
| `fetch` | ~12 min | — |
| `extract` | ~1 min | ~25 s |
| `preannotate --assistant` | ~3 min | — |
| `split` (com zoom digital) | — | ~15 s |
| `train` | ~6,8 min por época (lote 4); até ~4,5 h | ~4 min (yolo11n, 640 px, lote 16); ~14 min (yolo11s, 1280 px, lote 8) |
| `evaluate` | ~4 min | ~45 s |
| `segment` (sam2.1_b, por cadeia) | ~10 min (sam2.1_t) | 15–30 s |
| `era5 --source cds` | — | ~2 min (fila do CDS) |
| `superres` | ~13 min | ~1 min |

Em CPU, o lote 8 estourou a memória com 6 GB. Na GPU, com 16 GB de RAM, 4 workers a 1280 px esgotaram a
memória do sistema; por isso `yolo.workers: 2`.

Tempo em CPU: o SAM leva cerca de 6 s por quadro, porque cada quadro recebe 6 prompts (base, 4 caixas
perturbadas e caixa + ponto) para medir a estabilidade. As 3 sequências do Valley Fire têm ~220 quadros,
o que dá cerca de 20 min. Para ir mais rápido, use `sam.model: mobile_sam.pt`.

Revisão das máscaras (recomendada, seção 7):

```powershell
python run.py review --run <run>__anotacao --step 3   # janela: clique esq. = ponto positivo, dir. = negativo, r = refazer, a = aceitar, x = rejeitar
python run.py review --run <run>__anotacao --from-file outputs/<run>__anotacao/segmentation/review_decisions.yaml   # sem janela
python run.py analyze --from features --skip era5 superres  # recalcula usando as máscaras revisadas
```

No modo `--from-file`, cada decisão é `accepted`, `rejected` ou `revised` (com pontos `pos`/`neg` em pixels).
O arquivo registra quem revisou e o critério, e o relatório cita os dois. Quando há mais de um ponto
positivo, a máscara refeita mantém todos os componentes que contêm esses pontos: sem isso, o
pós-processamento `keep_largest` descartava a coluna da base quando ela aparece separada da fumaça rala.

### ERA5 oficial (Copernicus CDS) — recomendado

Com o arquivo `~/.cdsapirc` presente, `era5.source: auto` usa o **CDS oficial**. É dele que vêm os
**níveis de pressão** (925, 850, 700 e 500 hPa) e a pressão à superfície. Sem esse arquivo, o pipeline
usa o Open-Meteo (`models=era5`), que traz o mesmo ERA5 mas só em superfície (10 m e 100 m). Isso é
pouco para uma coluna de vários quilômetros.

1. Entre em <https://cds.climate.copernicus.eu> com a sua conta. Na página de cada produto, aceite a
   licença em *Download → Terms of use*. São dois produtos: *ERA5 hourly data on single levels from 1940
   to present* e *ERA5 hourly data on pressure levels from 1940 to present*.
2. Copie o *Personal Access Token* do seu perfil e crie o arquivo `C:\Users\<você>\.cdsapirc` com:
   ```
   url: https://cds.climate.copernicus.eu/api
   key: <seu-token-pessoal>
   ```
3. Rode `python run.py era5 --source cds`. Os pedidos ficam na fila do CDS por alguns minutos.

O período do Valley Fire (2020) já está publicado há muito tempo. Para dados recentes, lembre que o
ERA5 sai com cerca de 5 dias de atraso.

## 4. Fontes de dados e licenças

- **HPWREN FIgLib** e cadastro de câmeras:
  - © The Regents of the University of California, licença **CC BY-NC 4.0** (uso acadêmico permitido).
  - Crédito obrigatório: *"Data courtesy of HPWREN, University of California San Diego
    (https://www.hpwren.ucsd.edu/)."*
  - As imagens **não podem ser redistribuídas**. Por isso o `.gitignore` as exclui, e quem clonar o
    repositório baixa de novo com `python run.py fetch`. Rótulos e metadados ficam no git.
  - O mesmo vale para as imagens **derivadas** (galerias, sobreposições das máscaras, recortes de zoom,
    comparações de super-resolução) e para `RELATORIO.html`/`RELATORIO.pdf`, que as embutem: ficam fora do
    git e vão só no relatório entregue (uso acadêmico, com o crédito). Gráficos e máscaras binárias ficam no git.
- **Pyro-SDIS**: Pyronear e SDIS parceiros, licença Apache-2.0.
- **Modelo assistente Pyronear**: licença AGPL-3.0, a mesma do Ultralytics. Usado só para sugerir caixas.
- **ERA5**: Copernicus Climate Change Service, licença CC BY 4.0. Contém dados modificados do Copernicus
  Climate Change Service.
- **Origem do Valley Fire**: página do incidente na Cal Fire.

## 5. Estrutura

```
config/config.yaml          todos os parâmetros (o hash vai para o registro)
data/metadata/videos.yaml   metadados de cada sequência (videos_template.yaml = modelo para vídeo próprio)
data/raw/figlib/            sequências HPWREN originais (nunca alteradas) + *.download.json (URL, SHA-256)
data/external/              Pyro-SDIS (parquet, imagens, rótulos) e cadastro HPWREN
data/raw/                   outros originais (vídeos próprios, negativos)
data/interim/               quadros extraídos, manifestos, log de transformações
data/labels/                anotações YOLO (uma .txt por quadro; vazia = sem pluma)
data/dataset/<versão>/      conjunto congelado (versão = hash de imagens + rótulos + divisão)
data/era5/                  dados meteorológicos brutos e associados a cada quadro
models/<run_id>/            pesos YOLO, curvas, run_info.json
outputs/<run_id>/           detection_eval, predictions, segmentation, features, tracking, wind, superres, report
experiments/registry.jsonl  uma linha por etapa: hora, config, commit git, versões, parâmetros, métricas
pluma/                      código (um módulo por etapa)
run.py                      ponto de entrada (python run.py -h)
```

## 6. Decisões metodológicas (resumo)

- **Medidas aparentes**: área, largura, altura, razão W/H, centroide, orientação (momentos de 2ª ordem),
  inclinação em relação à vertical e fração da imagem são todas medidas **em pixels**. Colunas `*_m_aprox`
  só aparecem quando `hfov_deg` e `distance_m_estimate` estão nos metadados, e vêm com incerteza relativa.
- **Δc** só é calculado entre observações separadas por até max(`max_gap_s`, `max_gap_steps` × passo entre quadros). Lacunas maiores são
  registradas (`gaps.csv`) e não são interpoladas.
- **Vento × imagem**: só a componente lateral `w_lat = u·cos(az) − v·sin(az)` gera deslocamento horizontal
  na imagem. O sinal dela é comparado ao de Δu e ao da inclinação base→centroide. O resultado é
  "inconclusivo" quando |w_lat| < 0,5 m/s ou quando o sinal muda dentro da incerteza do azimute.
  Nenhuma trajetória é prevista.
- **Super-resolução**: as imagens de teste são reduzidas 4× e reampliadas por bicúbica (linha de base),
  FSRCNN e ESPCN. Para cada uma são medidos detecção, SAM com a mesma caixa, PSNR/SSIM e energia de
  bordas (detecta detalhe inventado).
- **Limiar de confiança**: o limiar ótimo de F1 é escolhido **só na validação** e aplicado ao teste.

## 7. Google Colab (recomendado para treino, SAM e super-resolução)

A anotação e a revisão das máscaras abrem janelas e precisam ser feitas no seu computador. O resto roda
bem mais rápido numa GPU do Colab.

1. **No computador:**
   ```powershell
   python run.py annotate --only-missing
   python run.py pack
   ```
   O `pack` gera `pluma_colab.zip` (~1 MB) com código, configuração, metadados e rótulos. Ele avisa
   se ainda faltam quadros a anotar.
2. **No Colab:**
   1. Faça upload de `colab/pluma_colab.ipynb` (*Arquivo → Fazer upload de notebook*).
   2. Escolha GPU T4.
   3. Rode as células em ordem: a primeira pede o `pluma_colab.zip`.
   4. Para usar o ERA5 do CDS, crie o segredo `CDSAPI_KEY` (ícone da chave) com o seu token.
3. O notebook baixa os dados públicos. Por causa da lista e do SHA-256 que vão no pacote, são as
   **mesmas imagens** que você anotou. Ele treina, analisa, mostra o relatório e baixa
   `resultados_<run>.zip`.
4. **De volta ao computador** (opcional): descompacte os resultados na pasta do projeto e rode:
   ```powershell
   python run.py review
   python run.py analyze --from features --skip era5 superres
   ```

## 8. Experimento final (06/12/2026)

| Item | Valor |
|---|---|
| Treino escolhido | `yolo_20261205-221315_d384e19df` (yolo11s, 640 px, dados `d384e19df`: zoom digital + 4 incêndios com plumas grandes) |
| Seleção | 6 treinos comparados pelo mAP50 na mesma validação (`models/model_selection.json`); o retreino com os rótulos revisados pelo autor ficou abaixo (0,298 × 0,334) e não foi adotado. Métricas de teste dos 6 treinos em `models/historico_treinos.csv` |
| Relatório | `outputs/yolo_20261205-221315_d384e19df/report/RELATORIO.md` (+ `.html` e `.pdf`, fora do git) |
| ERA5 | Copernicus CDS, níveis únicos + 925/850/700/500 hPa, interpolação bilinear no ponto de origem do fogo |
| Revisão das máscaras | cadeia B: 29 pelo autor (janela) + 20 pelo assistente de IA; cadeia A: 59 pelo autor (janela) + 10 pelo assistente; 20 refeitas em duas rodadas após a conferência do autor (`review_decisions_correcao*.yaml`; opção `excluir_branco` para o cúmulo grudado na pluma) |
| Execuções anteriores | não fazem parte do repositório; ficam registradas em `models/model_selection.json`, `models/historico_treinos.csv` e `experiments/registry.jsonl` |

Resultados principais (detalhes e ressalvas no relatório):

| Pergunta | Resultado |
|---|---|
| Q1 – detector | Valley Fire: AP50 0,529, revocação 0,511 (1ª versão: 0,017). Bom em Lyons Peak e San Miguel (~0,7), ruim em Los Pinos (0,125, pluma misturada a cúmulos). |
| Q2 – segmentação | Estabilidade 0,94 com caixa correta; revisão necessária: 12 das 13 máscaras rejeitadas na cadeia automática tinham passado no QC, e 20 foram refeitas por juntarem cúmulos ou o horizonte à pluma ou cortarem a coluna. |
| Q3 – variação | Área aparente cresce 17–37× em ~30 min; pluma se inclina para a esquerda (até −64° em Lyons Peak). |
| Q4 – vento | Inclinação compatível com o vento lateral ERA5 a 700 hPa nas 3 vistas (850 e 500 hPa: 2 de 3); superfície inconclusiva. A cadeia automática (caixas do detector) chega ao mesmo resultado nas 3 vistas. |
| Q5 – super-resolução | Sem ganho consistente sobre a bicúbica (ESPCN: +1 detecção em 32 imagens, AP50 menor). |

Para refazer a partir dos dados baixados (`python run.py fetch` baixa também os 4 incêndios novos):

```powershell
python run.py extract; python run.py split            # config atual -> dddfb28e3 (rótulos revisados)
python run.py train                                    # yolo11s, 640 px (config atual)
python run.py select <runs a comparar>                 # opcional; senão o último treino é usado
python run.py evaluate
python run.py analyze                                  # requer ~/.cdsapirc para os níveis de pressão
python run.py review --run <run> --from-file <decisoes.yaml>   # ou a janela interativa
python run.py analyze --from features --skip era5 superres
```

Os rótulos dos 4 incêndios acrescentados (Holy, Bobcat, Bridge/Marconi, Palisades) foram feitos pelo assistente de IA e
conferidos pelo autor em 06/12/2026, que alterou 11 quadros da fase inicial (ver `data/metadata/anotacao_procedencia.yaml`).
