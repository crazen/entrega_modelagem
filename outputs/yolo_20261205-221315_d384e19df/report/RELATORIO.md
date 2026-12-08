# Detecção e análise de pluma — relatório do experimento `yolo_20261205-221315_d384e19df`

_Tabelas e figuras geradas em 2026-12-08T02:13:50Z por `python run.py report`; textos de interpretação escritos em `report/interpretacao.yaml`._

## Resumo

O projeto detecta, segmenta e acompanha a pluma do Valley Fire (San Diego, 05/09/2020) em três câmeras fixas da rede HPWREN e compara a inclinação e o deslocamento aparente da pluma com o vento do ERA5. O detector final (yolo11s, 640 px) foi treinado com seis outros incêndios HPWREN (sete sequências) e com o Pyro-SDIS, e escolhido entre seis treinos pela validação. No teste do Valley Fire tem AP50 = 0,529 e revocação de 51%: acerta a pluma em 70% a 73% dos quadros em Lyons Peak e San Miguel, mas só em 12,5% em Los Pinos, onde o topo da pluma se funde a uma faixa de cúmulos na contraluz. A primeira versão tinha AP50 = 0,017; a melhora veio de corrigir a causa medida, a falta de plumas grandes no treino, com zoom digital e quatro incêndios acrescentados. Com a caixa certa, o SAM segmenta a pluma de forma estável (IoU 0,94 entre prompts perturbados), mas a revisão das máscaras continua necessária: 12 das 13 máscaras rejeitadas na cadeia automática (cúpula de torre, texto da imagem, névoa, céu) tinham passado no controle automático, e outras 20 tiveram de ser refeitas porque juntavam à pluma cúmulos vizinhos ou a faixa escura do horizonte. Em cerca de 30 min a área aparente cresce de 17 a 37 vezes e a pluma se inclina para a esquerda nas três câmeras. Essa inclinação tem o sinal da componente lateral do vento a 700 hPa nas três vistas e a 850 e 500 hPa em duas, enquanto o vento de superfície (1 a 2 m/s) não explica o que se vê; a cadeia automática, com as caixas do detector, chega ao mesmo resultado nas três vistas. A super-resolução (FSRCNN, ESPCN) não recuperou o desempenho perdido com a redução de resolução e não foi melhor que a interpolação bicúbica de forma consistente.

## 1. Objetivo e definição de pluma

**Definição operacional adotada:** Pluma é a coluna contínua de fumaça visível que se origina de uma fonte identificável (aqui, a frente de um incêndio de vegetação), incluindo o corpo principal, a porção dispersa pelo vento enquanto ainda for distinguível do fundo a olho nu e o topo condensado (pirocúmulo) quando ligado à coluna sem interrupção. A caixa delimitadora envolve toda essa fumaça. Não são pluma: nuvens naturais (mesmo vizinhas à coluna), névoa/fumaça difusa sem fonte definida, poeira, reflexos e manchas na lente.

**Variações incluídas:** fumaça branca, cinza e escura; pluma contra céu limpo, céu com nuvens e contra montanhas; iluminação frontal, lateral e contraluz; meio-dia e fim de tarde; pluma vertical, inclinada pelo vento e com pirocúmulo; pluma próxima (~10 km) e distante (dezenas de km).

**Não considerado pluma:** nuvens isoladas, inclusive cúmulos ao lado da coluna; névoa/fumaça difusa sem fonte definida; chamas (não aparecem nas sequências escolhidas).

## 2. Dados e metadados

**Vídeo de teste e análise** (metadados completos de todas as sequências no Anexo A):

| id | grupo | uso | câmera | resolução | início (UTC) | início (local) | fuso | ± tempo (s) | câmera lat, lon | ± loc. (m) | visada |
|---|---|---|---|---|---|---|---|---|---|---|---|
| valley_sm_e | valley2020 | teste + análise | HPWREN San Miguel (west of Jamul) | 3072x2048 | 2020-09-05 20:49:29 | 2020-09-05 13:49:29 | America/Los_Angeles | 1 | 32.69686, -116.93612 | 30 | 71.4° ± 2.5° (rumo câmera→fonte (coordenadas)) |
| valley_pi_w | valley2020 | teste + análise | HPWREN Los Pinos (south of Pine Valley) | 2048x1536 | 2020-09-05 20:45:09 | 2020-09-05 13:45:09 | America/Los_Angeles | 1 | 32.73467, -116.57775 | 30 | 287.8° ± 5.2° (rumo câmera→fonte (coordenadas)) |
| valley_lp_n | valley2020 | teste + análise | HPWREN Lyons Peak (east of Jamul) | 3072x2048 | 2020-09-05 20:47:01 | 2020-09-05 13:47:01 | America/Los_Angeles | 1 | 32.70153, -116.76457 | 30 | 43.3° ± 6.0° (rumo câmera→fonte (coordenadas)) |


**Condições de captura** (`data/metadata/videos.yaml`):

| id | iluminação | céu | fundo | cor da pluma | zoom | distância | notas |
|---|---|---|---|---|---|---|---|
| valley_sm_e | sol de tarde, luz lateral | parcialmente nublado (cúmulos) | céu e montanhas | cinza a branca (pirocúmulo no topo) | fixo (grande-angular ~90°) | ~24 km | Pluma inteira visível, sem chamas. Torres e antenas no primeiro plano. Cúmulos naturais no mesmo quadro (confusores). |
| valley_pi_w | sol de tarde, contraluz parcial (olhando para oeste) | parcialmente nublado (cúmulos baixos) | céu | cinza escura na base, branca no topo | fixo (grande-angular ~90°) | ~11 km | Pluma se mistura aos cúmulos no topo — caso difícil de separação fumaça x nuvem. Cabo pendurado no canto superior. |
| valley_lp_n | sol de tarde | parcialmente nublado (cúmulos) | céu e montanhas | cinza escura | fixo (grande-angular ~90°) | ~10 km | Pluma na borda direita (43° do eixo): forte distorção da lente. Mancha de sujeira na lente perto da pluma (artefato). |


Treino e validação: 10 sequências HPWREN de outros incêndios, em 7 sítios de câmera diferentes dos do teste (Anexo A), mais as imagens do Pyro-SDIS. Elas incluem estruturas parecidas com pluma que não são pluma (cúmulos, névoa, pirocúmulo isolado) e os quadros anteriores à ignição como exemplos negativos.


**Pré-processamento registrado** (`data/interim/transforms_log.json`): 609 quadros extraídos de 13 sequências, redimensionados para 1280 px de largura ([1280, 853], [1280, 960]), com o SHA-256 de cada original; os originais ficam intocados em `data/raw`. Tabela por sequência no Anexo A.


Horários armazenados em UTC (`timestamp_utc`) e no fuso original (`timestamp_local`) no manifesto `data/interim/manifest_*.csv`.

**Vídeo analisado.** As três sequências do Valley Fire são imagens públicas da biblioteca FIgLib (HPWREN, UC San Diego), uma por minuto, de câmeras fixas. Fonte, data, horário em UTC e no fuso original, posição e direção das câmeras, resolução e condições de captura estão nas tabelas acima e em `data/metadata/videos.yaml`. Câmeras fixas com posição, direção e horário conhecidos são o que permite associar cada imagem ao ERA5 e calcular a componente do vento vista por cada câmera.


**Fontes de dados e licenças:**

- **HPWREN FIgLib** (UC San Diego), CC BY-NC 4.0 — sequências: `20200905_ValleyFire_sm-e-mobo-c`, `20200905_ValleyFire_pi-w-mobo-c`, `20200905_ValleyFire_lp-n-mobo-c`, `20180725_Cranston_hp-n-mobo-c`, `20190610_Pauma_bh-w-mobo-c`, `20220905-FairviewFire-bh-n-mobo-c`, `20200813_Ranch2Fire_wilson-e-mobo-c`, `20240909_BridgeFire_stgo-e-mobo-c`, `20200806_SpringsFire_om-n-mobo-c`, `20200906-BobcatFire-wilson-e-mobo-c`, `20180806_Holy_sp-s-mobo-c`, `20240909_BridgeFire_marconi-n-mobo-c`, `20250107_PalisadesFire_69bravo-e-mobo-c`. _Data courtesy of HPWREN, University of California San Diego (https://www.hpwren.ucsd.edu/)._
- Posição/azimute nominal/campo de visão das câmeras: cadastro HPWREN `cameras/sites.js`.
- **Pyro-SDIS** (Pyronear/SDIS, França), Apache-2.0: 600 de 1129 imagens (521 com fumaça, 79 falsos alarmes reais), 16 sítios; agrupadas por sítio/mastro da câmera (azimute e nº da câmera removidos).
- **Assistente de anotação**: `pyronear/yolo11s_rapid-raccoon_v8.1.0` (AGPL-3.0), usado só para sugerir caixas revisadas manualmente; não é o detector avaliado (pode ter visto imagens HPWREN no treino).
- **Procedência dos rótulos HPWREN**: 222 quadros pós-ignição com anotação assistida por IA (Quadros pós-ignição anotados por um assistente de IA (Claude) a pedido do autor: sugestões do detector Pyronear + leitura visual de recortes ampliados com grade de coordenadas, caixas em quadros-chave e interpolação linear entre eles, seguida de conferência quadro a quadro. Quadros sem fumaça distinguível a olho nu ficaram com rótulo vazio). Revisão humana: Feita pelo autor em 2026-12-01: conferência quadro a quadro das 3 vistas do Valley Fire (conjunto de teste) e das sequências de treino com `python run.py annotate`; 8 quadros corrigidos (caixas ajustadas, redesenhadas ou ampliadas para incluir parte destacada da fumaça, sempre 1 caixa por pluma), os demais aprovados sem alteração. Detalhes em `data/metadata/anotacao_procedencia.yaml`.
- **Acréscimo de 06/12/2026** (faltavam plumas grandes no treino e na validação (ver relatório, seção 4); 4 incêndios FIgLib acrescentados): 73 quadros com caixa, 9 vazios e 0 excluídos por ambiguidade. Método: Sugestões do assistente Pyronear (data/labels_pre) conferidas quadro a quadro por um assistente de IA (Claude), a pedido do autor, em recortes ampliados com grade de coordenadas de 50 px. Quando a sugestão cobria só a base, a caixa foi redesenhada para envolver toda a fumaça visível (coluna, deriva e pirocúmulo ligado), seguindo project.definition; 1 caixa por pluma. Revisão humana: feita pelo autor em 2026-12-06 com `python run.py annotate`: a maioria das caixas aprovada sem alteração; 11 quadros da fase inicial (fumaça tênue) alterados, todos os 7 quadros antes excluídos receberam decisão.
- Fonte da pluma (ponto de origem do incêndio): Cal Fire, página do incidente (ver `data/metadata/videos.yaml`).

## 3. Divisão dos dados

Versão dos dados: **`d384e19df`** (hash de imagens + rótulos + divisão). Estratégia: {"fixed": ["site_69bravo", "site_bh", "site_hp", "site_marconi", "site_om", "site_stgo", "site_wilson", "valley2020"], "mode": "grupos inteiros"}.

Imagens por conjunto: {'train': 684, 'test': 308, 'val': 210}; com pluma: {'train': 484, 'test': 173, 'val': 127}; descartadas no intervalo entre blocos: 0.

- **train**: site_hp, site_wilson, site_stgo, site_om, site_marconi + 6 sítios de câmera do Pyro-SDIS
- **val**: site_bh, site_69bravo + 4 sítios de câmera do Pyro-SDIS
- **test**: valley2020 + 6 sítios de câmera do Pyro-SDIS

Quadros de uma mesma sequência nunca são separados entre treino e teste (divisão por grupo). Detalhes: `data/dataset/d384e19df/split_summary.csv`.

## 4. Detector YOLO

Modelo base `yolo11s.pt`, Ultralytics 8.4.227, entrada 640 px, 80 épocas (paciência 20), lote 16, semente 42, determinístico=True.

Aumento de dados: `{'hsv_h': 0.01, 'hsv_s': 0.4, 'hsv_v': 0.4, 'degrees': 0.0, 'translate': 0.1, 'scale': 0.3, 'fliplr': 0.5, 'flipud': 0.0, 'mosaic': 0.5, 'mixup': 0.0}` — sem rotação e sem inversão vertical, pois uma pluma invertida ou girada não é uma variação plausível; brilho/saturação e escala simulam horários e distâncias diferentes.

Aumento offline por **zoom digital** (só treino): 267 recortes com pluma + 267 sem pluma, zoom de 1.3× a 4.8×, recortados dos originais HPWREN em alta resolução (alvos de ocupação da caixa [0.06, 0.15, 0.35]); treino com 1218 imagens. Simula uma câmera mais próxima ou com campo de visão mais estreito (ver justificativa abaixo; exemplos no Anexo B).


**Treinos comparados e seleção** (maior mAP50 do best.pt no conjunto de VALIDAÇÃO comum (dados dddfb28e3); `models/model_selection.json`):

| treino | dados | modelo | entrada (px) | val mAP50 | val mAP50-95 | teste AP50 (todos) | teste AP50 Valley | Valley: negativas c/ det. falsa | escolhido |
|---|---|---|---|---|---|---|---|---|---|
| yolo_20261205-160824_d69a73ae3 | d69a73ae3 | yolo11n.pt | 640 | 0.126 | 0.051 | 0.128 | 0.017 | 47/127 |  |
| yolo_20261205-162046_d69a73ae3 | d69a73ae3 | yolo11s.pt | 1280 | 0.183 | 0.084 | — | — | não avaliado |  |
| yolo_20261205-163845_df82726e6 | df82726e6 | yolo11n.pt | 640 | 0.196 | 0.065 | 0.180 | 0.133 | 19/127 |  |
| yolo_20261205-215934_d384e19df | d384e19df | yolo11n.pt | 640 | 0.235 | 0.079 | — | — | não avaliado |  |
| yolo_20261205-221315_d384e19df | d384e19df | yolo11s.pt | 640 | 0.334 | 0.131 | 0.406 | 0.529 | 8/127 | ✔ |
| yolo_20261205-233637_dddfb28e3 | dddfb28e3 | yolo11s.pt | 640 | 0.298 | 0.120 | — | — | não avaliado |  |

**Como se chegou ao detector final.** O primeiro treino (yolo11n, 640 px) foi escolhido entre duas configurações pela validação e avaliado no teste: no Valley Fire teve AP50 = 0,017 e detecção falsa em 47 dos 127 quadros sem pluma. A distribuição das caixas de treino explicava parte do problema: só 14 das 472 caixas ocupavam mais de 2% da imagem, contra 43 das 92 do Valley Fire, e 90% das caixas de treino do Pyro-SDIS tinham menos de 0,5% da imagem. Duas mudanças atacaram essa causa. A versão 2 acrescentou ao treino recortes por zoom digital dos originais HPWREN de 3072 px, com o mesmo número de recortes sem pluma (AP50 no Valley Fire: 0,133). A versão 3 acrescentou quatro incêndios com plumas grandes, de câmeras fora dos sítios do teste: Holy 2018 (Santiago Peak), Bobcat 2020 (Mount Wilson) e Bridge 2024 (Marconi) no treino, e Palisades 2025 (69 Bravo) na validação, para que a escolha do modelo também premiasse plumas grandes. Os treinos foram comparados no mesmo conjunto de validação, e o yolo11s da versão 3 ficou à frente (mAP50 0,334, contra 0,235 do yolo11n com os mesmos dados e 0,196 da versão 2). Como as duas mudanças foram motivadas pelos resultados no teste, o Valley Fire deixou de ser um teste totalmente cego e os números finais nesse vídeo devem ser lidos como otimistas. Os rótulos dos quatro incêndios novos foram feitos com o assistente de IA e conferidos pelo autor depois desse treino: a maioria foi aprovada, e 11 quadros da fase inicial, com fumaça tênue, foram alterados. O mesmo yolo11s retreinado com os rótulos revisados teve mAP50 de 0,298 na validação, abaixo de 0,334. Pela regra de seleção, o modelo anterior foi mantido e o retreinado não foi avaliado no teste. A diferença entre os dois está dentro da variação esperada entre treinos com uma validação de 131 caixas. Treino em GPU RTX 4070: de 4 a 43 min por modelo.

| conjunto | imagens | caixas | AP50 | mAP50-95 (Ultra.) | P@0.25 | R@0.25 | F1@0.387 (limiar da val.) |
|---|---|---|---|---|---|---|---|
| val | 210 | 131 | 0.331 | 0.132 | 0.453 | 0.328 | 0.400 |
| test | 308 | 190 | 0.406 | 0.155 | 0.464 | 0.411 | 0.486 |


**Por fonte de dados** (o número principal do projeto é o do vídeo de teste HPWREN):

| conjunto | fonte | imagens | caixas | AP50 | P@0.25 | R@0.25 | negativas c/ detecção falsa |
|---|---|---|---|---|---|---|---|
| val | Pyro-SDIS | 90 | 77 | 0.264 | 0.467 | 0.273 | 5/17 |
| val | vídeo:site_69bravo | 40 | 18 | 0.074 | 0.143 | 0.056 | 1/22 |
| val | vídeo:site_bh | 80 | 36 | 0.594 | 0.488 | 0.583 | 5/44 |
| test | Pyro-SDIS | 89 | 98 | 0.294 | 0.383 | 0.316 | 0/8 |
| test | vídeo:valley2020 | 219 | 92 | 0.529 | 0.540 | 0.511 | 8/127 |


Imagens negativas (estruturas semelhantes, ex. nuvens) com detecção falsa: val 11/83, teste 8/135.


Anotações × predições no teste (verde: anotação; vermelho: predição). Galeria de erros e curvas de treino no Anexo B.


## 5. Perguntas de pesquisa

### Q1. O detector identifica a pluma em diferentes condições de iluminação, distância, contraste e fundo?

Revocação a IoU ≥ 0.5 e confiança ≥ 0.25, por caixa anotada (validação + teste). As faixas contínuas são terços da distribuição (da menor para a maior); entre parênteses, o número de caixas. Tabelas completas, com o IoU médio, e o gráfico no Anexo B.

| condição | revocação por faixa |
|---|---|
| brilho médio da imagem (terços) | (0.289, 0.415]: 0.47 (107); (0.415, 0.439]: 0.35 (107); (0.439, 0.54]: 0.32 (107) |
| contraste global da imagem (terços) | (0.138, 0.223]: 0.38 (107); (0.223, 0.274]: 0.33 (107); (0.274, 0.337]: 0.42 (107) |
| contraste pluma-fundo (terços) | (-0.0009425, 0.0313]: 0.29 (107); (0.0313, 0.0605]: 0.37 (107); (0.0605, 0.224]: 0.47 (107) |
| fração da imagem ocupada pela caixa anotada (terços; tamanho aparente/distância) | (-0.0009414, 0.000757]: 0.27 (107); (0.000757, 0.00881]: 0.37 (110); (0.00881, 0.321]: 0.49 (104) |
| fonte dos dados | Pyro-SDIS: 0.30 (175); vídeo:site_69bravo: 0.06 (18); vídeo:site_bh: 0.58 (36); vídeo:valley2020: 0.51 (92) |
| iluminação | manhã: 0.06 (18); sol de tarde: 0.70 (30); sol de tarde, contraluz parcial (olhando para oeste): 0.12 (32); sol de tarde, luz lateral: 0.73 (30); tarde: 1.00 (18); tarde, céu velado: 0.17 (18) |
| céu | cirros/altostratus: 0.17 (18); limpo: 1.00 (18); parcialmente nublado (cúmulos baixos): 0.12 (32); parcialmente nublado (cúmulos): 0.72 (60); parcialmente nublado (nuvens estratiformes): 0.06 (18) |
| fundo | céu: 0.12 (32); céu atrás da serra: 1.00 (18); céu e montanhas: 0.72 (60); céu e serra: 0.06 (18); céu e vale: 0.17 (18) |
| cor da pluma | branca: 0.17 (18); branca (pirocúmulo): 1.00 (18); cinza a branca (pirocúmulo no topo): 0.73 (30); cinza escura: 0.70 (30); cinza escura na base, branca no topo: 0.12 (32); marrom a cinza: 0.06 (18) |
| distância câmera-pluma | dezenas de km: 1.00 (18); não estimada: 0.06 (18); ~10 km: 0.70 (30); ~11 km: 0.12 (32); ~24 km: 0.73 (30); ~5-10 km: 0.17 (18) |

**Interpretação.** Em parte. No vídeo de teste a revocação a IoU 0,5 é 0,511 e a precisão 0,540 (limiar 0,25); no Pyro-SDIS de teste, AP50 = 0,294. O desempenho depende muito da câmera.

*Tamanho aparente e distância.* Com plumas grandes no treino, a revocação passou a crescer com o tamanho da caixa: 0,271 nas caixas muito pequenas (até 0,08% da imagem), 0,373 nas médias e 0,490 nas grandes (validação + teste). Nas plumas do Valley Fire que ocupam mais de 10% do quadro, a caixa chega a IoU 0,5 em 87% dos quadros (era 0% na versão 2). As falhas restantes estão nas plumas pequenas do início (IoU 0,5 em 21% das caixas com menos de 0,5% do quadro). Por câmera, a revocação é 0,70 em Lyons Peak (~10 km) e 0,73 em San Miguel (~24 km).

*Fundo e iluminação.* O caso difícil é a pluma que se mistura a nuvens. Em Los Pinos, na contraluz, o topo da pluma encosta numa faixa de cúmulos e a revocação fica em 0,125; na validação, a pluma deitada do Palisades, logo abaixo de nuvens estratiformes, teve 0,056, e a fumaça branca do Pauma sob cirros, 0,167. Contra céu limpo, o pirocúmulo do Fairview foi detectado em todos os 18 quadros. O contraste local entre pluma e fundo agora mostra efeito (revocação de 0,29, 0,37 e 0,47 do terço de menor para o de maior contraste); o contraste global da imagem, não (0,33 a 0,42).

*Confusões.* Em 8 dos 127 quadros do Valley Fire anteriores à fumaça há detecção falsa (eram 47 na versão 1). Na cadeia automática, as confusões que restam são a cúpula branca de uma torre e o texto de data gravado na imagem em San Miguel, névoa sobre a serra em Lyons Peak e a faixa de cúmulos em Los Pinos. Os cúmulos de San Miguel, que na versão 2 venciam a pluma nos quadros 65 a 70, não foram mais escolhidos.

Essas condições estão confundidas entre si: cada câmera é uma combinação fixa de luz, distância e fundo, e quadros separados por 60 s são muito parecidos. As 92 caixas do teste equivalem a bem menos que 92 observações independentes, então as diferenças entre faixas indicam tendências e não efeitos estimados com precisão.

### Duas cadeias de análise (Q2–Q4)

O detector encontra a pluma em poucos quadros do vídeo de teste (Q1). Para que segmentação, rastreamento e comparação com o vento não fiquem limitados pelos erros do detector, a análise foi feita duas vezes, com os mesmos parâmetros: **A** usa como prompt do SAM a caixa do YOLO (o fluxo automático pedido no enunciado); **B** usa a caixa anotada (referência que isola as etapas seguintes). Saídas: `outputs/<run>/` (A) e `outputs/<run>__anotacao/` (B).

### Q2. A segmentação representa de maneira consistente a forma visível da pluma?

Máscaras do SAM (`sam2.1_b.pt`), prompt = caixa expandida em 0.03; estabilidade = IoU médio entre a máscara base e as obtidas com 4 caixas perturbadas (±0.06) e com caixa + ponto central.

| cadeia | máscaras | estabilidade média | estab. mediana | QC ok (%) | revisadas | aceitas | refeitas | rejeitadas | IoU auto×final | validadas p/ atributos |
|---|---|---|---|---|---|---|---|---|---|---|
| A: caixas do YOLO (cadeia operacional) | 69 | 0.917 | 0.947 | 91.304 | 69 | 36 | 20 | 13 | 0.882 | 56 |
| B: caixas anotadas (referência) | 92 | 0.936 | 0.950 | 98.913 | 49 | 38 | 7 | 4 | 0.964 | 88 |


Quem revisou: cadeia A: 59 por autor (janela interativa), 10 por assistente de IA (Claude); cadeia B: 29 por autor (janela interativa), 20 por assistente de IA (Claude). Critério e decisões do assistente em `segmentation/review_decisions*.yaml`; todas as decisões em `segmentation/review.csv`.

**Consistência temporal da forma** (pluma principal rastreada):

| cadeia | vídeo | IoU máscaras consecutivas | CV da área | observações |
|---|---|---|---|---|
| A | valley_lp_n | 0.571 | 0.946 | 23 |
| A | valley_pi_w | 0.607 | 0.358 | 10 |
| A | valley_sm_e | 0.741 | 0.634 | 22 |
| B | valley_lp_n | 0.572 | 0.941 | 27 |
| B | valley_pi_w | 0.670 | 0.894 | 31 |
| B | valley_sm_e | 0.708 | 0.878 | 30 |

**Interpretação.** Com uma caixa correta, sim. Na cadeia B, a estabilidade média do SAM (IoU entre a máscara base e as obtidas com quatro caixas perturbadas e com caixa + ponto) é 0,936 (mediana 0,950) e 98,9% das máscaras passam no controle automático. A revisão cobriu 49 das 92 máscaras: 29 na janela interativa, pelo autor, e 20 por inspeção de recortes ampliados com grade, nos casos duvidosos e nos apontados pelo autor (decisões em `segmentation/review_decisions*.yaml`). Resultado: 38 aceitas, 7 refeitas e 4 rejeitadas. A IoU média entre a proposta automática e a máscara final das aceitas e refeitas é 0,964.

Os problemas se concentram em três casos. No início da pluma em Lyons Peak (quadros 43 a 50), a coluna é fina, e a fumaça rala levada para a esquerda e a coluna escura da base aparecem como regiões separadas; o pós-processamento (`keep_largest`) fica só com uma delas. Três dessas máscaras (quadros 43, 46 e 49) foram rejeitadas, e a do quadro 50 foi refeita com pontos positivos ao longo da coluna, que juntaram as duas partes. Em Los Pinos, no fim da sequência, o pirocúmulo encosta na faixa de cúmulos e tem a mesma cor e textura: um ponto negativo tirou os cúmulos da direita no quadro 70, mas no quadro 73 só trocou de lado o pedaço de nuvem incluído. Na revisão final as máscaras automáticas dos dois quadros foram aceitas, com parte da nuvem dentro. Em San Miguel, nos últimos quadros, um cúmulo branco pequeno encosta no topo da pluma e o SAM o juntava à máscara mesmo com pontos negativos; cinco máscaras (quadros 64, 66, 67, 68 e 70) foram refeitas com pontos negativos sobre os pixels brancos do cúmulo e com a remoção desses pixels (`excluir_branco`, brilho V ≥ 225 e saturação S ≤ 50 no HSV). Além disso, duas máscaras pegavam o terreno em sombra junto ao horizonte: a de Lyons Peak no quadro 48 foi refeita, e a de Los Pinos no quadro 43, em que a fumaça mal se distingue, foi rejeitada.

A consistência entre quadros consecutivos é menor que a estabilidade dentro de um quadro (IoU entre máscaras consecutivas de 0,57 a 0,71), porque a pluma muda de fato em 60 s: a área cresce em mediana 13% a 15% por passo.

Na cadeia A (detector final), as 69 máscaras foram revisadas: 36 aceitas, 20 refeitas e 13 rejeitadas por não serem pluma: 6 na cúpula branca de uma torre, 1 no texto de data da imagem e 1 na borda do céu em San Miguel, 3 em névoa sobre a serra antes da ignição em Lyons Peak e 2 em Los Pinos, com a caixa no céu e nos cúmulos acima da pluma. As refeitas são 2 de Lyons Peak (quadro 50, com a coluna separada em duas partes, e quadro 51, sem a fumaça rala de cima), 9 de Los Pinos em que a máscara invadia a faixa de cúmulos ou pegava a faixa escura do horizonte, e 9 de San Miguel com o cúmulo branco grudado no topo; nelas, pontos negativos sobre a nuvem e o horizonte e, em San Miguel, a remoção dos pixels brancos separaram a pluma. Três dessas máscaras de Los Pinos (quadros 55, 57 e 58) tinham sido rejeitadas na primeira revisão e passaram a ser úteis. As rejeitadas tiveram estabilidade média pouco menor (0,90 contra 0,92 das aceitas e refeitas), e 12 das 13 passaram no controle automático de qualidade; na versão anterior do detector, máscaras de cúmulo chegaram a estabilidade 0,965, acima das de pluma. A estabilidade mede a coerência da máscara com o prompt e não diz se o objeto é pluma, por isso a revisão continua necessária.

### Q3. Como a área aparente, a orientação e o centroide variam entre imagens consecutivas?

| cadeia | vídeo | quadros | c/ pluma (anot.) | observados | cobertura dos c/ pluma | lacunas longas | área média (px) | CV área | inclinação média (°) | desvio incl. (°) | Δu médio (px/s) | Δv médio (px/s) | direção líquida na imagem (°) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | valley_lp_n | 73 | 30 | 23 | 0.767 | 0 | 57807 | 0.946 | -55.278 | 7.627 | -0.234 | -0.124 | 152.1 |
| A | valley_pi_w | 75 | 32 | 10 | 0.312 | 0 | 10631 | 0.358 | -10.742 | 18.258 | -0.047 | -0.083 | 119.6 |
| A | valley_sm_e | 71 | 30 | 22 | 0.733 | 0 | 9755 | 0.634 | -35.376 | 14.088 | -0.033 | -0.050 | 123.4 |
| B | valley_lp_n | 73 | 30 | 27 | 0.900 | 0 | 58344 | 0.941 | -50.831 | 17.566 | -0.213 | -0.103 | 154.2 |
| B | valley_pi_w | 75 | 32 | 31 | 0.969 | 0 | 14621 | 0.894 | -1.840 | 36.412 | 0.000 | -0.066 | 89.806 |
| B | valley_sm_e | 71 | 30 | 30 | 1.000 | 0 | 7247 | 0.878 | -22.207 | 31.309 | -0.034 | -0.039 | 130.8 |


Convenções: inclinação = ângulo do eixo principal da máscara com a vertical (+ = topo para a direita da imagem); Δu > 0 = centroide para a direita; Δv > 0 = para baixo; direção na imagem: 0° = direita, 90° = para cima. Medidas em **pixels** (projeção na imagem). Δc = c(t+1) − c(t) é deslocamento aparente, não velocidade física. Lacunas maiores que o intervalo máximo não são interpoladas (`tracking/gaps.csv`).

**Atributos visuais da máscara validada** (cadeia de referência; medianas das 3 primeiras e das 3 últimas observações da pluma principal; série completa em `tracking/timeseries_*.csv`). Largura e altura são as do retângulo que envolve a máscara. A altura em km é só uma ordem de grandeza (pinhole, distância até a fonte, sem calibração da lente):

| vídeo | momento | horário (UTC) | área (px) | largura (px) | altura (px) | razão largura/altura | centroide (u, v) px | orientação (° da vertical) | fração da imagem (%) | altura aprox. (km) |
|---|---|---|---|---|---|---|---|---|---|---|
| valley_lp_n | início (3 primeiras obs.) | 21:31–21:34 | 2854 | 30 | 122 | 0.295 | (1117, 370) | -1.648 | 0.261 | 1.867 |
| valley_lp_n | fim (3 últimas obs.) | 21:57–21:59 | 166589 | 745 | 426 | 1.749 | (781, 205) | -62.868 | 15.258 | 6.520 |
| valley_pi_w | início (3 primeiras obs.) | 21:29–21:31 | 824 | 31 | 38 | 0.864 | (816, 447) | -19.567 | 0.067 | 0.670 |
| valley_pi_w | fim (3 últimas obs.) | 21:57–21:59 | 41825 | 325 | 263 | 1.226 | (821, 336) | 55.411 | 3.404 | 4.639 |
| valley_sm_e | início (3 primeiras obs.) | 21:30–21:32 | 428 | 22 | 29 | 0.759 | (457, 415) | 24.267 | 0.039 | 1.088 |
| valley_sm_e | fim (3 últimas obs.) | 21:57–21:59 | 16802 | 145 | 172 | 0.849 | (399, 352) | -28.052 | 1.539 | 6.455 |


Série temporal da pluma principal em `valley_lp_n` (cadeia de referência). As séries das outras câmeras e as trajetórias do centroide desenhadas sobre a imagem estão no Anexo D.

![série valley_lp_n](../../yolo_20261205-221315_d384e19df__anotacao/tracking/serie_temporal_valley_lp_n.png)

**Interpretação.** Na cadeia B a pluma principal foi observada em 27 dos 30 quadros com fumaça em Lyons Peak, 31 dos 32 em Los Pinos e nos 30 de San Miguel. Das três máscaras rejeitadas em Lyons Peak, a do quadro 43 só atrasa o início da série em um minuto, e as dos quadros 46 e 49 deixam lacunas de um quadro (120 s entre observações), abaixo do limite de 150 s; a rejeitada em Los Pinos (quadro 43) também só atrasa o início em um minuto. Nenhuma lacuna longa interrompe as séries. Elas começam entre 21:29 e 21:31 UTC, quando a fumaça fica visível, e terminam às 21:59 UTC.

*Área aparente.* Cresce em quase todos os passos (96% em Lyons Peak, 83% em Los Pinos e em San Miguel). Entre o primeiro e o último quarto da série, a mediana aumenta 37 vezes em Lyons Peak, 17 em Los Pinos e 20 em San Miguel. A variação de um quadro para o seguinte tem mediana de 13% a 15%. As quedas são poucas (1 passo em Lyons Peak, 5 em Los Pinos e 5 em San Miguel). As três maiores, de 29% a 71%, ocorrem nos quadros 48 e 49, quando a pluma ainda é pequena e a máscara alterna entre a fumaça rala e a coluna da base (o problema descrito na Q2). Das 7 quedas posteriores, de 0% a 32%, 5 se desfazem no quadro seguinte: são variações da máscara, sobretudo na fronteira com as nuvens, e não encolhimento da pluma.

*Orientação.* Em Lyons Peak a máscara é alongada (razão entre eixos 2,62) e a inclinação muda pouco entre quadros (mediana 2,4°). Nos dois primeiros quadros válidos (21:31 e 21:32 UTC) a coluna está quase vertical (−2° e +3°); a partir de 21:35 a inclinação fica entre −45° e −73°. O extremo, −73°, é o quadro 48, em que a máscara cobre só os tufos de fumaça deitados junto à base; depois a inclinação cresce aos poucos até −64° no fim da sequência. Em San Miguel vai de +19° no primeiro quarto da série a −30° no último. Em Los Pinos a pluma é quase arredondada na projeção (razão 1,61) e a orientação fica mal definida, com saltos de até 67° entre quadros. Nessa vista a inclinação média (−1,8°) não deve ser lida como direção.

*Centroide.* O deslocamento aparente Δc tem mediana de 16,6 px por passo em Lyons Peak, 6,0 em Los Pinos e 3,2 em San Miguel, coerente com a distância (10, 11 e 24 km) e com o quanto do movimento é lateral. O centroide sobe em 69% a 80% dos passos e vai para a esquerda em 96% (Lyons Peak) e 76% (San Miguel), sem direção lateral definida em Los Pinos (40%). Como a pluma é alimentada continuamente, Δc mistura o crescimento da coluna e o transporte do topo pelo vento. Ele não é o deslocamento de uma parcela de ar.

Na cadeia A, a pluma principal tem 23, 10 e 22 observações (77%, 31% e 73% dos quadros com pluma). Em Lyons Peak e San Miguel isso basta para séries com a mesma tendência da cadeia B: inclinação média de −55° e −36° (−51° e −22° na cadeia B) e centroide indo para a esquerda (Δu médio de −0,25 e −0,03 px/s). Em Los Pinos, com as máscaras refeitas sem os cúmulos, há 10 observações seguidas (21:40 a 21:49 UTC). A série é curta, mas a inclinação da base ao centroide (−13 px) tem o mesmo sinal e tamanho que na cadeia B (−14 px).

Pela geometria pinhole e pela distância câmera-fonte, a extensão vertical aparente no fim da sequência é de cerca de 6,5 km em Lyons Peak e San Miguel e 4,5 km em Los Pinos. A coluna atravessa os níveis de 850 a 500 hPa, o que orienta a comparação da Q4.

### Q4. A direção de deslocamento observada é compatível com o vento associado ao local e horário?

A comparação usa só a componente do vento perpendicular à linha de visada (w_lat), que é a única que desloca a pluma para os lados na imagem; w_lat > 0 empurra para a direita. A linha de visada vem do rumo câmera → origem do fogo e foi conferida com o azimute da base da pluma medido no pixel.

| vídeo | linha de visada (°) | direita da imagem (°) | azimute pelo pixel (°) | diferença (°) |
|---|---|---|---|---|
| valley_lp_n | 43.3 ± 6.0 | 133 | 37.5 | -5.8 |
| valley_pi_w | 287.8 ± 5.2 | 18 | 286.5 | -1.2 |
| valley_sm_e | 71.4 ± 2.5 | 161 | 73.3 | 1.9 |


**Inclinação da pluma × vento por nível e câmera** (cadeia de referência; detalhes, incerteza do azimute e deslocamento do centroide no Anexo E):

| nível | valley_lp_n | valley_pi_w | valley_sm_e |
|---|---|---|---|
| 10m | w_lat -0.2 m/s → inconclusivo | w_lat -0.9 m/s → compatível | w_lat 0.3 m/s → inconclusivo |
| 100m | w_lat -0.6 m/s → inconclusivo | w_lat -1.5 m/s → compatível | w_lat 0.4 m/s → inconclusivo |
| 925hPa | w_lat -0.2 m/s → inconclusivo | w_lat -1.3 m/s → compatível | w_lat 0.5 m/s → inconclusivo |
| 850hPa | w_lat -2.6 m/s → compatível | w_lat -3.6 m/s → compatível | w_lat 0.2 m/s → inconclusivo |
| 700hPa | w_lat -7.0 m/s → compatível | w_lat -3.5 m/s → compatível | w_lat -2.8 m/s → compatível |
| 500hPa | w_lat -10.5 m/s → compatível | w_lat 3.5 m/s → incompatível | w_lat -8.7 m/s → compatível |


Bússolas (da esquerda para a direita: valley_lp_n, valley_pi_w, valley_sm_e): vento ERA5 por nível e direções da direita e da esquerda da imagem em cada câmera.

![bússolas das três vistas](bussolas_vistas.png)

**Resumo entre as vistas** (número de câmeras compatível/incompatível/inconclusivo; A = caixas do detector, B = caixas anotadas; o mesmo evento visto de direções diferentes projeta o vento de formas diferentes, então concordância entre vistas é um teste mais forte que uma vista só):

| nível | inclinação (A) | centroide (A) | inclinação (B) | centroide (B) |
|---|---|---|---|---|
| 10m | 1/0/2 | 0/0/3 | 1/0/2 | 0/0/3 |
| 100m | 1/0/2 | 0/0/3 | 1/0/2 | 0/0/3 |
| 925hPa | 1/0/2 | 0/0/3 | 1/0/2 | 0/0/3 |
| 850hPa | 2/0/1 | 1/0/2 | 2/0/1 | 1/0/2 |
| 700hPa | 3/0/0 | 2/0/1 | 3/0/0 | 2/0/1 |
| 500hPa | 2/1/0 | 2/0/1 | 2/1/0 | 2/0/1 |

Distinção explícita: (i) deslocamento aparente na imagem (px); (ii) vento ERA5 em escala de grade (~28 km, 1 h); (iii) nenhuma trajetória foi prevista — isso exigiria modelo físico, condições iniciais e validação independente. Compatibilidade de direção é evidência de associação possível, não de causalidade.


**Dados ERA5 usados** (`data/era5/`):

- Fonte: `cds`; produto: ['reanalysis-era5-single-levels', 'reanalysis-era5-pressure-levels'].
- Variáveis: 10m_u_component_of_wind, 10m_v_component_of_wind, 100m_u_component_of_wind, 100m_v_component_of_wind, 2m_temperature, 2m_dewpoint_temperature, total_precipitation, surface_pressure, u, v, t; níveis de pressão: [1000, 925, 850, 700, 500] hPa.
- Resolução: 0.25° x 0.25° (~28 km) no espaço, 1 h no tempo.
- Associação: espacial = bilinear; temporal = interpolação linear no tempo das componentes u, v e escalares.
- Unidades: u10 [m/s], v10 [m/s], u100 [m/s], v100 [m/s], t2m_C [°C], d2m_C [°C], tp_mm [mm/h], sp_hPa [hPa], u_1000 [m/s], v_1000 [m/s], t_1000_C [°C], u_925 [m/s], v_925 [m/s], t_925_C [°C], u_850 [m/s], v_850 [m/s], t_850_C [°C], u_700 [m/s], v_700 [m/s], t_700_C [°C], u_500 [m/s], v_500 [m/s], t_500_C [°C], rh_pct [%], ws10 [m/s], wdir10_from_deg [° (de onde sopra, 0=N)].
- Convenção: u>0 para Leste, v>0 para Norte (direção PARA onde o vento sopra); wdir10_from_deg = direção meteorológica DE onde sopra.
- Ressalva: ERA5 representa a média em células de ~28 km e 1 h; não descreve o microambiente local.
- Níveis abaixo do terreno no ponto (pressão à superfície menor que o nível; valores extrapolados), ignorados na comparação: [1000] hPa.

| vídeo | período UTC | ponto | incerteza ponto (m) | célula da grade | dist. até célula (m) | quadros |
|---|---|---|---|---|---|---|
| valley_sm_e | 2020-09-05T18:00:00Z → 2020-09-06T00:00:00Z | fonte da pluma (32.765615, -116.692705) | 1000 | [32.75, -116.75] | 5632 | 71 |
| valley_pi_w | 2020-09-05T18:00:00Z → 2020-09-06T00:00:00Z | fonte da pluma (32.765615, -116.692705) | 1000 | [32.75, -116.75] | 5632 | 75 |
| valley_lp_n | 2020-09-05T18:00:00Z → 2020-09-06T00:00:00Z | fonte da pluma (32.765615, -116.692705) | 1000 | [32.75, -116.75] | 5632 | 73 |

**Interpretação.** A inclinação observada tem o sinal da componente lateral do vento em altitude e não o do vento de superfície. Entre 20 e 22 UTC, o ERA5 no ponto de origem do fogo dá vento de NE fraco perto do solo (1,1 m/s a 10 m; 1,6 m/s a 925 hPa), de ENE a 850 hPa (5,9 m/s, de 70°), de leste a 700 hPa (10,0 m/s, de 87°) e de SE a 500 hPa (10,5 m/s, de 127°). Acima de 850 hPa o ar se move para oeste e noroeste, que é para onde a pluma deriva nas três imagens. Nos horários das imagens, o ERA5 também dá ar muito quente e seco junto ao solo (41 a 42 °C a 2 m, umidade relativa de 11% a 12%, ponto de orvalho de 6 °C), 32 °C a 850 hPa e nenhuma precipitação (`data/era5/era5_frames_*.csv`).

O teste é feito pelo sinal da componente lateral w_lat em cada câmera, já que só ela produz deslocamento horizontal na imagem. Na cadeia B, a inclinação base→centroide é compatível em 3 de 3 vistas a 700 hPa, 2 de 3 a 850 hPa (San Miguel inconclusiva, w_lat de −0,07 a +0,44 m/s dentro da incerteza do azimute) e 2 de 3 a 500 hPa. O caso incompatível é Los Pinos a 500 hPa: essa câmera olha para 288°, e os ventos de 700 e 500 hPa (para 267° e 307°) ficam de lados opostos da linha de visada. Nessa vista a pluma se afasta da câmera (w_los de +9 a +10 m/s) com pouca componente lateral e aparece quase vertical, com leve inclinação para a esquerda (−14 px, IC95 −19 a −10). Isso concorda com os níveis até 700 hPa e contradiz 500 hPa. Em Lyons Peak, onde o vento de 500 hPa é quase perpendicular à visada (w_lat −10,5 m/s, w_los −1,1 m/s), a inclinação é a mais forte (−161 px) e o sinal de Δu concorda com o de w_lat em 96% dos passos.

O deslocamento do centroide dá o mesmo resultado com menos força, porque mistura crescimento e transporte: compatível a 700 e 500 hPa em Lyons Peak e San Miguel e inconclusivo em Los Pinos, onde Δu não difere de zero. A cadeia A, só com o detector, chega ao mesmo resultado da cadeia B nas três vistas: inclinação compatível a 700 hPa em todas (Lyons Peak −159 px, San Miguel −36 px, Los Pinos −13 px), a 850 hPa em duas e a 500 hPa em duas, com o mesmo caso incompatível (Los Pinos a 500 hPa). Antes da correção das máscaras de Los Pinos, que juntavam os cúmulos à pluma, essa vista tinha só 5 observações e ficava inconclusiva.

Em superfície o resultado é inconclusivo em duas vistas porque o vento é fraco e quase na linha de visada. Esse vento também não é confiável aqui: a mesma reanálise, extraída por interpolação bilinear no ponto do fogo (CDS) e pela célula mais próxima (Open-Meteo), dá 1,1 m/s de 55° e 0,5 m/s de 332°. A concordância entre três vistas de direções diferentes, com a altura aparente da coluna chegando à faixa de 700 a 500 hPa, é evidência de que a forma da pluma acompanha o vento nesses níveis. Ela não prova causalidade e não substitui uma trajetória calculada por um modelo físico.

#### Relação com o modelo de pluma gaussiana

A figura de contexto mostra o modelo de pluma gaussiana: a fumaça sobe da chaminé de altura h, ganha a sobrelevação Δh pelo empuxo e pela quantidade de movimento, e a partir da altura efetiva H = h + Δh a linha central fica horizontal, carregada pelo vento U na direção x, com perfis de concentração gaussianos que se alargam (σy e σz) a jusante:

C(x, y, z) = Q / (2π U σy σz) · exp(−y² / 2σy²) · [exp(−(z − H)² / 2σz²) + exp(−(z + H)² / 2σz²)]

A vista de Lyons Peak é a mais parecida com essa figura, porque o vento de 500 hPa é quase perpendicular à linha de visada. Nos primeiros minutos a coluna sobe quase vertical (−2° e +3° às 21:31 e 21:32 UTC) e, conforme alcança níveis com vento lateral mais forte (w_lat de −2,6 m/s a 850 hPa e −10,5 m/s a 500 hPa), a linha central se curva até cerca de −64° no fim da sequência.

O modelo não foi usado para prever a pluma, e aqui ele não se aplica diretamente. Ele supõe regime permanente, fonte pontual com emissão Q constante, vento U uniforme com a altura e terreno plano. O incêndio é uma fonte de área que cresce no tempo, com empuxo forte o bastante para formar pirocúmulo; o vento gira de ENE a 850 hPa para SE a 500 hPa; o terreno é montanhoso. A câmera também não mede concentração: o que se vê é a opacidade integrada ao longo da linha de visada, que só seria comparável à concentração integrada do modelo com calibração radiométrica. Uma previsão de trajetória exigiria a taxa de emissão ou o fluxo de calor do fogo (para Δh), o vento na altura da pluma, uma hipótese de estabilidade atmosférica (para σy e σz) e validação com observações independentes, como imagens de satélite da fumaça. Isso corresponde ao item (iii) da seção 8 do enunciado e fica fora deste trabalho.

### Q5. A super-resolução melhora a detecção ou a segmentação em baixa resolução sem introduzir erros relevantes?

Imagens de teste (40, 32 com pluma) reduzidas 4× e reampliadas.

| método | AP50 | precisão | revocação | f1 | psnr | ssim | psnr_plume | edge_ratio_plume | edge_ratio_background | sam_iou_vs_original | sam_boundary_f1_vs_original |
|---|---|---|---|---|---|---|---|---|---|---|---|
| original | 0.525 | 0.552 | 0.485 | 0.516 | — | — | — | — | — | — | — |
| bicubic | 0.356 | 0.600 | 0.364 | 0.453 | 30.921 | 0.850 | 36.592 | 0.084 | 0.028 | 0.896 | 0.923 |
| FSRCNN | 0.342 | 0.600 | 0.364 | 0.453 | 30.582 | 0.836 | 35.786 | 0.192 | 0.078 | 0.886 | 0.915 |
| ESPCN | 0.336 | 0.765 | 0.394 | 0.520 | 30.631 | 0.838 | 35.816 | 0.118 | 0.042 | 0.909 | 0.918 |

![resumo super-resolução](../superres/superres_resumo.png)

Figura: recorte em volta da pluma no original e em cada método, com o contorno da máscara do SAM (amarelo), seguido do mapa |método − original| ×4 (outras comparações no Anexo F).

Leitura: compare cada método de SR com a **bicúbica** (mesma informação de entrada). `edge_ratio_plume` > 1 indica mais detalhe de alta frequência que o original, ou seja, textura inventada; `sam_iou_vs_original` mede o quanto a máscara se afasta da obtida na imagem original.

**Interpretação.** Não de forma consistente. Nas 40 imagens de teste (32 com pluma), reduzidas 4 vezes e reampliadas, a detecção do modelo final cai com qualquer método: AP50 de 0,525 no original para 0,356 com a bicúbica, 0,342 com FSRCNN e 0,336 com ESPCN. No limiar de operação (0,25), a ESPCN tem menos falsos positivos (precisão 0,77 contra 0,60 da bicúbica) e recupera uma detecção que a bicúbica perde, o que leva o F1 a 0,52 (0,45 na bicúbica, 0,52 no original); a FSRCNN fica igual à bicúbica. Na comparação pareada com o original, cada método perde 3 detecções, e só a ESPCN recupera uma. A diferença de uma imagem em 32, com AP50 menor, não sustenta a conclusão de que a ESPCN melhora a detecção. A fidelidade também é melhor na bicúbica (PSNR 30,9 dB e SSIM 0,850, contra 30,6 dB e cerca de 0,84).

Na segmentação com a mesma caixa anotada, a máscara pouco muda: IoU com a máscara da imagem original de 0,896 (bicúbica), 0,886 (FSRCNN) e 0,909 (ESPCN). A forma da pluma, na escala de dezenas de pixels, sobrevive à redução, e a diferença de 0,013 a favor da ESPCN é pequena para 32 imagens. As redes devolvem mais energia de bordas dentro da pluma que a bicúbica (0,19 e 0,12 contra 0,08 da energia do original). Como continuam muito abaixo do original, não há sinal de textura inventada em excesso. Nos mapas de diferença do Valley Fire o erro fica no terreno texturizado, e o contorno da pluma, que é suave, quase não muda entre métodos. Na fumaça pequena do Pyro-SDIS (poucas dezenas de pixels), o núcleo claro perde detalhe em todos os métodos e nenhum o recupera.

O teste tem limites. A degradação é sintética (redução por média de área), não a de uma câmera de baixa resolução real. O detector trabalha a 640 px, de modo que parte da resolução já é descartada mesmo no original. Os modelos FSRCNN e ESPCN foram treinados com imagens genéricas, não com fumaça. Com esses limites, a super-resolução não se justifica neste fluxo.

## 6. Incertezas e limitações

- **Resolução**: atributos em pixels dependem da distância e do zoom; plumas distantes ocupam poucos pixels e têm bordas difusas.
- **Geolocalização**: incerteza da posição da câmera ±30 m; azimute da câmera ±5°, propagado para w_lat (coluna 'w_lat c/ incerteza az.' no Anexo E).
- **Tempo**: incerteza do relógio de 1 s, desprezível frente à resolução horária do ERA5.
- **Escala meteorológica**: o ERA5 (~28 km, 1 h) não representa rajadas nem efeitos locais (prédios, relevo); o vento a 10 m pode diferir do vento na altura da pluma — por isso são comparados vários níveis.
- **Perspectiva**: só a componente lateral do vento é observável; deslocamento na linha de visada é invisível.
- **Máscaras**: propostas do SAM; somente máscaras validadas (revisão manual ou QC) entram nos atributos.
- **Generalização**: as métricas valem para os cenários do conjunto de teste; poucos vídeos implicam intervalos de confiança largos.
- **Teste com um único evento**: as três vistas são do mesmo incêndio, e quadros separados por 60 s são muito correlacionados. As métricas do Valley Fire descrevem esse cenário e têm incerteza maior do que o número de caixas sugere.
- **Teste não totalmente cego**: as versões 2 (zoom digital) e 3 (incêndios acrescentados) do detector foram motivadas pelos resultados das versões anteriores no teste; a escolha entre os seis treinos usou só a validação, mas os números finais no Valley Fire são otimistas. Ver seção 4.
- **Revisão das máscaras**: na cadeia B, 29 máscaras foram revisadas pelo autor na janela interativa e 20 por um assistente de IA (Claude), por inspeção visual de recortes ampliados; as 43 restantes entram nos atributos pelo controle automático de qualidade. Na cadeia A, as 69 foram revisadas: 59 pelo autor na janela interativa e 10 pelo assistente na segunda rodada de correções pedida pelo autor; as máscaras refeitas nas duas rodadas estão em `segmentation/review_decisions_correcao*.yaml`. Em Los Pinos (quadros 60 e 61) o topo da pluma continua com um pouco de cúmulo, porque tem a mesma cor e as tentativas de separar pioraram a máscara.
- **Rótulos dos incêndios acrescentados**: os quadros de Holy, Bobcat, Bridge (Marconi) e Palisades foram anotados pelo assistente de IA a partir das sugestões do Pyronear e conferidos pelo autor, que alterou 11 quadros da fase inicial (`data/metadata/anotacao_procedencia.yaml`). O detector final foi treinado com a versão anterior à conferência; o retreino com os rótulos revisados ficou abaixo na validação e não foi adotado.
- **Vento de superfície**: no relevo da região o vento de 10 m do ERA5 muda muito entre células vizinhas (1,1 m/s de 55° por interpolação bilinear; 0,5 m/s de 332° na célula mais próxima). Por isso a conclusão da Q4 se apoia nos níveis de 850 a 500 hPa. O nível de 1000 hPa está abaixo do terreno (pressão à superfície ~932 hPa) e foi descartado.
- **Medidas métricas aproximadas**: a conversão pinhole usa a distância até o ponto de origem do fogo e ignora a distorção da lente grande-angular (a pluma de Lyons Peak está a ~43° do eixo) e o fato de a pluma se afastar desse ponto. As alturas de 4,5 a 6,5 km indicam ordem de grandeza.
- **Período curto**: as sequências do FIgLib terminam cerca de 35 min após o início visível da fumaça; a evolução posterior da pluma não foi observada.

## 7. Reprodutibilidade

- Código: `run.py` + `pluma/*.py` (SHA-256 do conteúdo `5454af685186`); configuração `config/config.yaml` (sha ebec3f4d4d4e).
- Ambiente: `{'python': '3.11.9', 'platform': 'Windows-10-10.0.26300-SP0', 'ultralytics': '8.4.227', 'torch': '2.11.0+cu128', 'cv2': '4.14.0', 'numpy': '2.4.6', 'pandas': '3.1.2', 'xarray': '2026.9.0'}`.
- Dados: versão `d384e19df`; pesos `models/yolo_20261205-221315_d384e19df/weights/best.pt`; previsões em `outputs/yolo_20261205-221315_d384e19df/`.
- Registro de todas as etapas: `experiments/registry.jsonl`.
- Para repetir: `python run.py fetch && python run.py extract && python run.py split && python run.py train && python run.py evaluate && python run.py analyze` (rótulos versionados em `data/labels/`).

## 8. Conclusões

**Q1.** O detector final identifica a pluma do Valley Fire em metade dos quadros (AP50 = 0,529, revocação 0,511), com desempenho bom em Lyons Peak e San Miguel (revocação 0,70 e 0,73) e ruim em Los Pinos (0,125), onde a pluma se funde a cúmulos na contraluz. A melhora em relação à primeira versão (AP50 0,017) veio de dados: o detector só passou a acertar plumas grandes quando o treino passou a ter plumas grandes. Nuvens próximas da pluma e plumas pequenas do início continuam sendo os principais erros.

**Q2.** Com uma caixa correta, o SAM representa bem a forma visível (estabilidade 0,94; das 49 máscaras revisadas, 38 aceitas, 7 refeitas e 4 rejeitadas). Os erros aparecem quando a fumaça rala se separa da coluna, quando o pirocúmulo se funde aos cúmulos e quando uma nuvem branca ou o terreno em sombra encosta na pluma. A estabilidade alta das máscaras de nuvem mostra que ela não substitui a revisão.

**Q3.** Em cerca de 30 min a área aparente cresce de 17 a 37 vezes, a pluma se inclina para a esquerda em Lyons Peak (até −64° no fim) e San Miguel (de +19° a −30°), e o centroide sobe e vai para a esquerda. Em Los Pinos, onde a pluma se afasta da câmera, a orientação na imagem é mal definida.

**Q4.** O lado para onde a pluma se inclina é compatível com a componente lateral do vento ERA5 a 700 hPa nas três vistas, e a 850 e 500 hPa em duas, tanto com as caixas anotadas quanto com as do detector. Com o vento de superfície (1 a 2 m/s) o resultado é inconclusivo. A pluma acompanha o vento de níveis médios, que é a faixa de altura que ela alcança.

**Q5.** A super-resolução não recuperou a perda causada pela redução de 4 vezes e não foi melhor que a bicúbica de forma consistente (a ESPCN ganhou uma detecção em 32 imagens, com AP50 menor).

Os próximos passos que mais mudariam esses resultados são incluir no treino plumas que se misturam a nuvens (o caso de Los Pinos e do Palisades), manter várias detecções por quadro e escolher a pluma pelo rastreamento em vez da confiança, e calibrar a geometria das câmeras para converter as medidas aparentes em metros com incerteza conhecida.

## Anexos

Tabelas completas e figuras complementares das seções 2 a 5. Os números citados no texto vêm destas tabelas e dos arquivos indicados em cada uma.

### Anexo A. Metadados, condições de captura e pré-processamento

| id | grupo | uso | câmera | resolução | início (UTC) | início (local) | fuso | ± tempo (s) | câmera lat, lon | ± loc. (m) | visada |
|---|---|---|---|---|---|---|---|---|---|---|---|
| valley_sm_e | valley2020 | teste + análise | HPWREN San Miguel (west of Jamul) | 3072x2048 | 2020-09-05 20:49:29 | 2020-09-05 13:49:29 | America/Los_Angeles | 1 | 32.69686, -116.93612 | 30 | 71.4° ± 2.5° (rumo câmera→fonte (coordenadas)) |
| valley_pi_w | valley2020 | teste + análise | HPWREN Los Pinos (south of Pine Valley) | 2048x1536 | 2020-09-05 20:45:09 | 2020-09-05 13:45:09 | America/Los_Angeles | 1 | 32.73467, -116.57775 | 30 | 287.8° ± 5.2° (rumo câmera→fonte (coordenadas)) |
| valley_lp_n | valley2020 | teste + análise | HPWREN Lyons Peak (east of Jamul) | 3072x2048 | 2020-09-05 20:47:01 | 2020-09-05 13:47:01 | America/Los_Angeles | 1 | 32.70153, -116.76457 | 30 | 43.3° ± 6.0° (rumo câmera→fonte (coordenadas)) |
| cranston_hp_n | site_hp | treino/val. | HPWREN High Point (Palomar Mountain) | 2048x1536 | 2018-07-25 18:15:25 | 2018-07-25 11:15:25 | America/Los_Angeles | 1 | 33.36302, -116.83622 | 30 | eixo 0° ± 5° |
| pauma_bh_w | site_bh | treino/val. | HPWREN Boucher Hill (Palomar Mountain) | 2048x1536 | 2019-06-10 19:42:16 | 2019-06-10 12:42:16 | America/Los_Angeles | 1 | 33.33462, -116.91938 | 30 | eixo 270° ± 5° |
| fairview_bh_n | site_bh | treino/val. | HPWREN Boucher Hill (Palomar Mountain) | 3072x2048 | 2022-09-05 22:04:09 | 2022-09-05 15:04:09 | America/Los_Angeles | 1 | 33.33462, -116.91938 | 30 | eixo 0° ± 5° |
| ranch2_wilson_e | site_wilson | treino/val. | HPWREN Mount Wilson Observatory | 3072x2048 | 2020-08-13 21:20:52 | 2020-08-13 14:20:52 | America/Los_Angeles | 1 | 34.22451, -118.05867 | 30 | eixo 90° ± 5° |
| bridge_stgo_e | site_stgo | treino/val. | HPWREN Santiago Peak (Orange County) | 3072x2048 | 2024-09-09 19:28:35 | 2024-09-09 12:28:35 | America/Los_Angeles | 1 | 33.71115, -117.5341 | 30 | eixo 90° ± 5° |
| springs_om_n | site_om | treino/val. | HPWREN Otay Mountain | 3072x2048 | 2020-08-07 00:55:35 | 2020-08-06 17:55:35 | America/Los_Angeles | 1 | 32.5948, -116.8447 | 30 | eixo 0° ± 5° |
| bobcat_wilson_e | site_wilson | treino/val. | HPWREN Mount Wilson Observatory | 3072x2048 | 2020-09-06 18:26:52 | 2020-09-06 11:26:52 | America/Los_Angeles | 1 | 34.22451, -118.05867 | 30 | eixo 90° ± 5° |
| holy_sp_s | site_stgo | treino/val. | HPWREN Santiago Peak | 3072x2048 | 2018-08-06 19:23:30 | 2018-08-06 12:23:30 | America/Los_Angeles | 1 | 33.71115, -117.5341 | 30 | eixo 180° ± 5° |
| bridge_marconi_n | site_marconi | treino/val. | HPWREN Upper Talega (Marconi) | 3072x2048 | 2024-09-09 19:42:38 | 2024-09-09 12:42:38 | America/Los_Angeles | 1 | 33.5191, -117.48096 | 30 | eixo 0° ± 5° |
| palisades_69bravo_e | site_69bravo | treino/val. | HPWREN LA County FD Helibase 69Bravo | 3072x2048 | 2025-01-07 17:44:02 | 2025-01-07 09:44:02 | America/Los_Angeles | 1 | 34.07458, -118.62789 | 30 | eixo 90° ± 5° |


**Condições de captura de todas as sequências:**

| id | iluminação | céu | fundo | cor da pluma | zoom | distância | notas |
|---|---|---|---|---|---|---|---|
| valley_sm_e | sol de tarde, luz lateral | parcialmente nublado (cúmulos) | céu e montanhas | cinza a branca (pirocúmulo no topo) | fixo (grande-angular ~90°) | ~24 km | Pluma inteira visível, sem chamas. Torres e antenas no primeiro plano. Cúmulos naturais no mesmo quadro (confusores). |
| valley_pi_w | sol de tarde, contraluz parcial (olhando para oeste) | parcialmente nublado (cúmulos baixos) | céu | cinza escura na base, branca no topo | fixo (grande-angular ~90°) | ~11 km | Pluma se mistura aos cúmulos no topo — caso difícil de separação fumaça x nuvem. Cabo pendurado no canto superior. |
| valley_lp_n | sol de tarde | parcialmente nublado (cúmulos) | céu e montanhas | cinza escura | fixo (grande-angular ~90°) | ~10 km | Pluma na borda direita (43° do eixo): forte distorção da lente. Mancha de sujeira na lente perto da pluma (artefato). |
| cranston_hp_n | sol de meio-dia | poucas nuvens | céu e serra distante | branca/cinza | — | dezenas de km | Cranston Fire (Riverside County). Pluma pequena e distante, cúmulos ao lado. |
| pauma_bh_w | tarde, céu velado | cirros/altostratus | céu e vale | branca | — | ~5-10 km | Pauma Fire. Fumaça branca sobre céu com nuvens altas (confusão fumaça x nuvem). Antena no primeiro plano. |
| fairview_bh_n | tarde | limpo | céu atrás da serra | branca (pirocúmulo) | — | dezenas de km | Fairview Fire (Hemet). Pirocúmulo que parece nuvem — caso difícil. |
| ranch2_wilson_e | tarde | parcialmente nublado | céu e montanhas | cinza escura | — | ~15-20 km | Ranch 2 Fire (Azusa). Pluma escura compacta; domos do observatório no primeiro plano. |
| bridge_stgo_e | tarde, céu esbranquiçado | névoa/fumaça difusa | céu | cinza | — | dezenas de km | Bridge Fire. Grande coluna sobre fundo enfumaçado (névoa sem fonte definida NÃO é pluma). |
| springs_om_n | fim de tarde, contraluz lateral | limpo com névoa baixa | montanhas | branca, baixa | — | ~15 km | Springs Fire. Fumaça baixa contra as montanhas e névoa — baixo contraste. |
| bobcat_wilson_e | fim da manhã a meio-dia | parcialmente nublado (cúmulos e cirros) | céu e montanhas | cinza, branca no topo (pirocúmulo) | — | não estimada | Bobcat Fire. Coluna vertical alta com pirocúmulo que encosta nos cúmulos; domos do observatório no primeiro plano. |
| holy_sp_s | meio-dia a início da tarde | limpo | céu e montanhas | cinza a marrom | — | não estimada | Holy Fire. Coluna grande que se curva com o vento e ocupa boa parte do quadro; torre no primeiro plano. A legenda gravada na imagem identifica a câmera como Santiago Peak South (mesmo sítio de bridge_stgo_e). |
| bridge_marconi_n | início da tarde | névoa/fumaça difusa | céu acima da serra | branca (pirocúmulo) | — | dezenas de km | Bridge Fire (mesmo incêndio de bridge_stgo_e, outra câmera e outro sítio). Pirocúmulo branco acima do horizonte, base escondida atrás da serra. |
| palisades_69bravo_e | manhã | parcialmente nublado (nuvens estratiformes) | céu e serra | marrom a cinza | — | não estimada | Palisades Fire. Pluma baixa e longa, deitada pelo vento forte, logo abaixo de uma faixa de nuvens (confusão fumaça x nuvem). Usada na VALIDAÇÃO para ela conter plumas grandes. |


**Pré-processamento por sequência** (`data/interim/transforms_log.json`):

| video_id | frame_interval_s_median | duration_s | extract_fps_effective | original_size | output_size | n_extracted | n_auto_negative | start_time_utc |
|---|---|---|---|---|---|---|---|---|
| valley_sm_e | 60 | 4200 | 0.017 | [3072, 2048] | [1280, 853] | 71 | 39 | 2020-09-05T20:49:29.000Z |
| valley_pi_w | 60 | 4440 | 0.017 | [2048, 1536] | [1280, 960] | 75 | 39 | 2020-09-05T20:45:09.000Z |
| valley_lp_n | 60 | 4320 | 0.017 | [3072, 2048] | [1280, 853] | 73 | 39 | 2020-09-05T20:47:01.000Z |
| cranston_hp_n | 120 | 4800 | 0.008 | [2048, 1536] | [1280, 960] | 41 | 20 | 2018-07-25T18:15:25.000Z |
| pauma_bh_w | 120 | 4680 | 0.008 | [2048, 1536] | [1280, 960] | 40 | 19 | 2019-06-10T19:42:16.000Z |
| fairview_bh_n | 120 | 4680 | 0.008 | [3072, 2048] | [1280, 853] | 40 | 18 | 2022-09-05T22:05:09.000Z |
| ranch2_wilson_e | 120 | 4620 | 0.008 | [3072, 2048] | [1280, 853] | 38 | 18 | 2020-08-13T21:21:52.000Z |
| bridge_stgo_e | 120 | 4679 | 0.008 | [3072, 2048] | [1280, 853] | 40 | 20 | 2024-09-09T19:28:35.000Z |
| springs_om_n | 120 | 4740 | 0.008 | [3072, 2048] | [1280, 853] | 33 | 13 | 2020-08-07T00:55:35.000Z |
| bobcat_wilson_e | 120 | 4800 | 0.008 | [3072, 2048] | [1280, 853] | 41 | 20 | 2020-09-06T18:26:52.000Z |
| holy_sp_s | 120 | 4740 | 0.008 | [3072, 2048] | [1280, 853] | 36 | 17 | 2018-08-06T19:23:30.000Z |
| bridge_marconi_n | 120 | 4800 | 0.008 | [3072, 2048] | [1280, 853] | 41 | 20 | 2024-09-09T19:42:38.000Z |
| palisades_69bravo_e | 120 | 4679 | 0.008 | [3072, 2048] | [1280, 853] | 40 | 19 | 2025-01-07T17:44:02.000Z |

### Anexo B. Detector: aumento por zoom, erros, curvas de treino e revocação por condição



![curvas de treino](../../../models/yolo_20261205-221315_d384e19df/results.png)

**Revocação por brilho médio da imagem (terços):**

| faixa | caixas | revocação | IoU médio |
|---|---|---|---|
| (0.289, 0.415] | 107 | 0.467 | 0.334 |
| (0.415, 0.439] | 107 | 0.346 | 0.237 |
| (0.439, 0.54] | 107 | 0.318 | 0.227 |

**Revocação por contraste global da imagem (terços):**

| faixa | caixas | revocação | IoU médio |
|---|---|---|---|
| (0.138, 0.223] | 107 | 0.383 | 0.262 |
| (0.223, 0.274] | 107 | 0.327 | 0.247 |
| (0.274, 0.337] | 107 | 0.421 | 0.289 |

**Revocação por contraste pluma-fundo (terços):**

| faixa | caixas | revocação | IoU médio |
|---|---|---|---|
| (-0.0009425, 0.0313] | 107 | 0.290 | 0.209 |
| (0.0313, 0.0605] | 107 | 0.374 | 0.257 |
| (0.0605, 0.224] | 107 | 0.467 | 0.333 |

**Revocação por fração da imagem ocupada pela caixa anotada (terços; tamanho aparente/distância):**

| faixa | caixas | revocação | IoU médio |
|---|---|---|---|
| (-0.0009414, 0.000757] | 107 | 0.271 | 0.178 |
| (0.000757, 0.00881] | 110 | 0.373 | 0.276 |
| (0.00881, 0.321] | 104 | 0.490 | 0.346 |

**Revocação por fonte dos dados:**

| faixa | caixas | revocação | IoU médio |
|---|---|---|---|
| Pyro-SDIS | 175 | 0.297 | 0.209 |
| vídeo:site_69bravo | 18 | 0.056 | 0.033 |
| vídeo:site_bh | 36 | 0.583 | 0.426 |
| vídeo:valley2020 | 92 | 0.511 | 0.359 |

**Revocação por iluminação:**

| faixa | caixas | revocação | IoU médio |
|---|---|---|---|
| manhã | 18 | 0.056 | 0.033 |
| sol de tarde | 30 | 0.700 | 0.489 |
| sol de tarde, contraluz parcial (olhando para oeste) | 32 | 0.125 | 0.081 |
| sol de tarde, luz lateral | 30 | 0.733 | 0.524 |
| tarde | 18 | 1.000 | 0.710 |
| tarde, céu velado | 18 | 0.167 | 0.142 |

**Revocação por céu:**

| faixa | caixas | revocação | IoU médio |
|---|---|---|---|
| cirros/altostratus | 18 | 0.167 | 0.142 |
| limpo | 18 | 1.000 | 0.710 |
| parcialmente nublado (cúmulos baixos) | 32 | 0.125 | 0.081 |
| parcialmente nublado (cúmulos) | 60 | 0.717 | 0.506 |
| parcialmente nublado (nuvens estratiformes) | 18 | 0.056 | 0.033 |

**Revocação por fundo:**

| faixa | caixas | revocação | IoU médio |
|---|---|---|---|
| céu | 32 | 0.125 | 0.081 |
| céu atrás da serra | 18 | 1.000 | 0.710 |
| céu e montanhas | 60 | 0.717 | 0.506 |
| céu e serra | 18 | 0.056 | 0.033 |
| céu e vale | 18 | 0.167 | 0.142 |

**Revocação por cor da pluma:**

| faixa | caixas | revocação | IoU médio |
|---|---|---|---|
| branca | 18 | 0.167 | 0.142 |
| branca (pirocúmulo) | 18 | 1.000 | 0.710 |
| cinza a branca (pirocúmulo no topo) | 30 | 0.733 | 0.524 |
| cinza escura | 30 | 0.700 | 0.489 |
| cinza escura na base, branca no topo | 32 | 0.125 | 0.081 |
| marrom a cinza | 18 | 0.056 | 0.033 |

**Revocação por distância câmera-pluma:**

| faixa | caixas | revocação | IoU médio |
|---|---|---|---|
| dezenas de km | 18 | 1.000 | 0.710 |
| não estimada | 18 | 0.056 | 0.033 |
| ~10 km | 30 | 0.700 | 0.489 |
| ~11 km | 32 | 0.125 | 0.081 |
| ~24 km | 30 | 0.733 | 0.524 |
| ~5-10 km | 18 | 0.167 | 0.142 |

![revocação por condição](../detection_eval/recall_por_condicao.png)

### Anexo C. Máscaras: revisões e exemplos

### Anexo D. Séries temporais e trajetórias do centroide


![série valley_pi_w](../../yolo_20261205-221315_d384e19df__anotacao/tracking/serie_temporal_valley_pi_w.png)


![série valley_sm_e](../../yolo_20261205-221315_d384e19df__anotacao/tracking/serie_temporal_valley_sm_e.png)


### Anexo E. Vento × imagem por câmera (cadeia de referência)

**valley_lp_n** — linha de visada câmera→pluma 43.3° ± 6.0° (rumo câmera→fonte (coordenadas)); direita da imagem = 133°.

Verificação da georreferência: o azimute da base da pluma estimado pelo pixel (eixo 0°, HFOV 90°, modelo pinhole) é 37.5°, contra 43.3° pelas coordenadas (diferença -5.8°; inclui a distorção da lente grande-angular e a incerteza do eixo).

| nível | vel. (m/s) | de (°) | w_lat (m/s) | w_los (m/s) | w_lat c/ incerteza az. | centroide | inclinação | concord. quadro a quadro |
|---|---|---|---|---|---|---|---|---|
| 10m | 1.123 | 54.575 | -0.219 | -1.101 | [-0.33, -0.1] | inconclusivo (vento quase na linha de visada ou sinal sensível ao azimute) | inconclusivo (vento quase na linha de visada ou sinal sensível ao azimute) | 0.962 |
| 100m | 1.959 | 59.661 | -0.552 | -1.880 | [-0.75, -0.35] | inconclusivo (vento quase na linha de visada ou sinal sensível ao azimute) | inconclusivo (vento quase na linha de visada ou sinal sensível ao azimute) | 0.962 |
| 925hPa | 1.563 | 50.981 | -0.209 | -1.549 | [-0.37, -0.05] | inconclusivo (vento quase na linha de visada ou sinal sensível ao azimute) | inconclusivo (vento quase na linha de visada ou sinal sensível ao azimute) | 0.962 |
| 850hPa | 5.888 | 69.490 | -2.598 | -5.284 | [-3.14, -2.03] | compatível | compatível | 0.962 |
| 700hPa | 10.017 | 87.269 | -6.953 | -7.210 | [-7.67, -6.16] | compatível | compatível | 0.962 |
| 500hPa | 10.542 | 127.3 | -10.485 | -1.098 | [-10.54, -10.31] | compatível | compatível | 0.962 |


Observado: Δu/Δt médio -0.23 px/s (IC95 bootstrap [-0.28, -0.18]); inclinação base→centroide média -161.5 px (IC95 [-198.81, -122.45]). Valores positivos = para a direita da imagem.

![vento x deslocamento valley_lp_n](../../yolo_20261205-221315_d384e19df__anotacao/wind/vento_vs_deslocamento_valley_lp_n.png)

**valley_pi_w** — linha de visada câmera→pluma 287.8° ± 5.2° (rumo câmera→fonte (coordenadas)); direita da imagem = 18°.

Verificação da georreferência: o azimute da base da pluma estimado pelo pixel (eixo 270°, HFOV 90°, modelo pinhole) é 286.5°, contra 287.8° pelas coordenadas (diferença -1.2°; inclui a distorção da lente grande-angular e a incerteza do eixo).

| nível | vel. (m/s) | de (°) | w_lat (m/s) | w_los (m/s) | w_lat c/ incerteza az. | centroide | inclinação | concord. quadro a quadro |
|---|---|---|---|---|---|---|---|---|
| 10m | 1.128 | 54.841 | -0.900 | 0.680 | [-0.96, -0.83] | inconclusivo (sem deslocamento/inclinação lateral significativa) | compatível | 0.500 |
| 100m | 1.964 | 59.816 | -1.459 | 1.315 | [-1.57, -1.33] | inconclusivo (sem deslocamento/inclinação lateral significativa) | compatível | 0.500 |
| 925hPa | 1.565 | 51.268 | -1.305 | 0.863 | [-1.38, -1.22] | inconclusivo (sem deslocamento/inclinação lateral significativa) | compatível | 0.500 |
| 850hPa | 5.883 | 69.675 | -3.630 | 4.629 | [-4.04, -3.19] | inconclusivo (sem deslocamento/inclinação lateral significativa) | compatível | 0.500 |
| 700hPa | 10.015 | 87.413 | -3.485 | 9.388 | [-4.32, -2.62] | inconclusivo (sem deslocamento/inclinação lateral significativa) | compatível | 0.500 |
| 500hPa | 10.476 | 127.0 | 3.453 | 9.891 | [2.54, 4.34] | inconclusivo (sem deslocamento/inclinação lateral significativa) | incompatível | 0.500 |


Observado: Δu/Δt médio 0.00 px/s (IC95 bootstrap [-0.04, 0.05]); inclinação base→centroide média -14.4 px (IC95 [-18.96, -9.93]). Valores positivos = para a direita da imagem.

![vento x deslocamento valley_pi_w](../../yolo_20261205-221315_d384e19df__anotacao/wind/vento_vs_deslocamento_valley_pi_w.png)

**valley_sm_e** — linha de visada câmera→pluma 71.4° ± 2.5° (rumo câmera→fonte (coordenadas)); direita da imagem = 161°.

Verificação da georreferência: o azimute da base da pluma estimado pelo pixel (eixo 90°, HFOV 90°, modelo pinhole) é 73.3°, contra 71.4° pelas coordenadas (diferença 1.9°; inclui a distorção da lente grande-angular e a incerteza do eixo).

| nível | vel. (m/s) | de (°) | w_lat (m/s) | w_los (m/s) | w_lat c/ incerteza az. | centroide | inclinação | concord. quadro a quadro |
|---|---|---|---|---|---|---|---|---|
| 10m | 1.125 | 54.707 | 0.323 | -1.078 | [0.28, 0.37] | inconclusivo (vento quase na linha de visada ou sinal sensível ao azimute) | inconclusivo (vento quase na linha de visada ou sinal sensível ao azimute) | 0.083 |
| 100m | 1.961 | 59.738 | 0.396 | -1.921 | [0.31, 0.48] | inconclusivo (vento quase na linha de visada ou sinal sensível ao azimute) | inconclusivo (vento quase na linha de visada ou sinal sensível ao azimute) | 0.083 |
| 925hPa | 1.564 | 51.123 | 0.541 | -1.467 | [0.48, 0.6] | inconclusivo (vento quase na linha de visada ou sinal sensível ao azimute) | inconclusivo (vento quase na linha de visada ou sinal sensível ao azimute) | 0.083 |
| 850hPa | 5.886 | 69.581 | 0.184 | -5.883 | [-0.07, 0.44] | inconclusivo (vento quase na linha de visada ou sinal sensível ao azimute) | inconclusivo (vento quase na linha de visada ou sinal sensível ao azimute) | 0.083 |
| 700hPa | 10.016 | 87.340 | -2.755 | -9.629 | [-3.17, -2.34] | compatível | compatível | 0.917 |
| 500hPa | 10.509 | 127.2 | -8.693 | -5.906 | [-8.94, -8.43] | compatível | compatível | 0.917 |


Observado: Δu/Δt médio -0.03 px/s (IC95 bootstrap [-0.05, -0.02]); inclinação base→centroide média -26.2 px (IC95 [-33.28, -18.87]). Valores positivos = para a direita da imagem.

![vento x deslocamento valley_sm_e](../../yolo_20261205-221315_d384e19df__anotacao/wind/vento_vs_deslocamento_valley_sm_e.png)
