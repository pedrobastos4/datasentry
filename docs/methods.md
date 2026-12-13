# Métodos de monitoramento

Este documento explica o que o DataSentry mede, por que cada método foi
escolhido e como os limites de alerta foram definidos. Os números da seção de
resultados vêm de `python experiments/monthly_monitoring.py`.

## 1. Os tipos de mudança

| Tipo | O que muda | Precisa de rótulos para ver? | Como o DataSentry detecta |
|---|---|---|---|
| **Data drift** (covariate shift) | a distribuição das features, P(X) | não | testes + tamanho do efeito + PSI por feature |
| **Prior shift** (label drift) | a proporção das classes, P(y) | sim, para medir diretamente | taxa de positivos nos lotes rotulados; indiretamente, pelo prediction drift |
| **Concept drift** | a relação entre features e alvo, P(y \| X) | **sim** | só pela performance com rótulos; o data drift não vê nada |
| **Prediction drift** | a distribuição das previsões do modelo | não | PSI + KS sobre as probabilidades previstas |
| **Degradação de performance** | a qualidade das previsões | **sim** | métricas com rótulos e queda de ROC-AUC |

Pontos importantes:

- Data drift e prediction drift são **sinais de risco**, não provas de que o
  modelo piorou. Uma feature pode mudar sem afetar as previsões, e o modelo
  pode continuar ordenando bem os clientes.
- Concept drift não aparece em X: as features ficam iguais e só a resposta muda.
  `simulation.permute_labels` demonstra isso (os experimentos da Fase 3B medem
  quanto o ROC-AUC cai e confirmam que o data drift não vê nada).
- **Sem rótulos, o sistema não afirma degradação.** O status fica
  `not_verifiable`, com a mensagem "Degradação não verificável".

## 2. Data drift por feature

Para cada feature, a referência (o conjunto de teste salvo no treino) é
comparada com o lote atual de três formas.

### 2.1 Teste de hipótese: "a diferença pode ser acaso?"

- **Numéricas: Kolmogorov-Smirnov (KS) de duas amostras.** A estatística é a
  maior distância vertical entre as duas distribuições acumuladas; não supõe
  normalidade. Limitação: com muitos valores repetidos (variáveis discretas), o
  p-valor é aproximado.
- **Categóricas: qui-quadrado de homogeneidade** sobre a tabela
  (referência, lote) × categorias, sem correção de Yates. Categorias novas e
  valores ausentes entram como categorias.

### 2.2 Correção para múltiplas comparações: Benjamini-Hochberg

Com 18 features, testamos 18 hipóteses por lote. Com α = 0,05 e nenhuma mudança
real, esperaríamos ~0,9 feature "significativa" por puro acaso em cada lote.
Benjamini-Hochberg (BH) ajusta os p-valores para controlar a **taxa de falsas
descobertas** (FDR): entre as features marcadas, a proporção esperada de falsos
positivos fica ≤ α. É menos conservador que Bonferroni (que controla a chance de
*qualquer* falso positivo), e por isso perde menos poder quando há várias
mudanças reais. Implementação: `scipy.stats.false_discovery_control`.

### 2.3 Tamanho do efeito: "a diferença é grande?"

O p-valor depende do tamanho da amostra: com milhares de linhas, diferenças
irrelevantes ficam "significativas" (há um teste que mostra isso com 200.000
linhas e um deslocamento de 0,03 desvio padrão). Por isso exigimos também um
efeito mínimo:

- **Numéricas: Wasserstein normalizado** = distância de Wasserstein ÷ desvio
  padrão da referência. A distância de Wasserstein é o "custo" médio de mover
  uma distribuição até a outra; dividida pelo desvio, lê-se como "a
  distribuição se moveu X desvios padrão". Mínimo: **0,1**.
- **Categóricas: V de Cramér** = √(χ² / (n · (min(linhas, colunas) − 1))),
  entre 0 e 1. Mínimo: **0,1**, o limite de efeito "pequeno" de Cohen para
  tabelas com um grau de liberdade na menor dimensão.

### 2.4 Taxa de ausentes (numéricas)

KS e Wasserstein ignoram valores ausentes. Sem um teste próprio, uma falha de
coleta que apaga 30% de uma coluna numérica passaria despercebida. Por isso,
para cada numérica, há também um **qui-quadrado 2×2** (ausente/presente ×
referência/lote), com mudança mínima de **5 pontos percentuais** na taxa de
ausentes. Nas categóricas isso não é necessário: o ausente já é uma categoria
do qui-quadrado. Os p-valores desses testes entram na mesma correção de
Benjamini-Hochberg dos testes de distribuição.

**Regra:** a feature tem drift se (p-valor ajustado < 0,05 **e** efeito ≥
mínimo) **ou** (numérica com p-valor ajustado de ausentes < 0,05 **e** mudança
≥ 5 p.p. na taxa de ausentes).

### 2.5 PSI (Population Stability Index)

PSI = Σ (pᵢ,atual − pᵢ,ref) · ln(pᵢ,atual / pᵢ,ref), somado sobre bins.

- **Bins numéricos:** quantis da referência (10 bins), calculados só com a
  referência. Variáveis com até 10 valores distintos (ex.: `previous`) usam um
  bin por valor. Os ausentes formam um bin próprio.
- **Bins categóricos:** uma categoria por bin (ausente = categoria).
- Bins vazios recebem proporção 10⁻⁴ para evitar ln(0). **Limitação:** quando
  o lote tem muitos valores onde a referência não tinha nenhum, o PSI fica muito
  alto (dezenas) e o valor exato passa a depender desse 10⁻⁴. Acima de 0,25, o
  número serve para dizer "mudança grande", não para comparar 8 com 16.

O PSI é simétrico, comparável entre numéricas e categóricas, e tem faixas de
interpretação conhecidas (seção 5), por isso é a métrica usada nas regras de
alerta por feature.

## 3. Prediction drift

Compara as probabilidades previstas na referência (previsões fora da amostra,
no conjunto de teste) com as do lote: **PSI** (10 bins por quantis) e **KS**.
Também registra a probabilidade média prevista. Não precisa de rótulos.

## 4. Performance

Calculada só nas linhas com rótulo real: accuracy, precision, recall, F1,
F1 macro, ROC-AUC e matriz de confusão (limiar 0,5). A queda de ROC-AUC é
medida contra o ROC-AUC de teste da referência. Com rótulos parciais, a
cobertura aparece na mensagem; com uma única classe no lote, o ROC-AUC fica
indefinido (None) e não há alerta de AUC.

## 5. Critérios de severidade (configs/alerts.yaml)

| Regra | warning | critical | Critério |
|---|---|---|---|
| `feature_psi` | ≥ 0,10 | ≥ 0,25 | Faixas usuais de PSI no risco de crédito (Siddiqi, 2006): < 0,10 estável; 0,10–0,25 mudança moderada; > 0,25 mudança grande. Só alerta se a feature também passou no teste com BH **e** no efeito mínimo. |
| `drifted_feature_share` | ≥ 0,20 | ≥ 0,50 | 1 em cada 5 features com drift indica mudança ampla; metade indica outra população. Como a marcação por feature tem ≤ 1% de falsos positivos (experimentos), 4+ features marcadas por acaso é muito improvável. |
| `prediction_psi` | ≥ máx(0,10; PSI p95 sem drift) | ≥ máx(0,25; PSI p99 sem drift) | Faixas usuais do PSI **e** o limite estatístico para o tamanho do lote: sem drift, n·PSI ≈ χ²(bins − 1), com n = 1/(1/n_ref + 1/n_lote). |
| `roc_auc_drop` | ≥ máx(0,05; 1,645·EP) | ≥ máx(0,10; 2,326·EP) | Só com rótulos. Queda relevante na prática **e** improvável por acaso; EP = erro padrão da diferença de AUC (Hanley & McNeil, 1982), combinando lote e referência. |

Os limites estatísticos vieram da Fase 3B: só com as faixas fixas, lotes de 100
linhas sem drift davam 37,5% (previsão) e 25,5% (AUC) de alertas falsos; com os
limites combinados, 7,0% e 4,0%. Detalhes e custo em poder de detecção em
`docs/experiments.md`. Os limites fixos de PSI por feature continuam como
estão, porque a regra por feature já exige o teste com BH e o efeito mínimo.

Todo alerta traz evidências: valor, limites, p-valor ajustado, tamanho do
efeito, tamanho do lote e, para performance, o ROC-AUC de referência e o atual.

## 6. Simulação de drift

`datasentry.monitoring.simulation` gera mudanças controladas e reproduzíveis
(mesma seed = mesma saída; os parâmetros voltam num dicionário para registro):

| Função | Tipo | O que faz |
|---|---|---|
| `shift_numeric` | covariate | soma k desvios padrão (numa fração das linhas) |
| `scale_numeric` | covariate | multiplica a dispersão, mantendo a média |
| `shift_categorical` | covariate | aumenta a participação de uma categoria |
| `inject_missing` | covariate | apaga uma fração dos valores (falha de coleta) |
| `prior_shift` | label | reamostra para mudar a taxa de positivos |
| `permute_labels` | concept (puro) | embaralha os rótulos de uma fração das linhas: X e a taxa de positivos não mudam, a relação X→y enfraquece |
| `concept_drift` | concept + label | inverte rótulos num subgrupo, sem mudar X (também muda a taxa de positivos do subgrupo) |

Os experimentos de poder de detecção e falsos positivos (Fase 3B) usam essas
funções.

## 7. Resultados nos meses reais de produção

Modelo: Logistic Regression treinada até 2009-06 (ROC-AUC de teste 0,671).
Cada mês de 2009-07 a 2010-11 é um lote. Arquivos completos:
`experiments/results/monthly_monitoring.csv` e
`experiments/results/monthly_monitoring_features.csv`.

**Data drift.** Em todos os 15 meses, entre 9 e 14 das 18 features têm drift.

- Sempre com drift (15/15 meses): os 5 indicadores macroeconômicos (Wasserstein
  normalizado mediano entre 1,6 e 3,3 desvios padrão), `previous` (2,59),
  `poutcome` (V de Cramér 0,42) e `pdays` (a proporção de "nunca contatado",
  que vira ausente, muda; detectado pelo teste de ausentes).
- Com drift em 14 de 15 meses: `age` (0,64) e `job` (0,20).
- Nunca com drift: `day_of_week`, `marital`, `housing`, `loan`.
- `default`, `contact` e `education` têm PSI mediano entre 0,27 e 0,54, mas V
  de Cramér abaixo de 0,1 na maioria dos meses: a mudança é real, mas pequena
  no tamanho do efeito. Como a regra de alerta exige as duas coisas, elas só
  geram alerta nos poucos meses em que o efeito passa do mínimo.

**Prediction drift.** O PSI das previsões vai de 1,23 (2009-08) a 8,28
(2010-11). A probabilidade média prevista sobe para 0,61–0,92.

**Performance.** Este é o resultado mais instrutivo:

- O ROC-AUC **não** cai de forma consistente: varia de 0,550 (2009-07, queda
  de 0,121) a 0,807 (2010-08, *acima* da referência). Em 9 dos 15 meses o
  ROC-AUC do lote é maior que o de referência.
- O alerta de queda de AUC dispara em 3 meses: 2009-07 (critical: queda 0,121
  com erro padrão 0,047, ou 2,6 EP), 2009-08 (warning: 0,072, 2,9 EP) e
  2009-10 (warning: 0,054, 1,8 EP). Quedas parecidas em meses pequenos, como
  2010-04 (0,065 com EP 0,045, só 1,4 EP), não geram alerta: podem ser acaso.
- Mas, com o limiar 0,5, o modelo passa a dizer "sim" para quase todos:
  recall = 1,000 em 7 meses, e a precisão fica igual à taxa de positivos do
  mês (ex.: 2010-10: precisão 0,456 = taxa de positivos 0,456).

Conclusão: o modelo ainda **ordena** os clientes razoavelmente (AUC), mas as
probabilidades deixaram de estar calibradas para a nova população, e o limiar
fixo virou "aprovar todo mundo". Drift forte não implica queda de AUC, e AUC
estável não implica que o modelo continua útil. Isso motiva o experimento
"relação entre drift e queda de AUC" (Fase 3B) e uma regra futura sobre a taxa
de previsões positivas ou a calibração.

## Referências

- Siddiqi, N. (2006). *Credit Risk Scorecards*. Wiley. (faixas de PSI)
- Hanley, J. A. & McNeil, B. J. (1982). The meaning and use of the area under
  a ROC curve. *Radiology*, 143(1), 29–36. (erro padrão do AUC)
- Benjamini, Y. & Hochberg, Y. (1995). Controlling the false discovery rate.
  *Journal of the Royal Statistical Society B*, 57(1), 289–300.
- Cohen, J. (1988). *Statistical Power Analysis for the Behavioral Sciences*
  (2ª ed.). (tamanhos de efeito)
- Moreno-Torres, J. G. et al. (2012). A unifying view on dataset shift in
  classification. *Pattern Recognition*, 45(1), 521–530. (tipos de drift)
