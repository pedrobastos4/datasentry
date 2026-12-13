# Experimentos (Fase 3B)

Todos os números deste documento vêm de

```powershell
python experiments/drift_experiments.py --repetitions 200
```

com o modelo de `python -m datasentry.models.train` (Logistic Regression,
referência até 2009-06, seed 42). Os resultados brutos ficam em
`experiments/results/` (`power_*.csv`, `false_positive_*.csv`,
`calibration.csv`, `drift_vs_auc*.csv`).

## Desenho

- **Comparação (referência):** a amostra salva no treino, que é o conjunto de
  teste (7.386 linhas, com as probabilidades previstas fora da amostra).
- **Lotes sem drift:** sorteados sem reposição do conjunto de **validação**
  (7.386 linhas). Ele é do mesmo período, mas independente da amostra de
  comparação; o script confere que o split refeito é idêntico ao do treino.
- **Drift:** aplicado aos lotes com `datasentry.monitoring.simulation`.
- **Seeds:** repetição *r* usa a seed 2026 + *r*. Rodar de novo dá os mesmos números.
- **Detector:** o pipeline de monitoramento completo (testes + BH + efeito
  mínimo + regras de `configs/alerts.yaml`).

## 1. Poder de detecção × tipo de drift

Lotes de 500 linhas, 100 repetições por cenário. "Detecção" = a feature alterada
foi marcada com drift. "Alerta de previsão" e "alerta de AUC" = a regra
correspondente disparou (warning ou critical).

| Cenário | Intensidade | Detecção da feature | Alerta de previsão | Alerta de AUC | Queda de AUC (mediana) |
|---|---|---|---|---|---|
| Controle (sem drift) | — | — | 0% | 2% | −0,024 |
| `age` + k desvios | 0,10 | 20% | 0% | 2% | −0,024 |
| | 0,25 | 100% | 0% | 2% | −0,024 |
| | 1,00 | 100% | 0% | 2% | −0,024 |
| `euribor3m` + k desvios | 0,10 | 100% | 7% | 2% | −0,024 |
| | 0,25 | 100% | 100% | 2% | −0,024 |
| | 0,50 | 100% | 100% | 2% | −0,024 |
| `job` = retired (participação; era 3,1%) | 8% | 0% | 0% | 2% | −0,024 |
| | 15% | 100% | 0% | 2% | −0,023 |
| | 30% | 100% | 8% | 1% | −0,017 |
| `age` ausente (fração) | 5% | 47% | 0% | 2% | −0,024 |
| | 10% | 100% | 0% | 2% | −0,024 |
| Concept: rótulos embaralhados | 25% | 1%* | 0% | 16% | 0,031 |
| | 50% | 1%* | 0% | 41% | 0,078 |
| | 100% | 1%* | 0% | 91% | 0,168 |
| Prior shift: taxa de positivos (era 7,3%) | 15% | 1%* | 0% | 1% | −0,030 |
| | 30% | 24%* | 3% | 1% | −0,030 |
| | 50% | 99%* | 83% | 0% | −0,024 |

\* Nesses cenários nenhuma feature foi alterada diretamente; a coluna mostra
"alguma feature com drift".

**O que os números mostram:**

- **Covariate shift é bem detectado:** um deslocamento de 0,25 desvio padrão em
  `age` é detectado em 100% dos lotes de 500. Com 0,10, em 20%: o efeito
  mínimo (Wasserstein ≥ 0,1) fica na fronteira, como esperado.
- **Data drift ≠ prediction drift:** `age` deslocada em 1 desvio padrão é sempre
  detectada, mas não muda as previsões (alerta de previsão 0%). A Logistic
  Regression quase não usa `age`. Já `euribor3m` (+0,25 desvio padrão) muda as
  previsões em 100% dos lotes: o modelo depende muito dos indicadores macro.
- **Ausentes:** com o teste de ausentes (seção 2.4 de `methods.md`), 10% de
  `age` apagada é detectado em 100% dos lotes. Antes desse teste, KS e
  Wasserstein ignoravam os ausentes e não detectavam nada.
- **Concept drift é invisível para o data drift:** com 100% dos rótulos
  embaralhados, nenhuma feature muda (1% = taxa de falso positivo), nenhuma
  previsão muda, e só o alerta de AUC percebe (91%). Sem rótulos, esse tipo de
  drift não pode ser detectado.
- **Prior shift muda X, mas não o AUC:** quando a taxa de positivos vai de 7,3%
  para 50%, as features ligadas ao alvo mudam (99%) e as previsões também (83%),
  mas o AUC não cai (alerta 0%). O AUC não depende da proporção das classes.
- **Inverter rótulos num subgrupo não é concept drift puro:** inverter 30% dos
  rótulos dos clientes contatados por celular quase não muda o AUC (queda
  mediana 0,002), porque também aumenta a taxa de positivos desse grupo, que o
  modelo já ranqueava mais alto. Por isso o experimento usa o embaralhamento.

## 2. Falsos positivos × tamanho do lote

Lotes **sem drift**, 200 repetições por tamanho. Taxa de lotes com pelo menos um
alerta (ou feature marcada).

| Tamanho do lote | Alguma feature com drift | Alerta de feature | Maior PSI de feature ≥ 0,10 | Alerta de previsão (antes → depois) | Alerta de AUC (antes → depois) |
|---|---|---|---|---|---|
| 100 | 1,0% | 1,0% | 94% | 37,5% → **7,0%** | 25,5% → **4,0%** |
| 250 | 1,0% | 0% | 10% | 0% → 0% | 17,5% → **2,0%** |
| 500 | 0,5% | 0% | 0% | 0% → 0% | 6,5% → **1,0%** |
| 1.000 | 0% | 0% | 0% | 0% → 0% | 1,5% → 1,5% |
| 2.000 | 0% | 0% | 0% | 0% → 0% | 0% → 0% |

"Antes" = só os limites fixos (PSI 0,10 / 0,25 e queda de AUC 0,05 / 0,10).
"Depois" = limites fixos **e** limites estatísticos por tamanho de lote
(seção 3).

**O que os números mostram:**

- **O controle por feature funciona:** teste + Benjamini-Hochberg + efeito
  mínimo dá ≤ 1% de lotes com alguma feature marcada, em todos os tamanhos.
- **PSI sozinho não serve para lotes pequenos:** em 94% dos lotes de 100 linhas
  sem drift, alguma feature tem PSI ≥ 0,10. A faixa "usual" de PSI foi pensada
  para amostras grandes. Por isso a regra por feature exige também o teste
  estatístico.
- **Os limites fixos de previsão e AUC geravam alarmes falsos demais** em lotes
  pequenos (37,5% e 25,5% com 100 linhas). Os meses reais de produção têm
  entre 128 e 770 linhas, então isso afetava o uso real.

## 3. Calibração dos limites

Percentis da distribuição **sem drift** (o valor que só 5% ou 1% dos lotes sem
drift ultrapassam):

| Tamanho do lote | PSI previsão p95 | PSI previsão p99 | Maior PSI de feature p95 | Desvio padrão do AUC | Queda de AUC p95 |
|---|---|---|---|---|---|
| 100 | 0,185 | 0,215 | 0,349 | 0,120 | 0,218 |
| 250 | 0,073 | 0,086 | 0,118 | 0,072 | 0,124 |
| 500 | 0,032 | 0,044 | 0,050 | 0,048 | 0,079 |
| 1.000 | 0,018 | 0,025 | 0,024 | 0,034 | 0,053 |
| 2.000 | 0,008 | 0,011 | 0,014 | 0,021 | 0,035 |

(A queda de AUC aqui é medida contra o AUC do próprio conjunto de validação,
para isolar a variação causada só pelo tamanho do lote.)

**Decisão:** em vez de trocar um número fixo por outro (que só valeria para um
tamanho de lote), as regras de previsão e de AUC passaram a exigir que o valor
passe do limite fixo **e** de um limite estatístico calculado para o tamanho do
lote:

- **PSI das previsões:** sem drift, n·PSI ≈ qui-quadrado com (bins − 1) graus de
  liberdade, com n = 1/(1/n_ref + 1/n_lote). A teoria bate com a simulação: para
  100 linhas e 10 bins, o p95 teórico é 16,92 × (1/7386 + 1/100) = 0,171, e o
  medido foi 0,185; para 250, 0,070 teórico contra 0,073 medido. A aproximação
  é um pouco otimista em lotes muito pequenos (7% de alertas falsos com 100
  linhas, em vez de 5%).
- **Queda de AUC:** a queda precisa passar de 1,645 (warning) ou 2,326 (critical)
  erros padrão, calculados pela fórmula de Hanley & McNeil (1982) para o lote e
  para a referência.

**Custo medido:** o alerta de AUC fica mais conservador. Para concept drift com
50% dos rótulos embaralhados em lotes de 500, a detecção caiu de 74% para 41%;
com 100%, de 97% para 91%. É a troca entre falsos positivos e poder: com lotes
pequenos, o AUC é instável demais para confirmar quedas moderadas.

O limite `drifted_feature_share` (20% / 50%) foi mantido: como a marcação por
feature tem ≤ 1% de falsos positivos, ter 4 ou mais features (20% de 18)
marcadas por acaso é muito improvável.

## 4. Drift × queda de AUC

Correlação de Spearman entre medidas de drift e a queda de ROC-AUC:

| Fonte | Medida de drift | Lotes | ρ de Spearman | p-valor |
|---|---|---|---|---|
| Meses reais (2009-07 a 2010-11) | PSI das previsões | 15 | −0,546 | 0,035 |
| Meses reais | nº de features com drift | 15 | 0,115 | 0,683 |
| Simulações do experimento 1 | PSI das previsões | 2.100 | −0,105 | < 0,001 |
| Simulações do experimento 1 | nº de outras features com drift | 2.100 | −0,064 | 0,004 |

**O que os números mostram:**

- **Mais drift não significa mais queda de AUC.** Nos meses reais, a correlação
  com o PSI das previsões é até **negativa**: meses com previsões mais
  deslocadas tiveram AUC *maior*. Com só 15 meses, isso é um indício, não uma
  lei (p = 0,035, sem correção para as 4 comparações desta tabela).
- Nas simulações, as correlações são fracas (|ρ| ≤ 0,11): o drift mais forte
  (covariate shift em `euribor3m`) não derruba o AUC, e o que derruba o AUC
  (concept drift) não gera drift nenhum.
- Consequência prática: **drift é um sinal para investigar, não uma medida de
  performance**. Para afirmar degradação, é preciso rótulo. É exatamente a
  regra que o sistema segue ("degradação não verificável" sem rótulos).

## Limitações

- Os lotes de "produção" simulados vêm do mesmo período da referência; drift
  real costuma combinar vários tipos ao mesmo tempo (como nos meses reais).
- O desvio padrão do AUC por Hanley & McNeil é uma aproximação; nos lotes de
  100 linhas ele dá 4% de alertas falsos (alvo: 5%), o que é aceitável.
- O PSI depende do número de bins (10) e do piso de 10⁻⁴ em bins vazios.
- Um único modelo (Logistic Regression) foi avaliado. Modelos que usam mais
  `age`, por exemplo, teriam prediction drift diferente no experimento 1.
