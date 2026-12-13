# Decisões técnicas

Cada decisão traz o motivo e, quando houver, os números que a sustentam. Todos
os números vêm de execuções reais e podem ser regenerados pelos comandos
indicados.

## D1. Colunas fora das features: `duration` e `month` (Fase 2)

- **`duration`** (duração da ligação) só é conhecida depois que a ligação
  termina, quando o resultado já existe. Usá-la é vazamento de dados; a UCI
  recomenda descartá-la para modelos realistas.
- **`month`** funciona como um "relógio": na referência só existem os meses de
  mai a dez (e alguns de 2009), e na produção aparecem meses que o modelo nunca
  viu. Além disso, misturaria o efeito do tempo com o efeito do cliente. O
  tempo já está representado pelos indicadores macroeconômicos, cuja mudança é
  justamente o drift que queremos monitorar.
- **`pdays = 999`** vira ausente (NaN) antes do pipeline. O `SimpleImputer` com
  `add_indicator=True` cria a coluna "estava ausente" = "nunca contatado", e o
  valor ausente é preenchido com a mediana **do treino**.

## D2. Fim da referência: 2009-06 (Fase 2)

A referência é o período em que o modelo é treinado; a produção é o que vem
depois e serve para o monitoramento. Testamos três cortes, com o mesmo pipeline
e a mesma seed (ROC-AUC na validação; `seed=42`):

| Referência até | Linhas na referência | % de "yes" | Log. Regression | Decision Tree | Random Forest |
|---|---|---|---|---|---|
| 2008-12 | 27.682 | 4,84% | 0,587 | 0,565 | 0,584 |
| 2009-05 | 36.214 | 6,71% | 0,654 | 0,652 | 0,653 |
| **2009-06** | **36.929** | **7,30%** | **0,695** | **0,692** | **0,693** |
| Dataset inteiro, split aleatório (só para comparação) | 41.176 | 11,27% | 0,794 | 0,790 | 0,799 |

A última linha mostra que o pipeline está correto: com o dataset todo, o
ROC-AUC fica perto de 0,80, como na literatura sem `duration`. O valor menor
nos cortes temporais é uma característica dos dados: em 2008 os indicadores
macroeconômicos quase não variam dentro de cada mês (`emp.var.rate` e
`nr.employed` têm um único valor por mês), então o modelo tem pouca informação
para separar as classes.

Escolhemos **2009-06** porque:

- a referência inclui a virada da crise (a Euribor cai de ~4,9% para ~1,3%), e
  o modelo aprende o efeito dos indicadores macroeconômicos; assim, quando eles
  mudam na produção, isso aparece também como **prediction drift**;
- o modelo fica mais útil (ROC-AUC 0,695 contra 0,587 com 2008-12).

Custo: a produção fica menor (2009-07 a 2010-11, 4.249 linhas, entre 128 e
770 por mês). Lotes pequenos reduzem o poder dos testes de drift; isso será
medido no experimento "falsos positivos × tamanho da amostra" (Fase 3B). O
corte pode ser trocado com `--reference-end`.

## D3. Seleção do modelo pelo ROC-AUC da validação (Fase 2)

- O ROC-AUC não depende do limiar de decisão e não é enganado pelo
  desbalanceamento como a acurácia.
- Os três modelos ficaram muito próximos (0,695 / 0,693 / 0,692). A diferença
  é pequena demais para afirmar que um é melhor que o outro; a Logistic
  Regression venceu por margem mínima e tem a vantagem de ser mais simples e
  interpretável.
- O limiar fica em 0,5 por enquanto. Com `class_weight="balanced"`, isso dá
  recall alto e precisão baixa. Ajustar o limiar na validação é uma melhoria
  possível, registrada para depois.
- O conjunto de teste é usado uma única vez, só para o modelo escolhido.
