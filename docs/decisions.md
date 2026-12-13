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

## D4. PostgreSQL com colunas de resumo + JSONB (Fase 4)

**Decisão:** as métricas que o dashboard filtra e plota (nº de features com
drift, PSI das previsões, AUC, severidade) têm colunas próprias; o relatório
completo fica num campo JSONB.

**Alternativas:** (a) tudo em JSON, mais simples, mas consultas como "alertas
critical do modelo 3" ficam lentas e difíceis de escrever; (b) tudo
normalizado, o que daria muitas tabelas para dados que só são lidos inteiros.
O meio-termo deixa as consultas comuns simples e o esquema pequeno (5 tabelas).

**Por que PostgreSQL e não SQLite:** o JSONB é indexável, há concorrência real
(API e dashboard ao mesmo tempo) e é o banco usado em produção. O custo é
precisar do Docker.

## D5. Processamento síncrono dos lotes (Fase 4)

**Decisão:** o `POST /models/{id}/batches` processa o lote na própria
requisição. Medido: 0,41–0,46 s para o maior mês real (770 linhas) e
1,2–1,5 s para toda a produção junta (4.249 linhas), incluindo a gravação no banco.

**Alternativa:** uma fila (Celery/RQ + Redis), que só se justificaria com lotes
de milhões de linhas. Seriam mais 2 serviços para manter, sem ganho no uso deste
projeto. A rota é uma função normal (não `async`), então o FastAPI a roda numa
thread separada e as outras requisições não travam.

## D6. Lote mínimo de 30 linhas; aviso abaixo de 500 (Fase 4)

**Decisão:** lotes com menos de 30 linhas são recusados. Abaixo de 500, o lote
é aceito com aviso.

**Por quê:** nos experimentos (`docs/experiments.md`), com 100 linhas o desvio
padrão do AUC sem drift é 0,12 e o PSI das previsões chega a 0,19 por puro
acaso. Abaixo de 30, os testes quase não têm poder. O 30 é um piso prático,
não um número calculado; o aviso de 500 vem da tabela de calibração (a partir
de 500 linhas, o p95 do PSI das previsões fica abaixo de 0,05).

## D7. Dashboard em Streamlit, falando só com a API (Fase 5)

**Decisão:** o dashboard usa apenas a API HTTP (cliente em
`dashboard/client.py`); ele não importa o SQLAlchemy nem lê o banco.

**Por quê:** uma única porta de entrada (validação, regras e formato de
resposta num lugar só), e a API fica testada pelo uso real. Se o dashboard
lesse o banco direto, duas partes do código precisariam conhecer o schema.
**Custo:** uma requisição a mais por tela; resolvido com cache de 30 s.

**Streamlit e não React/Dash:** é Python puro (o perfil da equipe) e serve
bem para um painel interno. A limitação é o controle fino do layout. O Plotly
cobre os gráficos interativos, com estilo próprio (skill dataviz).

**Dependências separadas** (`pip install -e ".[dashboard]"`): a API não
precisa do Streamlit, então a imagem Docker da API fica menor (Fase 6).

## D8. Imagens Docker enxutas, sem root, com versões travadas (Fase 6)

**Decisão:** uma imagem para a API (`docker/api.Dockerfile`) e outra para o
dashboard (`docker/dashboard.Dockerfile`), as duas com `python:3.12-slim`,
usuário sem privilégios (uid 10001) e `pip install -c requirements.lock`.

**Por quê:**
- `slim` e não `alpine`: numpy, scipy e scikit-learn têm wheels prontos para
  Debian (glibc); no Alpine (musl) seria preciso compilar.
- O `requirements.lock` como *constraints* fixa as versões testadas, sem
  obrigar a instalar pacotes que só existem no ambiente de desenvolvimento.
- Os modelos treinados entram por volume (`./artifacts`, só leitura), e não
  dentro da imagem: trocar de modelo não exige reconstruir nada.
- O `.dockerignore` deixa de fora o `.env`, os dados e o `.git`: a senha
  nunca vai parar numa camada da imagem.
- A API roda `alembic upgrade head` ao subir: o banco sempre fica na versão
  do código.

**Tamanhos medidos:** API 769 MB, dashboard 1,27 GB (o Streamlit e o Plotly
pesam). Separar as duas imagens evita levar o Streamlit para a API (D7).

## D9. Sem autenticação, mas com proteção de Host/Origin (Fase 6)

**Contexto:** a revisão de segurança apontou que, sem login, uma página
maliciosa aberta no navegador consegue mandar POSTs para a API local (CSRF):
por exemplo, marcar todos os alertas como vistos. A API escutar só em
127.0.0.1 não impede isso, porque quem manda a requisição é o próprio
navegador da pessoa.

**Decisão:** um middleware (`api/origin.py`) aceita só os hosts de
`DATASENTRY_ALLOWED_HOSTS` e recusa POST/PUT/PATCH/DELETE com `Origin` de
outro site. Autenticação completa (usuários, chaves) fica fora do escopo.

**Por quê:** resolve o ataque concreto com pouco código e sem mudar nada para
o dashboard e os scripts (que não mandam `Origin`). Um sistema de login
exigiria guardar e rodar segredos, sem ganho para um painel local.
**Limitação:** isso não substitui autenticação. Expor a API na internet
continua exigindo login e HTTPS.
