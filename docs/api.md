# API e banco de dados (Fase 4)

## Visão geral

```
CSV do lote ──► POST /models/{id}/batches
                  1. lê o CSV (`;` ou `,`, UTF-8, até 10 MB)
                  2. confere o schema com o que o modelo espera
                  3. roda o monitoramento (drift, previsões, performance)
                  4. avalia as regras de configs/alerts.yaml
                  5. salva lote, relatório, drift por feature e alertas no PostgreSQL
               ◄── 201 com o resumo, os alertas e os avisos
```

O processamento é **síncrono**: a resposta só volta quando o relatório está salvo.
Tempo medido da requisição inteira (upload + monitoramento + gravação), 3
repetições, na máquina de desenvolvimento:

| Linhas no lote | Tempo |
|---|---|
| 178 (mês 2009-07) | 0,26–0,34 s |
| 770 (mês 2009-08, o maior) | 0,41–0,46 s |
| 2.000 | 0,83–0,92 s |
| 4.249 (toda a produção) | 1,2–1,5 s |

Com esses tempos, uma fila de tarefas (Celery, RQ) seria complexidade sem
ganho (decisão D5).

## Como rodar (Windows PowerShell, na pasta do projeto)

Pré-requisitos: Docker Desktop aberto e o modelo treinado
(`python -m datasentry.models.train`).

```powershell
Copy-Item .env.example .env        # só na primeira vez; troque a senha nos 3 lugares
docker compose up -d db            # sobe o PostgreSQL 16
python -m alembic upgrade head     # cria as tabelas
python -m uvicorn datasentry.api.main:app --reload
```

Documentação interativa (dá para testar todas as rotas pelo navegador):
http://127.0.0.1:8000/docs

Registrar o modelo e enviar um lote (o `curl.exe` já vem no Windows 11):

```powershell
curl.exe -X POST http://127.0.0.1:8000/models/sync
curl.exe -F "file=@lote.csv" -F "label=2009-07" http://127.0.0.1:8000/models/1/batches
```

### Erros comuns

| Sintoma | Causa | Solução |
|---|---|---|
| `connection refused` na porta 5432 | Postgres não está rodando | Abra o Docker Desktop e rode `docker compose up -d db` |
| `password authentication failed` | A senha do `.env` mudou depois que o volume foi criado | O Postgres só lê a senha na primeira vez. Volte a senha antiga ou apague o volume com `docker compose down -v` (apaga os dados) |
| `relation "model_versions" does not exist` | Migrations não aplicadas | `python -m alembic upgrade head` |
| `Field required: database_url` | Falta o `.env` | `Copy-Item .env.example .env` |
| `/models/sync` devolve lista vazia | Nenhum modelo com `reference_sample.csv` em `artifacts/` | `python -m datasentry.models.train` |

## Rotas

| Método | Rota | O que faz |
|---|---|---|
| GET | `/health` | API e banco no ar (503 se o banco cair) |
| POST | `/models/sync` | Registra os modelos da pasta `artifacts/` (idempotente) |
| GET | `/models` · `/models/{id}` | Modelos registrados, com features e métricas de teste |
| POST | `/models/{id}/batches` | Envia um lote (CSV) e devolve o relatório resumido e os alertas |
| GET | `/models/{id}/batches` | Lotes do modelo em ordem de envio (série temporal do dashboard) |
| GET | `/batches/{id}` | Lote com perfil, checagem de schema, alertas e avisos |
| GET | `/batches/{id}/report` | Relatório completo: testes e efeito por feature, previsões, performance |
| DELETE | `/batches/{id}` | Apaga o lote com relatório e alertas |
| GET | `/alerts` | Alertas (filtros: `model_id`, `severity`, `acknowledged`, `limit`) |
| POST | `/alerts/{id}/acknowledge` | Marca o alerta como visto (o histórico fica) |

### Validação do upload

O lote é recusado (e **nada é salvo**) quando:

| Problema | Status | Exemplo de mensagem |
|---|---|---|
| Arquivo acima do limite | 413 | `Arquivo grande demais: 12.3 MB (limite: 10.0 MB).` |
| Vazio, sem linhas, não UTF-8, colunas repetidas, CSV malformado | 422 | `O CSV tem cabeçalho, mas nenhuma linha de dados.` |
| Falta coluna que o modelo usa | 422 | `Colunas obrigatórias ausentes: ['euribor3m'].` |
| Texto em coluna numérica | 422 | `Coluna 'age': esperado numérico, mas há valores como ['trinta'].` |
| Alvo `y` com valor diferente de `yes`/`no`/vazio | 422 | `Coluna 'y' só aceita ['no', 'yes'] (ou vazio) ...` |
| Menos de 30 linhas | 422 | `O lote tem 10 linhas; o mínimo é 30 para medir drift.` |

Erros 422 de conteúdo vêm no formato `{"detail": "...", "errors": ["...", ...]}`.

Colunas a mais (como `duration` e `month`) são aceitas e ignoradas, com um aviso.
A coluna `y` é opcional. Sem ela, ou com ela toda vazia, o relatório diz
`performance_status = "not_verifiable"` e não há alerta de AUC. Com `y` parcial,
só as linhas rotuladas entram nas métricas, e a cobertura aparece em
`performance.label_coverage`.

### Avisos (`warnings`)

Não impedem o processamento, mas mudam a interpretação:

- **Lote pequeno (< 500 linhas):** os limites estatísticos de alerta sobem
  (ver `docs/experiments.md`, seção 3), e só mudanças grandes são detectadas.
- **Colunas ignoradas.**
- **Lote sem rótulos:** não é possível afirmar se houve degradação.

## Banco de dados

```
model_versions 1───N batches 1───1 reports 1───N feature_drift
                                          1───N alerts
```

| Tabela | Conteúdo |
|---|---|
| `model_versions` | Uma linha por pasta de modelo: versão, algoritmo, AUC de referência, metadados (JSONB) |
| `batches` | Lote enviado: arquivo, rótulo, nº de linhas, se tem rótulos, perfil e checagem de schema (JSONB) |
| `reports` | Métricas principais em colunas (drift, PSI, AUC...) e o relatório completo em `payload` (JSONB) |
| `feature_drift` | Teste, p-valor ajustado, efeito, PSI e ausentes de cada feature em cada lote |
| `alerts` | Regra, métrica, severidade, valor, mensagem, evidência (JSONB) e quando foi reconhecido |

Apagar um lote apaga em cascata o relatório, o drift por feature e os alertas.

O schema só muda por **migrations do Alembic** (`migrations/versions/`). Para
mudar uma tabela: editar `src/datasentry/db/models.py`, depois rodar
`python -m alembic revision --autogenerate -m "o que mudou"`, revisar o arquivo
gerado e aplicar com `python -m alembic upgrade head`.

## Testes

- `tests/unit/`: não precisam de banco.
- `tests/integration/`: usam o PostgreSQL de testes (`datasentry_test`, criado
  pelo `docker/postgres/01-create-test-db.sql`). A cada execução, o schema é
  recriado pelas migrations (upgrade → downgrade → upgrade, o que também testa
  que a migration é reversível), e as tabelas são esvaziadas antes de cada
  teste. Se o banco estiver fora do ar, esses testes são **pulados**, não
  quebrados. Por segurança, eles só rodam num banco cujo nome termina em `_test`.

```powershell
python -m pytest                      # tudo
python -m pytest -m "not integration" # sem banco
python -m pytest -m integration       # só integração
```

## Segurança

- Senhas só no `.env` (fora do Git). O `docker-compose.yml` recusa subir sem
  `POSTGRES_USER` e `POSTGRES_PASSWORD`.
- O Postgres escuta só em `127.0.0.1`, então não fica exposto na rede.
- Corpos acima do limite são recusados (413) por um middleware **antes** de o
  FastAPI ler o upload: pelo `Content-Length` ou, sem ele, contando os bytes
  recebidos (`src/datasentry/api/limits.py`). Sem isso, o Starlette gravaria o
  arquivo inteiro num temporário antes de a rota checar o tamanho.
- O nome do arquivo é reduzido ao nome-base (sem caminho) antes de ser salvo.
- Todas as consultas usam o SQLAlchemy com parâmetros (sem SQL montado com texto do usuário).
- **CSRF e DNS rebinding** (`src/datasentry/api/origin.py`): o cabeçalho `Host`
  precisa estar em `DATASENTRY_ALLOWED_HOSTS` (senão 400), e um POST/DELETE
  mandado por um navegador com `Origin` de outro site é recusado (403). Sem
  isso, qualquer página aberta no navegador poderia, por exemplo, marcar todos
  os alertas como vistos em `http://127.0.0.1:8000`. O dashboard e os scripts
  não mandam `Origin` e passam normalmente.
- **Limitação:** a API não tem autenticação (decisão D9). Ela foi pensada para
  rodar localmente ou numa rede interna; antes de expô-la na internet, é
  preciso adicionar autenticação (ex.: chave de API ou OAuth) e HTTPS.
