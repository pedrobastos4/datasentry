# Qualidade (Fase 6)

O que foi checado antes de fechar a fase, com os números das execuções reais.

## Testes e cobertura

163 testes (`python -m pytest --cov`); 21 deles precisam do PostgreSQL
(`tests/integration/`) e são pulados se o banco não estiver rodando.

| Parte | Cobertura (linhas + ramos) |
|---|---|
| `monitoring/` + `data/` (meta: 80%) | **96%** |
| `monitoring/alerts.py` | 93% |
| `monitoring/drift.py` | 96% |
| `monitoring/performance.py` | 96% |
| `monitoring/prediction_drift.py`, `report.py` | 100% |
| `data/validation.py` | 97% |
| Projeto todo | 84% |

A meta vale para `monitoring/` e `data/` porque é ali que estão os cálculos
estatísticos e a validação de entrada: um erro nessas partes gera alertas
errados sem dar nenhum erro visível. A página `dashboard/app.py` aparece com
cobertura baixa porque os testes do Streamlit (`AppTest`) rodam o script num
processo que o coverage não acompanha; as partes com lógica do dashboard
(`client.py`, `charts.py`) têm testes próprios.

## Revisão de código

Achados da revisão (`/code-review`) e o que foi feito:

| Achado | Correção |
|---|---|
| Gráfico de PSI quebrava a página quando um lote tinha PSI = 0 (`log10(0)`) | Piso de 1e-4 no eixo log, como no gráfico das features |
| O limite de upload só valia depois de o Starlette gravar o corpo inteiro em disco | Middleware recusa pelo `Content-Length` ou contando os bytes (`api/limits.py`) |
| O KPI de alertas critical pendentes parava em 500 (limite da listagem) | Rota `GET /alerts/counts` |
| A seleção da tabela de alertas podia apontar para outra linha depois de marcar | A seleção é zerada a cada "marcar como visto" |
| CSV com linha em branco no início era lido com o separador errado | A detecção usa a primeira linha não vazia |
| Listar alertas/lotes fazia uma consulta por linha (N+1) | `selectinload` |
| Tile de AUC podia mostrar "nan" | `fmt` trata NaN como vazio |
| Script de carga, sessão do banco e CLI de treino sem testes | Testes novos |

## Revisão de segurança

`/security-review` em todo o código (`src/`, `scripts/`, Docker, migrações,
configs). Nenhuma vulnerabilidade de alta confiança. Pontos verificados:

- SQL: tudo pelo ORM com parâmetros; o único SQL em texto é `SELECT 1`.
- Upload: o nome do arquivo vira só o nome-base e o CSV é lido em memória
  (nada é gravado em disco a partir do upload).
- Desserialização: `joblib.load` só lê a pasta de modelos do servidor
  (configurada por variável de ambiente); o YAML usa `safe_load`.
- Dashboard: nenhum `unsafe_allow_html`; textos vindos do usuário passam pelo
  markdown do Streamlit, que escapa HTML.
- Segredos: só no `.env` (fora do Git e fora das imagens Docker).

O único candidato foi CSRF contra a API local (sem login). Mesmo filtrado
como de baixa confiança, foi corrigido com a checagem de Host/Origin (D9).

## Integração contínua

`.github/workflows/ci.yml`, a cada push e pull request na `main`:

1. **quality:** Ruff (lint e formatação) e Mypy (modo estrito).
2. **tests:** todos os testes com um PostgreSQL 16 de verdade (serviço do
   GitHub Actions) e a meta de cobertura (`coverage report --fail-under=80`
   em `monitoring/` e `data/`).
3. **docker:** as imagens da API e do dashboard precisam construir.

## Docker

`docker compose up -d --build` sobe banco, API e dashboard (decisão D8). Teste
feito com a pilha completa:

- API e dashboard ficaram `healthy`; a API aplicou as migrações ao subir.
- Upload do mês 2009-07 pela API do contêiner: 10 features com drift, PSI das
  previsões 4,001, queda de AUC 0,121 (os mesmos valores da execução fora do
  Docker).
- POST com `Origin: https://evil.example` → 403; `Host: evil.example` → 400.
- Dashboard no contêiner lendo a API pelo nome `api` da rede do Compose.
- Os contêineres rodam como usuário sem privilégios (`uid=10001`).
