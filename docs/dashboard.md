# Dashboard (Fase 5)

Dashboard em Streamlit para acompanhar o modelo em produção. Ele **só fala com a
API** (`DATASENTRY_API_URL`), nunca com o banco: a API é a única porta de
entrada, e tudo o que o dashboard mostra passou pelas mesmas validações que
qualquer outro cliente (decisão D7).

## Como rodar (Windows PowerShell, na pasta do projeto)

Pré-requisitos: Postgres e API no ar (ver `docs/api.md`).

```powershell
python -m pip install -e ".[dashboard]"           # só na primeira vez
python -m uvicorn datasentry.api.main:app          # terminal 1: a API
python -m streamlit run src/datasentry/dashboard/app.py   # terminal 2: o dashboard
```

O navegador abre em http://localhost:8501.

Para popular o dashboard com os 15 meses reais de produção (2009-07 a 2010-11),
enviados pela API como lotes:

```powershell
python scripts/load_production_months.py --unlabeled-from 2010-07 --reset
```

`--unlabeled-from 2010-07` envia os 5 últimos meses **sem a coluna `y`**, para
simular o caso comum em produção: os rótulos chegam atrasados. Esses meses
mostram drift, mas a performance aparece como "não verificável".

### Erros comuns

| Sintoma | Causa | Solução |
|---|---|---|
| "Não foi possível falar com a API" | API fora do ar ou em outra porta | Rode o uvicorn; confira `DATASENTRY_API_URL` no `.env` |
| "API no ar, banco indisponível" | Postgres parado | Abra o Docker Desktop e rode `docker compose up -d db` |
| Nenhum modelo na barra lateral | Modelo não registrado | Botão "Registrar modelos treinados" (chama `POST /models/sync`) |
| Mudei o código e nada mudou | O Streamlit só recarrega o arquivo principal | Pare (Ctrl+C) e rode de novo |

## Páginas

| Página | O que mostra |
|---|---|
| **Visão geral** | Indicadores (lotes, alertas critical pendentes, drift e AUC do último lote) e três séries por lote: PSI das previsões, % de features com drift e ROC-AUC (só lotes com rótulos) |
| **Lote** | Avisos, resumo, performance (ou "não verificável"), alertas com o limite usado, PSI por feature e o perfil do lote |
| **Enviar lote** | Upload de CSV com rótulo opcional; erros de validação aparecem um por linha |
| **Alertas** | Filtros por severidade e situação, seleção de linhas para marcar como vistas e os critérios de cada severidade (lidos de `GET /alert-rules`) |

## Decisões de visualização

Os gráficos seguem a skill **dataviz** do projeto (definida no CLAUDE.md):

- **Uma cor por série.** Todas as séries usam o azul do slot 1. Na página do
  lote, as features com drift ficam em azul e o resto em cinza (forma de
  "destaque"). O drift também é marcado pelo **preenchimento** (ponto cheio ou
  vazio), então a informação não depende só da cor.
- **Paleta validada com o script da skill** (`validate_palette.js`), nos dois
  modos: separação para daltonismo ΔE 15,6 (claro) e 18,4 (escuro), com alvo
  ≥ 8, e contraste ≥ 3:1 com o fundo. O cinza foi escurecido (de `#a3a3a3` para
  `#8a8a8a`) porque não passava de 3:1.
- **Modo escuro com cores próprias:** o dashboard segue o tema do Streamlit, e
  cada modo tem a sua paleta (`dashboard/theme.py`), sem inversão automática.
- **Severidade nunca só pela cor:** 🔴 critical / 🟡 warning, sempre com a palavra.
- **Escala log no PSI:** nos meses reais o PSI das previsões vai de 1,2 a 8,3, e
  os limites são 0,10 e 0,25. Em escala linear, os limites ficariam colados no
  zero. Por isso o PSI por feature aparece em **pontos**, não em barras: uma
  barra em eixo log não tem um zero de onde começar.
- **Incerteza visível:** o ROC-AUC tem barras de ±1,96 erro padrão da queda
  (Hanley & McNeil). Nos meses reais, várias quedas ficam dentro da barra.
- **Lotes sem rótulo deixam lacuna** no gráfico de AUC, em vez de sumir: o
  eixo x mostra todos os lotes.
- **Todo gráfico tem uma tabela** ("Ver como tabela") com os mesmos números.
- **Limites fixos × limites efetivos:** as linhas tracejadas são os limites
  fixos do YAML. Em lotes pequenos, o alerta de previsão e o de AUC exigem
  também o limite estatístico, que é maior (`docs/experiments.md`, seção 3). A
  tabela de alertas mostra o **limite usado** em cada alerta.

## Testes

- `tests/unit/test_dashboard_client.py`: o cliente HTTP contra uma API falsa
  (`httpx2.MockTransport`). Cobre erros 422 com detalhes, API fora do ar e banco fora.
- `tests/unit/test_dashboard_charts.py`: os gráficos como dados (eixos, limites,
  lacunas, cores, preenchimento).
- `tests/unit/test_dashboard_app.py`: o app inteiro (`streamlit.testing`) com a
  API fora do ar mostra o aviso, em vez de quebrar.

Também foi verificado no navegador, nos modos claro e escuro: as 4 páginas, os
gráficos e a ação "marcar como visto", que foi confirmada na API.

## Limitações

- Sem login: como a API, o dashboard foi pensado para rodar localmente.
- O cache das leituras dura 30 s; o botão "Atualizar dados" limpa o cache.
- Muitos alertas por mês: com os dados reais, cada mês gera de 10 a 15 alertas
  critical, porque os indicadores macroeconômicos mudam o tempo todo. O
  dashboard mostra isso com fidelidade. Agrupar os alertas por causa (ex.: "5
  indicadores macro") é uma melhoria possível.
