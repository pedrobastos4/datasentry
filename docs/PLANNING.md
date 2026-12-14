# DataSentry — planejamento

Análise técnica aprovada no início do projeto. Mudanças de escopo devem ser
registradas aqui, com a data e o motivo.

## MVP

- **Datasets:** upload de CSV com limite de tamanho, validação, perfil (tipos,
  valores ausentes, duplicatas, estatísticas) e comparação de schema entre a
  referência e o lote novo.
- **Treinamento:** Pipeline do scikit-learn (pré-processamento ajustado só no
  treino); Logistic Regression, Decision Tree e Random Forest comparados na
  validação; teste usado uma única vez; joblib + metadados (versão, métricas,
  seed, hash do dataset).
- **Data drift:**
  - numéricas: KS + distância de Wasserstein normalizada (tamanho do efeito);
  - categóricas: qui-quadrado + V de Cramér;
  - as duas: PSI;
  - correção de Benjamini-Hochberg para múltiplas comparações.
- **Prediction drift:** PSI e KS sobre as probabilidades previstas.
- **Performance:** Accuracy, Precision, Recall, F1, F1 macro, ROC-AUC e matriz de
  confusão, só quando houver rótulos. Sem rótulos, o sistema mostra
  "degradação não verificável".
- **Alertas:** regras em YAML, severidades com critério documentado e evidências
  em cada alerta.
- **Experimentos:** simulação reproduzível de drift e estudos científicos, só
  com números reais.
- **API e dashboard:** API FastAPI; dashboard Streamlit que consome só a API,
  sem acessar o banco.
- **Qualidade:** pytest, Ruff, Mypy, Docker Compose e CI no GitHub Actions.

## Fica para versões futuras

- XGBoost e Evidently (este como validação cruzada dos resultados).
- Drift multivariado e detectores em streaming (DDM, ADWIN).
- Autenticação e notificações.
- Regressão, agendamento e retreino automático.
- SHAP e deploy em nuvem.

## Dataset: Bank Marketing (UCI, `bank-additional-full`, CC BY 4.0)

- 41.188 linhas em ordem cronológica (mai/2008 a nov/2010). Isso dá drift real
  e permite um split temporal: referência = período inicial; "produção" =
  períodos seguintes.
- Variáveis numéricas e categóricas, incluindo indicadores macroeconômicos.
- Classes desbalanceadas (~11% de "sim").
- **Remover `duration`**: causa vazamento de dados, como a própria UCI documenta.
- **`pdays = 999`** é um código para "nunca contatado", não um número de dias.
- Confirmar a ordem cronológica e a variação da taxa de adesão na análise
  exploratória.

## Stack

Python 3.12 (a 3.11 também atende).

| Camada | Ferramentas |
|---|---|
| Dados | pandas 3, NumPy 2, SciPy |
| ML | scikit-learn, joblib |
| API | FastAPI, Pydantic v2, pydantic-settings, Uvicorn |
| Banco | PostgreSQL 16 (Docker), SQLAlchemy 2, Alembic, psycopg 3 |
| Interface | Streamlit, Plotly, httpx |
| Config | PyYAML |
| Qualidade | pytest, Ruff, Mypy, GitHub Actions |
| Infra | Docker Compose |

O pandas 3 mudou comportamentos padrão (Copy-on-Write e o novo tipo de string):
avisar quando um padrão antigo não se aplicar. Versões fixadas em
`requirements.lock` depois de testar a instalação.

## Arquitetura (src layout, pacote instalável com `pip install -e .`)

```
datasentry/
├── src/datasentry/  config.py, data/, models/, monitoring/, db/, api/
├── dashboard/       app.py + pages/ (só chama a API via HTTP)
├── experiments/     scripts reproduzíveis + results/
├── migrations/      Alembic
├── tests/           unit/ e integration/
├── notebooks/       só a análise exploratória
├── docs/            métodos, critérios de alerta, decisões
├── configs/alerts.yaml
├── data/            ignorado pelo Git (com README de como baixar)
├── artifacts/       modelos .joblib, ignorados pelo Git
├── pyproject.toml, requirements.lock, Dockerfile, docker-compose.yml, .env.example, README.md
```

Sem pasta `utils/`. O núcleo não depende de API nem de banco: as funções
recebem DataFrames e devolvem resultados.

## Roadmap (~10 h/semana, total estimado de 14–17 semanas)

1. **Fundação** (1–2 semanas): ambiente, `pyproject.toml`, estrutura, Ruff e
   pytest, script de download do dataset, notebook de análise exploratória.
2. **ML** (2 semanas): `train.py` com 3 modelos, metadados e teste contra vazamento.
3. **3A. Monitoramento** (2–3 semanas): drift, performance, alertas, simulação
   de drift e `docs/methods.md`.
4. **3B. Experimentos** (2 semanas):
   - poder de detecção × tipo de drift;
   - falsos positivos × tamanho da amostra;
   - calibração dos limites de alerta;
   - relação entre drift e queda de AUC.
5. **Backend** (3 semanas): Postgres no Docker, migrations, API e testes de integração.
6. **Interface** (2 semanas): dashboard.
7. **Qualidade** (1–2 semanas): cobertura, `/code-review`, `/security-review`,
   logs, Docker Compose e CI.
8. **Publicação** (1 semana): README em inglês, diagrama, screenshots/GIF e
   apresentação técnica.

## Riscos principais

- Escopo crescer.
- Vazamento de dados.
- Ler o p-valor sem considerar o tamanho da amostra.
- Docker no Windows (WSL2, só a partir da Fase 4).
- Mudanças de API nas bibliotecas.
- Resultados não reproduzíveis.
- Copiar sem entender.

## Critérios para publicar

Conferidos em 2026-12-14 (Fase 7):

- [x] `docker compose up` sobe tudo numa máquina limpa seguindo só o README
  (`train`, `up`, `demo`: testado com Docker; o CI constrói as imagens do zero).
- [x] O treino é reproduzível com a mesma seed (ROC-AUC de teste 0,6713 no
  Windows e no contêiner Linux).
- [x] CI verde, cobertura ≥ 80% em `monitoring/` e `data/` (96%), Ruff e Mypy sem erros.
- [x] Todo número da documentação é regenerável por script.
- [x] Os critérios de alerta estão documentados e testados.
- [x] Sem rótulos, o sistema não afirma degradação (com teste).
- [x] Uploads inválidos geram erros claros.
- [x] Nenhuma credencial no histórico do Git (busca pela senha do `.env` em
  todos os commits: 0 ocorrências).
- [x] O README tem as 16 seções: 1. Why this project · 2. What makes it
  different · 3. Screenshots · 4. Architecture · 5. How monitoring works ·
  6. Dataset · 7. Model · 8. Results on real production data · 9. Experiments ·
  10. Quickstart with Docker · 11. Local development · 12. API · 13. Testing
  and quality · 14. Project structure · 15. Limitations · 16. Documentation,
  roadmap and license.
- [ ] Eu sei explicar sem consultar: PSI × KS, Benjamini-Hochberg, a remoção de
  `duration`, os 4 tipos de drift e como os limites foram escolhidos.
