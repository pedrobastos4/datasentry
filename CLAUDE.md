# DataSentry — instruções para o Claude

## O projeto
Plataforma de monitoramento de modelos de Machine Learning em produção: detecta data
drift, prediction drift e degradação de performance, e emite alertas configuráveis.
Tem também experimentos reproduzíveis sobre o próprio método.

Stack: Python 3.11+, pandas, NumPy, SciPy, scikit-learn, FastAPI, Pydantic, Streamlit,
Plotly, PostgreSQL, SQLAlchemy, Alembic, pytest, Ruff, mypy e Docker Compose.
Tecnologia nova só entra com justificativa técnica em `docs/decisions.md`.

## Regras técnicas que não podem ser quebradas
- O pré-processamento é ajustado só com os dados de treino. O conjunto de teste
  nunca é usado para seleção de modelo ou de hiperparâmetros.
- Não misturar dados de referência e de avaliação (risco de vazamento).
- O p-valor não é medida de importância prática: considerar também tamanho do
  efeito, tamanho da amostra e correção para múltiplas comparações.
- Distinguir data drift, prediction drift, concept drift e degradação de
  performance. Sem rótulos reais, deixar explícito que não é possível afirmar
  que houve degradação.
- Severidades de alerta têm critérios documentados, nunca arbitrários.
- Simulações de drift documentadas e reproduzíveis (seeds e parâmetros registrados).
- Todo número da documentação vem de execução real. Limitações ficam escritas.
- Credenciais só em variáveis de ambiente (`.env`, fora do Git). Manter o
  `.env.example` atualizado.

## Código
- O núcleo (`monitoring/`, `data/`) recebe DataFrames e não depende da API nem do banco.
- O dashboard fala só com a API.
- Cada módulo tem testes. Antes de um commit:
  `python -m pytest --cov`, `python -m ruff check .` e `python -m mypy`.
- O ambiente de desenvolvimento é Windows 11 (PowerShell): usar `python -m <ferramenta>`.
- O README é curto e em inglês; detalhes vão para `docs/`.
