# Imagem da API (FastAPI + Uvicorn).
# Build:  docker compose build api
# Os modelos treinados (artifacts/) entram por volume, não pela imagem.

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# requirements.lock fixa as versões testadas (usado como "constraints").
COPY pyproject.toml requirements.lock README.md LICENSE ./
# Um pacote vazio basta para instalar as dependências; assim, mudar o código
# em src/ não reinstala tudo (o Docker reaproveita esta camada).
RUN mkdir -p src/datasentry && touch src/datasentry/__init__.py \
    && pip install -c requirements.lock . \
    && pip uninstall -y datasentry \
    && rm -rf src build *.egg-info
COPY src ./src
RUN pip install --no-deps .

COPY alembic.ini ./
COPY migrations ./migrations
COPY configs ./configs

# Usuário sem privilégios de administrador.
RUN useradd --create-home --uid 10001 datasentry
USER datasentry

EXPOSE 8000

# Healthcheck sem curl (a imagem slim não tem): usa o próprio Python.
HEALTHCHECK --interval=10s --timeout=3s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

# Aplica as migrações e sobe a API (escuta em todas as interfaces do contêiner;
# o docker-compose publica a porta só em 127.0.0.1 da máquina).
CMD ["sh", "-c", "alembic upgrade head && uvicorn datasentry.api.main:app --host 0.0.0.0 --port 8000"]
