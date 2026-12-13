# Imagem do dashboard (Streamlit). Ele só conversa com a API (DATASENTRY_API_URL).
# Build:  docker compose build dashboard

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY pyproject.toml requirements.lock README.md LICENSE ./
# Um pacote vazio basta para instalar as dependências; assim, mudar o código
# em src/ não reinstala tudo (o Docker reaproveita esta camada).
RUN mkdir -p src/datasentry && touch src/datasentry/__init__.py \
    && pip install -c requirements.lock ".[dashboard]" \
    && pip uninstall -y datasentry \
    && rm -rf src build *.egg-info
COPY src ./src
RUN pip install --no-deps .
COPY .streamlit ./.streamlit

RUN useradd --create-home --uid 10001 datasentry
USER datasentry

EXPOSE 8501

HEALTHCHECK --interval=10s --timeout=3s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health')"

CMD ["streamlit", "run", "src/datasentry/dashboard/app.py", \
     "--server.address", "0.0.0.0", "--server.port", "8501", \
     "--server.headless", "true"]
