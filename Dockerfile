FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY falhas ./falhas
COPY dados ./dados

# Instala e já treina o modelo durante o build: a imagem sobe pronta para responder
RUN pip install --no-cache-dir -e ".[server]" \
    && python -m falhas.treinar --sem-graficos --relatorio /tmp/relatorio --sem-historico \
    && useradd --create-home app

USER app
# PORT is injected by hosts such as Render; locally it falls back to 8000 (same as before).
# WEB_CONCURRENCY sets the number of gunicorn workers (default 2; render.yaml lowers it to 1).
EXPOSE 8000
CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:${PORT:-8000} --workers ${WEB_CONCURRENCY:-2} 'falhas.api:create_app()'"]
