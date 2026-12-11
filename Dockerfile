# Строго закрепленный официальный базовый образ, linux/amd64.
# Digest Docker Hub для python:3.13.13-slim-bookworm; пересмотр при обновлении безопасности.
FROM python:3.13.13-slim-bookworm@sha256:355bfa66770995d7e9a0da4b3473b44d0cb451f6b56f5615ad9c39e3c4eca03f
COPY --from=ghcr.io/astral-sh/uv:0.13.9@sha256:d3b601f0c7b118bc1753febf7c41cc80981df678445e0254284eecf84db79a7d /uv /usr/local/bin/uv
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    ML_DEMO_ARTIFACT_DIR=/app/artifacts \
    UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy UV_NO_CACHE=1 \
    PATH="/app/.venv/bin:$PATH"
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-dev --no-build --python /usr/local/bin/python
COPY service/ ./service/
COPY artifacts/model.joblib artifacts/build-info.json artifacts/baseline.json ./artifacts/
RUN python -c "from pathlib import Path; from service.inference import load_runtime; r=load_runtime(Path('/app/artifacts')); print(r.info['model_version'])"
USER 10001:10001
EXPOSE 8000
CMD ["/app/.venv/bin/uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]
