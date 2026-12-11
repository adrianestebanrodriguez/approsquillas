FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

# 1) Dependencias primero: se reutiliza la capa si no cambian.
COPY requirements.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt

# 2) Código y assets.
COPY . .

# 3) Reconstruir dataset, modelo y assets dentro de la imagen: garantiza que el
#    .joblib sea compatible con la versión exacta de Python/scikit-learn.
#    También se ejecutan las pruebas como compuerta de calidad del despliegue.
RUN python scripts/build_assets.py --force \
    && python -m pytest tests -q

# 4) Usuario sin privilegios con permiso de escritura sobre /app (ficha editable
#    solo si ORP_ALLOW_SPEC_EDIT=1).
RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 \
    CMD python -c "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health').status == 200 else 1)"

CMD ["sh", "-c", "streamlit run app.py --server.address 0.0.0.0 --server.port ${PORT:-8501} --server.headless true"]
