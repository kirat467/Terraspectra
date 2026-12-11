# TerraSpectra API. NOT BUILT OR RUN YET: written without a Docker daemon (see docs/docker.md for what was and was not checked).
FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

# CPU-only torch keeps the image a few hundred MB instead of several GB
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch
COPY api/requirements-runtime.txt api/requirements-runtime.txt
RUN pip install -r api/requirements-runtime.txt

# code and the small bundled dashboard files; the trained model and PCA file are mounted at run time (they are git-ignored)
COPY api/main.py api/__init__.py api/
COPY data/tiling.py data/
COPY ml/src/model_3dcnn.py ml/src/risk_map.py ml/src/
COPY frontend/public/data frontend/public/data

ENV TERRASPECTRA_DATA=/app/frontend/public/data TERRASPECTRA_RISK=risk \
    TERRASPECTRA_MODEL=/app/ml/models/cnn_run TERRASPECTRA_PATCHES=/app/data/generated/patches.npz
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/api/health').status == 200 else 1)"
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
