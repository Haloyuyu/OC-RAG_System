# syntax=docker/dockerfile:1
# Image de l'API du chatbot. Trois étapes :
#   requirements : exporte les versions exactes de poetry.lock en fichiers requirements ;
#   runtime      : l'API (image par défaut), avec le modèle d'embeddings déjà téléchargé ;
#   test         : runtime + pytest, pour lancer les tests dans le même environnement (docker build --target test).
ARG PYTHON_VERSION=3.12.7

# --- 1. Versions figées depuis poetry.lock ---
FROM python:${PYTHON_VERSION}-slim AS requirements
RUN pip install --no-cache-dir poetry==2.3.2 poetry-plugin-export==1.10.2
WORKDIR /build
COPY pyproject.toml poetry.lock ./
# torch est installé à part, en version CPU : la version Linux de PyPI tire CUDA (plusieurs Go, inutile ici).
RUN poetry export --only main --without-hashes -o main.txt \
 && poetry export --only dev --without-hashes -o dev.txt \
 && grep -viE '^(torch|triton|nvidia-|cuda-)' main.txt > runtime.txt \
 && grep -E '^torch==' main.txt | cut -d';' -f1 | tr -d ' ' > torch.txt \
 && test -s torch.txt

# --- 2. API ---
FROM python:${PYTHON_VERSION}-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/huggingface
RUN useradd --create-home --uid 1000 app
WORKDIR /app

COPY --from=requirements /build/runtime.txt /build/torch.txt ./
# --no-deps : on installe exactement l'ensemble figé par poetry.lock, sans nouvelle résolution
RUN pip install --no-deps --index-url https://download.pytorch.org/whl/cpu -r torch.txt \
 && pip install --no-deps -r runtime.txt \
 && pip check

# Modèle d'embeddings téléchargé à la construction, à la révision figée dans src/local_embeddings.py :
# le conteneur démarre sans accès au Hub (HF_HUB_OFFLINE), et tous les déploiements ont les mêmes vecteurs.
ARG EMBEDDING_MODEL=intfloat/multilingual-e5-base
ARG EMBEDDING_REVISION=d128750597153bb5987e10b1c3493a34e5a4502a
RUN python -c "from sentence_transformers import SentenceTransformer; \
SentenceTransformer('${EMBEDDING_MODEL}', revision='${EMBEDDING_REVISION}', device='cpu')" \
 && chown -R app:app /opt/huggingface
ENV HF_HUB_OFFLINE=1

COPY src/ src/
ENV INDEX_PATH=/app/data/faiss_index_e5 \
    LIVE_INDEX_PATH=/app/data/faiss_index_live \
    EMBEDDINGS_CACHE=/app/data/embeddings_e5.sqlite
RUN mkdir -p /app/data && chown app:app /app/data
VOLUME /app/data

USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"
CMD ["uvicorn", "api:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]

# --- 3. Tests (hors ligne : LLM, collecte et embeddings factices) ---
FROM runtime AS test
USER root
COPY --from=requirements /build/dev.txt ./
RUN pip install --no-deps -r dev.txt
COPY pyproject.toml ./
COPY tests/ tests/
COPY evaluation/queries.yaml evaluation/queries.yaml
COPY Dockerfile ./
USER app
CMD ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider"]
