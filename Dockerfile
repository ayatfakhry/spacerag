FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends poppler-utils curl && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY spacerag spacerag
COPY scripts scripts
COPY corpus/manifest.json corpus/manifest.json
# Build the index at image build time so the container starts ready.
RUN python scripts/fetch_corpus.py && python scripts/build_index.py && rm -rf corpus/raw build/parts
# Keep ONNX Runtime memory flat on small hosts.
ENV MALLOC_ARENA_MAX=1 MALLOC_MMAP_THRESHOLD_=65536 MALLOC_TRIM_THRESHOLD_=65536 SPACERAG_EAGER=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD curl -fs http://localhost:8000/health || exit 1
CMD ["uvicorn", "spacerag.api:app", "--host", "0.0.0.0", "--port", "8000"]
