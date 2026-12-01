FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends poppler-utils curl && rm -rf /var/lib/apt/lists/*
# Hugging Face Spaces run containers as uid 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH
WORKDIR /home/user/app
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --chown=user spacerag spacerag
COPY --chown=user scripts scripts
COPY --chown=user corpus/manifest.json corpus/manifest.json
# Download the public NASA PDFs, build the index, and warm the model cache at image build time.
RUN python scripts/fetch_corpus.py && python scripts/build_index.py && rm -rf corpus/raw build/parts \
    && python -c "from spacerag.index import Reranker; Reranker()"
ENV MALLOC_ARENA_MAX=1 SPACERAG_EAGER=1
EXPOSE 7860
CMD ["uvicorn", "spacerag.api:app", "--host", "0.0.0.0", "--port", "7860"]
