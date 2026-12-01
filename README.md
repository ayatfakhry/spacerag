# spacerag

Question answering over public NASA technical documents. Every answer comes with citations to the document and PDF page it was taken from, and the service declines to answer when the documents do not contain enough evidence.

**Live demo:** https://spacerag.onrender.com

The demo runs on a free Render instance (0.1 CPU, 512 MB RAM), so expect it to be slow: an answer takes about 100 seconds. The service also sleeps after 15 minutes without traffic, so the first request after a quiet period can take another minute to wake it up, and a cold first question re-downloads the embedding models before it can answer.

The corpus is five public NASA documents (about 1,500 pages):

- NASA Systems Engineering Handbook (SP-2016-6105 Rev2)
- NASA Space Flight Program and Project Management Handbook
- NASA Risk Management Handbook, Version 2.0, Part 1
- State-of-the-Art of Small Spacecraft Technology (2025)
- High Energy/LET Radiation EEE Parts Certification Handbook

Sources and download links are in `corpus/manifest.json`. The PDFs are not stored in this repository.

## How it works

1. **Ingest.** `pdftotext` extracts each page. Tables of contents and near-empty pages are dropped. Pages are cut into overlapping chunks of about 150 words that keep their document and page number.
2. **Retrieve.** BM25 and dense embeddings (BAAI/bge-small-en-v1.5, run with ONNX, no GPU) each return 20 candidates. They are merged with reciprocal rank fusion, then a cross-encoder (ms-marco-MiniLM-L-6) reorders them.
3. **Decide.** If the best reranker score is below a threshold chosen on a dev set, the service abstains.
4. **Answer.** The default generator quotes the best passages from the top results, with `[n]` markers that point to the citation list. If you set an chat-completions-compatible endpoint, an LLM writes the answer from the numbered passages instead. Its answer is accepted only if it cites existing passages; otherwise the quoted answer is returned. It can also abstain.
5. **Serve.** A FastAPI app with `/ask`, `/search`, `/health` and a demo page at `/`. Each request logs one JSON line with latency and whether it abstained.

## Results

Measured on 52 answerable and 16 unanswerable hand-written questions. The abstention threshold was chosen on a dev split. The numbers below are for 38 held-out answerable questions that were not used to set any parameter:

| Retriever | Hit@1 | Hit@5 | MRR@5 |
|---|---|---|---|
| BM25 | 0.79 | 0.95 | 0.86 |
| Dense | 0.68 | 0.92 | 0.78 |
| Hybrid (RRF) | 0.74 | 0.95 | 0.84 |
| Hybrid + rerank | 0.79 | 0.97 | 0.88 |

On the held-out questions, the service answered 37 of 38 answerable ones and declined all 12 unanswerable ones, including 5 near-domain questions whose topic appears in the documents but whose specific fact does not. For every answered question the cited passages contained the required fact, and each quoted segment appeared verbatim in a cited passage. The set is still small, so these figures are indicative only. BM25 is a strong baseline on this corpus, and the reranker adds a little at the top of the list. The full tables, method and limits are in [docs/evaluation.md](docs/evaluation.md).

A small web page at `/` lets you type a question and shows the answer with its sources.

![demo](docs/demo-answer.png)

## Run it

```bash
pip install -e ".[dev]"
sudo apt-get install poppler-utils      # pdftotext
python scripts/fetch_corpus.py          # downloads the PDFs
python scripts/build_index.py           # about 6 minutes on one CPU core
python -m spacerag.cli "What pointing knowledge do star trackers provide?"
SPACERAG_EAGER=1 uvicorn spacerag.api:app --port 8000
```

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "What is the purpose of a Preliminary Design Review?"}'
```

Docker: `docker build -t spacerag .` builds the index into the image, then `docker run -p 8000:8000 spacerag`.

Optional LLM generation: set `SPACERAG_LLM_BASE_URL`, `SPACERAG_LLM_MODEL` and `SPACERAG_LLM_API_KEY` for any server that exposes `/chat/completions`.

## Tests and evaluation

```bash
pytest -q                    # 34 tests, no model download needed
python scripts/run_eval.py   # re-runs the evaluation, writes docs/results.json
```

## Known limitations

- Two-part questions are split into sub-questions only at a new question word (for example ", and what ..."). Other phrasings are answered as one query. See the multi-part results in docs/evaluation.md.
- The default generator quotes passages. It does not summarise or combine facts across documents. The optional LLM path exists but was only tested with a stub.
- The evaluation set is small (52 answerable, 16 unanswerable questions). Abstention is a score threshold, and it can be wrong on near-domain questions.
- The demo runs on a free Render instance (0.1 CPU, 512 MB RAM). That is why answers take about 100 seconds and the service sleeps when idle. The same image on a larger instance is much faster; the latency is the plan, not the code.

## Notes

- ONNX Runtime grows memory quickly with variable-length inputs. The code turns off its CPU arena, and the Dockerfile sets malloc limits, so the service stays near 500 MB.
- Page numbers are PDF page indexes, not the printed page labels.
- The documents are US Government works. This project is MIT licensed.

## Hosting on Hugging Face Spaces

`deploy/huggingface/` contains a Dockerfile and Space README for a free Docker Space.
`deploy/huggingface/prepare.sh OUTDIR` assembles the upload folder. Create a new Space with the Docker SDK, upload the folder's contents (or push them with git), and the Space builds the index during its image build. The first build takes several minutes. CI builds this image on every push (`.github/workflows/docker.yml`), but it has not been uploaded to Hugging Face yet.
