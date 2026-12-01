---
title: spacerag
emoji: 🛰️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Cited question answering over NASA technical documents
---

# spacerag

Question answering over five public NASA technical documents. Each answer is quoted from the documents with the document and PDF page, and the service declines when the documents do not support an answer.

Type a question on the page, or call `POST /ask` with `{"question": "..."}`. API docs are at `/docs`.

Source and evaluation: see the project repository.
