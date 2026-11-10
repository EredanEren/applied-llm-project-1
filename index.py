"""Index the regulation PDFs into the vector store. Run once, before any question.

    uv run python index.py

What this script must do:
- Read every PDF in data/regulations/.
- Split the text into passages and embed them with the embedding model in config.py.
- Store the passages in an InMemoryVectorStore and save it to the file in
  config.py with dump(), keeping for each passage the document file name and
  the page number as printed in the page footer (pages counted from 1).
  You may read the PDFs with PyPDFLoader (its "page" metadata counts from 0,
  so add 1) or with pypdf directly.

Questions never re-read the PDFs: chat.py and batch.py only search this index.
Running this script again should rebuild the index from scratch.
"""

import config  # noqa: F401  (model names and paths)

raise NotImplementedError("index.py: build the vector store")
