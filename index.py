"""Builds the vector store from the regulation PDFs. Run it once before chat or batch.

Each page is split into passages that keep their document name and footer page
number, then embedded and saved to vectorstore.json. Running it again rebuilds the index.

    uv run python index.py
"""

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config
from embeddings import get_embeddings

def load_pages():
    """One Document per PDF page, with metadata {document, page}."""
    pages = []
    for pdf in sorted(config.REGULATIONS_DIR.glob("*.pdf")):
        for doc in PyPDFLoader(str(pdf)).load():
            # PyPDFLoader counts pages from 0; the footer counts from 1.
            doc.metadata = {"document": pdf.name, "page": doc.metadata["page"] + 1}
            pages.append(doc)
        print(f"read {pdf.name}")
    return pages


def main():
    pages = load_pages()
    splitter = RecursiveCharacterTextSplitter(chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP)
    # Splitting page by page keeps every passage on exactly one page.
    passages = splitter.split_documents(pages)
    print(f"{len(pages)} pages -> {len(passages)} passages, embedding with {config.EMBED_MODEL} ...")

    store = InMemoryVectorStore.from_documents(passages, get_embeddings())

    config.VECTOR_STORE_FILE.unlink(missing_ok=True)  # rebuild from scratch
    store.dump(str(config.VECTOR_STORE_FILE))
    print(f"saved {config.VECTOR_STORE_FILE.name}")


if __name__ == "__main__":
    main()