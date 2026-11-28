"""The embedding model used by index.py and mcp_server.py.

nomic-embed-text is trained with task prefixes: passages are embedded as
"search_document: ..." and questions as "search_query: ...". Adding them makes
the search noticeably better. Both scripts must use this same class, otherwise
the question vectors and the passage vectors don't match.
"""

from langchain_ollama import OllamaEmbeddings

import config


class NomicEmbeddings(OllamaEmbeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return super().embed_documents([f"search_document: {t}" for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return super().embed_query(f"search_query: {text}")

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return await super().aembed_documents([f"search_document: {t}" for t in texts])

    async def aembed_query(self, text: str) -> list[float]:
        return await super().aembed_query(f"search_query: {text}")


def get_embeddings() -> OllamaEmbeddings:
    if config.NOMIC_PREFIXES:
        return NomicEmbeddings(model=config.EMBED_MODEL, base_url=config.OLLAMA_URL)
    return OllamaEmbeddings(model=config.EMBED_MODEL, base_url=config.OLLAMA_URL)