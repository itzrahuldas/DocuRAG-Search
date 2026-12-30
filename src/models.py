"""The models this app uses: chat (Groq), embeddings and re-ranking (both local)."""

import os
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()

DEFAULT_CHAT_MODEL = "openai/gpt-oss-120b"  # list of current models: https://console.groq.com/docs/models
DEFAULT_SEARCH_MODE = "vector"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"


class MissingKey(RuntimeError):
    pass


def chat_model_name() -> str:
    return os.getenv("GROQ_MODEL") or DEFAULT_CHAT_MODEL


def search_mode() -> str:
    return os.getenv("SEARCH_MODE") or DEFAULT_SEARCH_MODE


def has_key() -> bool:
    return os.getenv("GROQ_API_KEY", "") not in ("", "your_groq_api_key_here")


def get_chat_model():
    from langchain_groq import ChatGroq

    if not has_key():
        raise MissingKey("GROQ_API_KEY is not set. Copy .env.example to .env and add your key.")
    # Without the limits, a server that hangs would keep the user waiting for three minutes.
    return ChatGroq(model=chat_model_name(), temperature=0, api_key=os.environ["GROQ_API_KEY"], timeout=20, max_retries=1)


@lru_cache(maxsize=1)
def get_embeddings_model():
    """Runs on this computer. The first call downloads the model (90 MB)."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def get_reranker():
    """Reads question and text together. Slower than vectors, so it only sorts the best candidates."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANK_MODEL)
