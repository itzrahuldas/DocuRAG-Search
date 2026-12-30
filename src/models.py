"""The models this app uses: chat (Groq), embeddings and re-ranking (both local)."""

import os
from functools import lru_cache
from threading import Lock

import groq
from dotenv import load_dotenv

load_dotenv()

DEFAULT_CHAT_MODEL = "openai/gpt-oss-120b"  # list of current models: https://console.groq.com/docs/models
DEFAULT_SEARCH_MODE = "rerank"  # found the most answers, see evals/public.py
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"


MAX_ANSWER_TOKENS = 4000  # also counts the thinking of the model, and limits what one answer can cost
SEARCH_MODES = ("vector", "hybrid", "rerank")
_loading = Lock()  # two first uploads at the same time must not load a model twice


class MissingKey(RuntimeError):
    pass


class NoAnswer(RuntimeError):
    pass


class SearchModelMissing(RuntimeError):
    """The search models are downloaded when they are used for the first time."""

    def __init__(self):
        super().__init__("A search model could not be loaded. The first use needs the internet. Try again.")


def explain(error: Exception) -> str:
    """A message for the user. The original one can hold details of the Groq account."""
    if isinstance(error, groq.RateLimitError):
        return "The limit of your Groq account is reached. Wait a minute and ask again."
    if isinstance(error, (groq.AuthenticationError, groq.PermissionDeniedError)):
        return "Groq does not accept the key in GROQ_API_KEY."
    if isinstance(error, groq.NotFoundError):
        return "Groq does not know the model in GROQ_MODEL. See https://console.groq.com/docs/models"
    return "The language model did not answer. Try again in a minute."


def chat_model_name() -> str:
    return os.getenv("GROQ_MODEL") or DEFAULT_CHAT_MODEL


def search_mode() -> str:
    mode = os.getenv("SEARCH_MODE", "").strip().lower() or DEFAULT_SEARCH_MODE
    if mode not in SEARCH_MODES:
        raise ValueError(f"SEARCH_MODE is '{mode}'. Use one of: {', '.join(SEARCH_MODES)}")
    return mode


def has_key() -> bool:
    return os.getenv("GROQ_API_KEY", "") not in ("", "your_groq_api_key_here")


def get_chat_model(timeout: float = 20, max_retries: int = 1):
    """Without the limits, a server that hangs would keep the user waiting for three minutes."""
    from langchain_groq import ChatGroq

    if not has_key():
        raise MissingKey("GROQ_API_KEY is not set. Copy .env.example to .env and add your key.")
    return ChatGroq(
        model=chat_model_name(),
        temperature=0,
        api_key=os.environ["GROQ_API_KEY"],
        timeout=timeout,
        max_retries=max_retries,
        max_tokens=MAX_ANSWER_TOKENS,
    )


def load_search_models() -> None:
    """Load everything that the first question needs, so that a failed download shows up at the upload."""
    get_embeddings_model()
    if search_mode() == "rerank":
        get_reranker()


def get_embeddings_model():
    """Runs on this computer. The first call downloads the model (90 MB)."""
    return _load(_load_embeddings_model)


def get_reranker():
    """Reads question and text together. Slower than vectors, so it only sorts the best candidates."""
    return _load(_load_reranker)


def _load(loader):
    with _loading:
        try:
            return loader()
        except Exception as error:  # no internet, no space, a broken file
            raise SearchModelMissing from error


@lru_cache(maxsize=1)
def _load_embeddings_model():
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def _load_reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANK_MODEL)
