"""The models this app uses: chat (Groq or, on this computer, Ollama), embeddings and re-ranking (both local)."""

import os
from functools import lru_cache
from threading import Lock
from urllib.parse import urlsplit

import groq
import httpx
import ollama
from dotenv import load_dotenv

load_dotenv()

# Lists of current models: https://console.groq.com/docs/models and https://ollama.com/library
DEFAULT_CHAT_MODELS = {"groq": "openai/gpt-oss-120b", "ollama": "qwen3.5:4b"}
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


# Everything that can go wrong between this app and the language model
MODEL_ERRORS = (NoAnswer, groq.GroqError, ollama.ResponseError, httpx.HTTPError, ConnectionError)


def explain(error: Exception) -> str:
    """A message for the user. The original one can hold details of the Groq account."""
    if provider() == "ollama":
        if isinstance(error, (ConnectionError, httpx.ConnectError)):
            return "Ollama is not running. Start it with: ollama serve"
        if isinstance(error, ollama.ResponseError) and error.status_code == 404:
            return f"Ollama does not have this model yet. Get it with: ollama pull {chat_model_name()}"
    if isinstance(error, groq.RateLimitError):
        return "The limit of your Groq account is reached. Wait a minute and ask again."
    if isinstance(error, (groq.AuthenticationError, groq.PermissionDeniedError)):
        return "Groq does not accept the key in GROQ_API_KEY."
    if isinstance(error, groq.NotFoundError):
        return "Groq does not know the model in GROQ_MODEL. See https://console.groq.com/docs/models"
    return "The language model did not answer. Try again in a minute."


def provider() -> str:
    name = os.getenv("CHAT_PROVIDER", "").strip().lower() or "groq"
    if name not in DEFAULT_CHAT_MODELS:
        raise ValueError(f"CHAT_PROVIDER is '{name}'. Use one of: {', '.join(DEFAULT_CHAT_MODELS)}")
    return name


def chat_model_name() -> str:
    return os.getenv(f"{provider().upper()}_MODEL") or DEFAULT_CHAT_MODELS[provider()]


def search_mode() -> str:
    mode = os.getenv("SEARCH_MODE", "").strip().lower() or DEFAULT_SEARCH_MODE
    if mode not in SEARCH_MODES:
        raise ValueError(f"SEARCH_MODE is '{mode}'. Use one of: {', '.join(SEARCH_MODES)}")
    return mode


def has_groq_key() -> bool:
    return os.getenv("GROQ_API_KEY", "") not in ("", "your_groq_api_key_here")


def setup_problem() -> str | None:
    if provider() == "groq" and not has_groq_key():
        return "GROQ_API_KEY is not set. Copy .env.example to .env and add your key, or set CHAT_PROVIDER=ollama."
    if provider() == "ollama" and chat_model_name().endswith("cloud"):
        return "This model runs on Ollama's servers, not on your computer. Choose another one in OLLAMA_MODEL."
    return None


def where_it_runs() -> str:
    """Shown in the chat, because it decides which documents people can upload."""
    if provider() == "groq":
        return "runs at Groq"
    address = os.getenv("OLLAMA_HOST", "")
    host = urlsplit(address if "//" in address else f"//{address}").hostname
    return "runs on this computer" if host in (None, "localhost", "127.0.0.1", "::1", "0.0.0.0") else f"runs on {host}"


def get_chat_model(timeout: float = 20, max_retries: int = 1):
    """Without the limits, a server that hangs would keep the user waiting for three minutes."""
    if problem := setup_problem():
        raise MissingKey(problem)
    if provider() == "ollama":
        from langchain_ollama import ChatOllama

        # The first answer also loads the model, which can take more than a minute.
        return ChatOllama(
            model=chat_model_name(),
            temperature=0,
            reasoning=False,  # with thinking, a small model needs far too long for a chat
            num_ctx=8192,  # room for the passages, the earlier messages and the answer
            num_predict=1000,
            client_kwargs={"timeout": 180},
        )
    from langchain_groq import ChatGroq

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
