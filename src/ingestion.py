"""From an uploaded PDF to chunks of text that remember their page."""

import io
import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

MAX_PAGES = 500  # about a minute of work


class UnreadablePdf(ValueError):
    pass


def process_uploaded_pdf(data: bytes, filename: str, chunk_size: int = 500, chunk_overlap: int = 100) -> list[Document]:
    """Split a PDF into chunks. A chunk never crosses a page, so its page number is always right.

    500 characters worked best on the 50 questions of evals/public.
    """
    texts = read_pages(data, filename)
    pages = [
        Document(page_content=text, metadata={"source": filename, "page": number})
        for number, text in enumerate(texts, start=1)
        if _has_words(text)
    ]
    if not pages:
        raise UnreadablePdf(f"{filename} has no text. A scanned PDF needs text recognition (OCR) first.")
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return [chunk for chunk in splitter.split_documents(pages) if _has_words(chunk.page_content)]


def read_pages(data: bytes, filename: str = "The file") -> list[str]:
    """The text of every page, also of empty ones, so that the numbers stay right."""
    try:
        pages = PdfReader(io.BytesIO(data)).pages
        too_long = len(pages) > MAX_PAGES
        texts = [] if too_long else [_clean(page.extract_text()) for page in pages]
    except Exception as error:  # a damaged file can fail anywhere inside pypdf, with many kinds of errors
        raise UnreadablePdf(f"{filename} is not a readable PDF, or it needs a password.") from error
    if too_long:
        raise UnreadablePdf(f"{filename} has more than {MAX_PAGES} pages. Split it first.")
    return texts


def _clean(text: str) -> str:
    """Remove half characters and zero bytes, which some PDFs contain and the models can't read."""
    return text.encode("utf-8", "ignore").decode("utf-8").replace("\x00", "")


def _has_words(text: str) -> bool:
    return re.search(r"[^\W_]", text) is not None
